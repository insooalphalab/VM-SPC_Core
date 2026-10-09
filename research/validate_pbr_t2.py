"""9.214 PBR 5년 밴드 하단 × T² — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_pbr_t2.py   → results/pbr_t2.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_squeeze import collect
from validate_recover_sector import load_events
from validate_squeeze_t2_pbr import attach, stat
from v2_config import results_dir

KEYS = ["code", "entry_date", "sp", "R"]


def grid(x: pd.DataFrame, rng) -> dict:
    x = x[x.pbr_pct.notna()]
    P, T = x.pbr_pct <= 0.10, x.t2 == 1
    cells = {"P∧T": x[P & T], "P∧¬T": x[P & ~T], "¬P∧T": x[~P & T], "¬P∧¬T": x[~P & ~T]}
    out = {k: {"통계": stat(v), "판정": judge(v[KEYS], rng)} for k, v in cells.items()}
    out["② P∧T − P∧¬T"] = judge_diff(cells["P∧T"][KEYS], cells["P∧¬T"][KEYS], rng)
    out["③ P∧T − ¬P∧T"] = judge_diff(cells["P∧T"][KEYS], cells["¬P∧T"][KEYS], rng)
    out["참고 ¬P∧T − ¬P∧¬T"] = judge_diff(cells["¬P∧T"][KEYS], cells["¬P∧¬T"][KEYS], rng)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    sec = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(sec, on=["code", "rec_date"], how="inner")
    ev = ev[ev.ns < 20].reset_index(drop=True)
    ev["R"] = ev.net / ev.sp
    ev = attach(ev)
    res = {"주: 가짜 이탈 · 비대량 · 장세 통합": grid(ev, rng)}
    for rg in ("횡보·전환", "하락장"):
        res[f"장세별: {rg}"] = grid(ev[ev.reg == rg], rng)
    res["참고: 비대량 · 응축 B"] = grid(ev[ev.B == True], rng)
    esc = pd.read_csv(results_dir() / "squeeze_escape_events.csv", dtype={"code": str}, parse_dates=["date", "entry_date"])
    esc = esc[esc.kind == "응축"].reset_index(drop=True).assign(bb_date=lambda z: z.date)
    esc = attach(esc.drop(columns=["t1", "t2"]))
    res["참고: 응축 첫 위쪽 탈출(탈출일)"] = grid(esc, rng)
    for k, v in res.items():
        print(k, v["P∧T"]["통계"]["앞"].get("n"), v["P∧T"]["통계"]["최근"].get("n"), v["P∧T"]["판정"].get("판정"), v["② P∧T − P∧¬T"].get("판정"), flush=True)
    (results_dir() / "pbr_t2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
