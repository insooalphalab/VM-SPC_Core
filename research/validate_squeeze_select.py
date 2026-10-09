"""9.206 응축 사건 안에서 선택 변수 6가지 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_squeeze_select.py   → results/squeeze_select.json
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

from box_rules import BOX, t2_flags
from client import dart_dir
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import clean
from validate_fail_squeeze import collect, stat
from validate_recover_sector import load_events
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

FEATS = ["F1 T²", "F2 PBR 밴드 하단", "F3 지수 응축", "F4 섹터 동반 복귀", "F5 준대량", "F6 지속 응축"]


def index_squeeze() -> pd.Series:
    b = load_bars(LONG_HISTORY, "069500")
    W = b["high"].rolling(BOX).max().shift(1) / b["low"].rolling(BOX).min().shift(1) - 1
    return (W <= 0.7 * W.shift(20)).where(W.notna() & W.shift(20).notna())


def attach(ev: pd.DataFrame) -> pd.DataFrame:
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    isq = index_squeeze()
    out = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = clean(b)
        t2 = t2_flags(b)
        H, L = b["high"].rolling(BOX).max().shift(1), b["low"].rolling(BOX).min().shift(1)
        W = (H / L - 1).to_numpy()
        f = funda.get(code, {})
        pbr = None
        if "eq" in f:
            eq = _asof(f["eq"], "equity", b.index)
            pbr = b["close"] / eq.where(eq > 0)
        for i, x in g.iterrows():
            bb = int(b.index.searchsorted(x.bb_date))
            row = {"i": i, "F1 T²": float(bool(t2[bb])), "F6 지속 응축": float(W[bb] <= W[bb - 10] <= W[bb - 20]) if bb >= 20 else np.nan,
                   "F3 지수 응축": isq.get(x.bb_date, np.nan), "F2 PBR 밴드 하단": np.nan}
            if pbr is not None and pd.notna(pbr.iloc[bb]):
                w = pbr.iloc[max(0, bb - 1250):bb + 1].dropna()
                if len(w) >= 250:
                    row["F2 PBR 밴드 하단"] = float((w <= pbr.iloc[bb]).mean() <= 0.10)
            out.append(row)
    a = pd.DataFrame(out).set_index("i")
    ev = ev.join(a)
    ev["F3 지수 응축"] = ev["F3 지수 응축"].astype(float)
    ev["F4 섹터 동반 복귀"] = (ev.own >= 2).astype(float)
    ev["F5 준대량"] = ((ev.ns >= 10) & (ev.ns < 20)).astype(float)
    return ev


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    print("사건", len(ev), flush=True)
    sec = load_events()[["code", "rec_date", "ns", "own"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(sec, on=["code", "rec_date"], how="inner")
    ev["R"] = ev.net / ev.sp
    ev = ev[ev.ns < 20].reset_index(drop=True)
    ev = attach(ev)
    keys = ["code", "entry_date", "sp", "R"]
    res = {"사건(비대량, 섹터 있음)": int(len(ev)), "집합": {}}
    sets = {"주: 횡보·전환 비대량 · 응축": (ev.reg == "횡보·전환") & (ev.B == True),
            "참고: 횡보·전환 비대량 · 비응축": (ev.reg == "횡보·전환") & (ev.B == False),
            "참고: 하락장 비대량 · 응축": (ev.reg == "하락장") & (ev.B == True)}
    for sn, mk in sets.items():
        x = ev[mk]
        d = {"n": int(len(x)), "전체": {"통계": stat(x), "판정": judge(x[keys], rng)}, "변수": {}}
        for fn in FEATS:
            v = x[x[fn].notna()]
            yes, no = v[v[fn] == 1], v[v[fn] == 0]
            d["변수"][fn] = {"해당 비율": round(float(len(yes) / max(len(v), 1)), 3), "자료 있음": int(len(v)),
                           "해당": {"통계": stat(yes), "판정": judge(yes[keys], rng)}, "나머지": {"통계": stat(no), "판정": judge(no[keys], rng)},
                           "해당 − 나머지": judge_diff(yes[keys], no[keys], rng)}
            print(sn, fn, len(yes), d["변수"][fn]["해당"]["판정"].get("판정"), d["변수"][fn]["해당 − 나머지"].get("판정"), flush=True)
        res["집합"][sn] = d
    (results_dir() / "squeeze_select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
