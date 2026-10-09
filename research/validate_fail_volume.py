"""9.215 이탈 ~ 복귀 구간 거래량 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_volume.py   → results/fail_volume.json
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
from validate_fail_doe_market import SPLIT, clean
from validate_fail_squeeze import collect
from validate_recover_sector import load_events
from validate_squeeze_t2_pbr import attach, compare, stat
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

KEYS = ["code", "entry_date", "sp", "R"]
V_BINS = [("<1", 0, 1), ("1–1.5", 1, 1.5), ("1.5–2", 1.5, 2), ("2–3", 2, 3), ("≥3", 3, 1e9)]


def volume(ev: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for code, g in ev.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        v = b["volume"].to_numpy(float)
        for i, x in g.iterrows():
            bb, r = int(b.index.searchsorted(x.bb_date)), int(b.index.searchsorted(x.rec_date))
            base = v[bb - 20:bb].mean()
            if not base > 0:
                continue
            out[i] = {"V": v[bb:r + 1].max() / base, "Q": v[r] / base, "Vbb": v[bb] / base, "Vsum": v[bb:r + 1].sum() / (base * (r - bb + 1))}
    return ev.join(pd.DataFrame.from_dict(out, orient="index"))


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
    ev = volume(ev)
    ev = ev[ev.V.notna()].reset_index(drop=True)
    ev["vb"] = np.searchsorted([1, 1.5, 2, 3], ev.V, side="right")
    flag = lambda d: (d.V >= 2).astype(float)
    res = {"사건": int(len(ev)), "V ≥ 2 비율": round(float((ev.V >= 2).mean()), 3), "이탈일 ≥ 2 비율": round(float((ev.Vbb >= 2).mean()), 3),
           "V ≥ 2 중 이탈일 ≥ 2 비율": round(float((ev[ev.V >= 2].Vbb >= 2).mean()), 3)}
    res["① ② 주: 비대량 · 장세 통합"] = compare(ev, flag(ev), rng)
    for rg in ("횡보·전환", "하락장"):
        s = ev[ev.reg == rg]
        res[f"③ 장세별: {rg}"] = compare(s, flag(s), rng)
    sq = ev[ev.B == True]
    res["④ 응축 B 한정"] = compare(sq, flag(sq), rng)
    res["V 구간"] = {nm: {"통계": stat(ev[ev.vb == i]), "판정": judge(ev[ev.vb == i][KEYS], rng)} for i, (nm, _, _) in enumerate(V_BINS)}
    res["V 구간 스피어만"] = {pn: spearman_ci(z, "vb", "R", rng) for pn, z in (("앞", ev[ev.entry_date < SPLIT]), ("최근", ev[ev.entry_date >= SPLIT]))}
    res["V × Q"] = {f"V{'≥' if a else '<'}2 · Q{'≥' if q else '<'}1.5": {"통계": stat(ev[((ev.V >= 2) == a) & ((ev.Q >= 1.5) == q)])}
                    for a in (True, False) for q in (True, False)}
    res["참고: 이탈일 거래량 ≥ 2"] = compare(ev, (ev.Vbb >= 2).astype(float), rng)
    sp_ = sq[sq.pbr_pct <= 0.10]
    res["⑤ 메커니즘: 응축 ∧ 저평가"] = compare(sp_, flag(sp_), rng)
    res["⑤ 참고: 응축 ∧ 저평가 ∧ T²(9.214)"] = {"통계": stat(sp_[sp_.t2 == 1])}
    res["⑤ 참고: 응축 ∧ 저평가 ∧ V≥2 ∧ ¬T²"] = {"통계": stat(sp_[(sp_.V >= 2) & (sp_.t2 == 0)])}
    res["⑤ 참고: T²와 V≥2 겹침(전체)"] = {"T² 중 V≥2": round(float((ev[ev.t2 == 1].V >= 2).mean()), 3), "V≥2 중 T²": round(float((ev[ev.V >= 2].t2 == 1).mean()), 3)}
    m = res["① ② 주: 비대량 · 장세 통합"]
    print(len(ev), m["해당"]["판정"].get("판정"), m["해당 − 나머지 R"].get("판정"), res["V 구간 스피어만"], flush=True)
    (results_dir() / "fail_volume.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
