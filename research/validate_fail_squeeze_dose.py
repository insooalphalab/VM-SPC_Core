"""9.201 박스 응축 용량 반응 · 민감도 · 폭 수준 통제 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_squeeze_dose.py   → results/fail_squeeze_dose.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT
from validate_fail_squeeze import collect, stat
from validate_recover_sector import load_events
from validate_target_gap import spearman_ci
from v2_config import results_dir

BINS = [("≤ 0.5", 0, 0.5), ("0.5–0.7", 0.5, 0.7), ("0.7–1.0", 0.7, 1.0), ("1.0–1.5", 1.0, 1.5), ("> 1.5", 1.5, 1e9)]
LAGS, THRS = (10, 20, 30), (0.6, 0.7, 0.8)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ns = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(ns, on=["code", "rec_date"], how="left")
    ev["R"] = ev.net / ev.sp
    ev["stop"] = ev.exit.str.contains("손절")
    keys = ["code", "entry_date", "sp", "R"]
    res = {"집합": {}}
    for sn, reg in (("주: 횡보·전환 비대량", "횡보·전환"), ("참고: 하락장 비대량", "하락장")):
        x = ev[(ev.reg == reg) & (ev.ns < 20)].reset_index(drop=True)
        d = {"n": int(len(x))}
        v = x[x.r20.notna()].copy()
        v["bin"] = [next(i for i, (_, lo, hi) in enumerate(BINS) if lo < r <= hi or (i == 0 and r <= hi)) for r in v.r20]
        d["1 용량 반응"] = {"구간": {nm: {"통계": stat(v[v.bin == i]), "판정": judge(v[v.bin == i][keys], rng)} for i, (nm, _, _) in enumerate(BINS)},
                          "스피어만(구간 순서 − R, 음수=좁을수록 좋음)": {pn: spearman_ci(s.assign(rb=-s.bin), "rb", "R", rng)
                                                          for pn, s in (("앞", v[v.entry_date < SPLIT]), ("최근", v[v.entry_date >= SPLIT]))}}
        d["2 민감도"] = {}
        for g in LAGS:
            for t in THRS:
                w = x[x[f"r{g}"].notna()]
                yes, no = w[w[f"r{g}"] <= t], w[w[f"r{g}"] > t]
                d["2 민감도"][f"g{g} t{t}"] = {"응축 비율": round(float(len(yes) / len(w)), 3), "응축": {"통계": stat(yes), "판정": judge(yes[keys], rng)},
                                             "응축 − 나머지": judge_diff(yes[keys], no[keys], rng)}
        med = float(v.W.median())
        d["3 폭 수준 통제"] = {"W 중앙값": round(med, 4)}
        for ln, m in (("좁음", v.W <= med), ("넓음", v.W > med)):
            y = v[m]
            yes, no = y[y.r20 <= 0.7], y[y.r20 > 0.7]
            d["3 폭 수준 통제"][ln] = {"B": {"통계": stat(yes), "판정": judge(yes[keys], rng)}, "비B": {"통계": stat(no), "판정": judge(no[keys], rng)},
                                    "B − 비B": judge_diff(yes[keys], no[keys], rng)}
        d["4 메커니즘"] = {}
        for nm, m in (("B 응축", v.r20 <= 0.7), ("나머지", v.r20 > 0.7)):
            y = v[m]
            row = {}
            for pn, z in (("앞", y[y.entry_date < SPLIT]), ("최근", y[y.entry_date >= SPLIT])):
                st = z[z.stop]
                row[pn] = {"n": int(len(z)), "손절률": round(float(z.stop.mean()), 3), "R": round(float(z.R.mean()), 2),
                           "손절 건수": int(len(st)), "손절 뒤 20일 수익%": round(float(st.post20.mean() * 100), 2) if st.post20.notna().any() else None,
                           "손절 뒤 20일 상승 비율": round(float((st.post20 > 0).mean()), 3) if st.post20.notna().any() else None}
            d["4 메커니즘"][nm] = row
        res["집합"][sn] = d
        print(sn, d["n"], {k: v_["스피어만(구간 순서 − R, 음수=좁을수록 좋음)"] for k, v_ in [("용량", d["1 용량 반응"])]} if False else "", flush=True)
    (results_dir() / "fail_squeeze_dose.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
