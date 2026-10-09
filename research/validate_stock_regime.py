"""9.254 상승장 돌파 전략의 장세 기준 — 코스피 장세 × 종목 자체 장세 — docs/검증/05_장세.md 사전 등록 그대로.
사건은 9.253 (research/validate_sector_regime.py → results/sector_regime_events.csv)을 그대로 쓴다.

  python research/validate_stock_regime.py   → results/stock_regime.json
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

from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from validate_fail_doe_market import clean
from validate_sector_regime import REGS, reg_of
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sector_regime_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    T = []
    for code, g in d.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        r = reg_of(b["close"])
        pos = b.index.searchsorted(g.entry_date) - 2                         # 진입일 − 2 = 돌파 전날
        T += list(zip(g.index, [r.iloc[p] if p >= 0 else np.nan for p in pos]))
    d["T"] = pd.Series(dict(T))
    d = d.dropna(subset=["T"])
    yrs = (d.entry_date.max() - d.entry_date.min()).days / 365.25
    cols = ["code", "entry_date", "sp", "R"]
    print("돌파", len(d), {f"{k}·{t}": int(((d.K == k) & (d["T"] == t)).sum()) for k in REGS for t in REGS}, flush=True)

    def desc(x):
        j = judge(x[cols], rng)
        return {"n": int(len(x)), "건/년": round(len(x) / yrs, 1), "승률": round(float((x.net > 0).mean()), 3) if len(x) else None,
                "수익 배수": pf(x.R) if len(x) else None, "판정": j}

    res = {"칸": {}}
    for k in REGS:
        for t in REGS:
            x = d[(d.K == k) & (d["T"] == t)]
            res["칸"][f"코스피 {k} · 종목 {t}"] = v = desc(x)
            j = v["판정"]
            print(f"코스피 {k} · 종목 {t}", len(x), j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"),
                  j.get("상위1주 뺀 최근"), v["승률"], v["수익 배수"], j.get("판정"), flush=True)
    ku, tu = d.K == "상승장", d["T"] == "상승장"
    res["Q1 코스피 상승 안: 종목 상승 − 종목 비상승"] = q1 = judge_diff(d[ku & tu][cols], d[ku & ~tu][cols], rng)
    res["Q2 코스피 비상승 ∧ 종목 상승"] = q2a = desc(d[~ku & tu])
    res["Q2 (코스피 비상승 ∧ 종목 상승) − (둘 다 상승)"] = q2b = judge_diff(d[~ku & tu][cols], d[ku & tu][cols], rng)
    res["Q3 규칙"] = {"K 코스피 상승(현행)": desc(d[ku]), "T 종목 상승": desc(d[tu]), "KT 둘 다": desc(d[ku & tu]), "전체(장세 무관)": desc(d)}
    print("Q1", q1["앞"], q1["최근"], q1["최근 CI"], q1["최근1"], q1["최근2"], q1["상위1% 뺀 최근"], q1["판정"], flush=True)
    print("Q2 절대", q2a["n"], q2a["판정"].get("R 앞"), q2a["판정"].get("R 최근"), q2a["판정"].get("판정"), "| − 둘 다", q2b["앞"], q2b["최근"], q2b["최근 CI"], q2b["판정"], flush=True)
    for k2, v in res["Q3 규칙"].items():
        j = v["판정"]
        print("Q3", k2, v["n"], j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("상위1% 뺀 최근"), v["승률"], v["수익 배수"], j.get("판정"), flush=True)
    (results_dir() / "stock_regime.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
