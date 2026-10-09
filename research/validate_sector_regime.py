"""9.253 상승장 돌파 전략의 장세 기준 — 코스피 장세 vs 자기 업종 장세 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_sector_regime.py   → results/sector_regime.json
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

from box_rules import BOX, EXIT_MA
from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_breakout_exits import simulate
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from validate_industry_action import sectors
from validate_sector_rotation import sector_index
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
REGS = ("상승장", "횡보·전환", "하락장")


def reg_of(k: pd.Series) -> pd.Series:
    ma = k.rolling(60).mean()
    up = (k > ma) & (ma > ma.shift(20))
    dn = (k < ma) & (ma < ma.shift(20))
    return pd.Series(np.where(up, "상승장", np.where(dn, "하락장", "횡보·전환")), index=k.index).where(ma.shift(20).notna())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    K = regime()
    sidx, grp = sector_index(sectors())
    SR = {s: reg_of(sidx[s]) for s in sidx.columns}
    bars = {}
    for code in validation_codes():
        if code not in grp.index or grp[code] not in SR:
            continue
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= 400:
            bars[code] = clean(b)
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    rows = []
    for code, b in bars.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(EXIT_MA).mean().to_numpy()
        rs = RS[code].reindex(idx).to_numpy()
        sr = SR[grp[code]].reindex(idx).to_numpy()
        busy = -1
        for t in range(max(int(idx.searchsorted(START)), 260), n - 2):
            if t <= busy or not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]):
                continue
            if not (rs[t] >= 0.70 and np.isfinite(atr[t])):
                continue
            e, stop = t + 1, c[t] - atr[t]
            if not o[e] > stop:
                continue
            ret, days = simulate(o, h, l, c, ma, atr, e, stop, (EXIT_MA, None, False, None, False, 120))
            busy = e + days - 1
            sp = max(1 - stop / o[e], 0.01)
            rows.append({"code": code, "entry_date": idx[e], "sp": sp, "net": ret - COST, "R": (ret - COST) / sp,
                         "K": K.get(idx[t]), "S": sr[t]})
    d = pd.DataFrame(rows).dropna(subset=["K", "S"])
    d.to_csv(results_dir() / "sector_regime_events.csv", index=False)
    yrs = (d.entry_date.max() - d.entry_date.min()).days / 365.25
    print("돌파", len(d), pd.crosstab(d.K, d.S).to_dict(), flush=True)
    cols = ["code", "entry_date", "sp", "R"]

    def desc(x):
        j = judge(x[cols], rng)
        return {"n": int(len(x)), "건/년": round(len(x) / yrs, 1), "승률": round(float((x.net > 0).mean()), 3) if len(x) else None,
                "수익 배수": pf(x.R) if len(x) else None, "판정": j}

    res = {"칸": {}}
    for k in REGS:
        for s in REGS:
            x = d[(d.K == k) & (d.S == s)]
            res["칸"][f"코스피 {k} · 업종 {s}"] = v = desc(x)
            j = v["판정"]
            print(f"코스피 {k} · 업종 {s}", len(x), v["건/년"], j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"),
                  j.get("상위1주 뺀 최근"), v["승률"], v["수익 배수"], j.get("판정"), flush=True)
    ku, su = d.K == "상승장", d.S == "상승장"
    q1 = judge_diff(d[ku & su][cols], d[ku & ~su][cols], rng)
    q2a = desc(d[~ku & su])
    q2b = judge_diff(d[~ku & su][cols], d[ku & su][cols], rng)
    res["Q1 코스피 상승 안: 업종 상승 − 업종 비상승"] = q1
    res["Q2 코스피 비상승 ∧ 업종 상승"] = q2a
    res["Q2 (코스피 비상승 ∧ 업종 상승) − (둘 다 상승)"] = q2b
    res["Q3 규칙"] = {"K 코스피 상승(현행)": desc(d[ku]), "S 업종 상승": desc(d[su]), "KS 둘 다": desc(d[ku & su]), "전체(장세 무관)": desc(d)}
    print("Q1", q1["앞"], q1["최근"], q1["최근 CI"], q1["최근1"], q1["최근2"], q1["판정"], flush=True)
    print("Q2 절대", q2a["n"], q2a["판정"].get("R 앞"), q2a["판정"].get("R 최근"), q2a["판정"].get("판정"), "| − 둘 다", q2b["앞"], q2b["최근"], q2b["최근 CI"], q2b["판정"], flush=True)
    for k2, v in res["Q3 규칙"].items():
        j = v["판정"]
        print("Q3", k2, v["n"], v["건/년"], j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), v["승률"], v["수익 배수"], j.get("판정"), flush=True)
    (results_dir() / "sector_regime.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
