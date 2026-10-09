"""9.189 HTS 조건검색식(거래량 · 거래대금 · 이평 그물망 · 거래량 증가) 검증 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_hts_screen.py   → results/hts_screen.json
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

from describe_gap_band_period import diff_ci
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_gap_strategy import COST, START, cut
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

READS = {"M20": tuple(range(5, 101, 5)), "M4": (5, 10, 15, 20)}
H = 20


def events_for(code, b, out):
    n = len(b)
    o, c, v = b["open"].to_numpy(float), b["close"].to_numpy(float), b["volume"].to_numpy(float)
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & (idx >= START)
    valid[max(n - H - 3, 0):] = False
    val = c * v / 1e6
    A = v >= 1e7
    C = (val >= 1e5) & (val <= 5e5)
    D = (v - np.r_[np.nan, v[:-1]]) >= 1e6
    sigs = {("C0", "-"): A & C & valid, ("CD", "-"): A & C & D & valid}
    for nm, ws in READS.items():
        m = np.column_stack([cs.rolling(w).mean().to_numpy() for w in ws])
        B = np.isfinite(m).all(1) & (m.max(1) / m.min(1) - 1 <= 0.10)
        sigs[("S", nm)] = A & B & C & D & valid
        sigs[("CB", nm)] = A & B & C & valid
    for (strat, rd), sg in sigs.items():
        busy = -1
        for p in np.flatnonzero(sg):
            p = int(p)
            if p + 1 <= busy or not (o[p + 1] > 0):
                continue
            e = o[p + 1]
            busy = p + H
            out.append((strat, rd, code, idx[p + 1], o[p + 1 + 5] / e - 1 - COST, o[p + 1 + H] / e - 1 - COST, max(1 - m60[p] / e, 0.01)))


def st(x):
    n = x.net
    if not len(x):
        return {"n": 0}
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균20%": round(float(n.mean() * 100), 2), "평균5%": round(float(x.r5.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "종목 수": int(x.code.nunique())}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        events_for(code, clean(b), rows)
    ev = pd.DataFrame(rows, columns=["strat", "rd", "code", "entry_date", "r5", "net", "sp"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["reg"] = regime().shift(1).reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    ev["R"] = ev.net / ev.sp
    res = {"대조": {}, "S": {}}

    def grp(strat, rd):
        return ev[(ev.strat == strat) & (ev.rd == rd)].sort_values("entry_date").reset_index(drop=True)

    c0 = grp("C0", "-")
    res["대조"]["C0 유동성만"] = {p: st(cut(c0, *PERIODS[p])) for p in ("앞", "최근", "최근1", "최근2")}
    cd = grp("CD", "-")
    res["대조"]["CD 거래량 증가"] = {p: st(cut(cd, *PERIODS[p])) for p in ("앞", "최근", "최근1", "최근2")}
    for rd in READS:
        for strat in ("S", "CB"):
            x = grp(strat, rd)
            d = {p: st(cut(x, *PERIODS[p])) for p in ("앞", "최근", "최근1", "최근2")}
            if min(d["앞"]["n"], d["최근"]["n"]) >= 5:
                d["차이CI vs C0"] = {p: diff_ci(cut(x, *PERIODS[p]), cut(c0, *PERIODS[p]), rng) for p in ("앞", "최근")}
                d["차이CI vs CD"] = {p: diff_ci(cut(x, *PERIODS[p]), cut(cd, *PERIODS[p]), rng) for p in ("앞", "최근")} if strat == "S" else None
                d["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng) if min(d["앞"]["n"], d["최근"]["n"]) >= 30 else "표본 부족"
                d["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
                d["정보 있음"] = bool(d["차이CI vs C0"]["앞"][0] > 0 and d["차이CI vs C0"]["최근"][0] > 0 and min(d["앞"]["n"], d["최근"]["n"]) >= 100)
            res["S" if strat == "S" else "대조"][f"{strat} {rd}"] = d
            print(strat, rd, d["앞"]["n"], d["최근"]["n"], d.get("차이CI vs C0"), d.get("정보 있음"), flush=True)
    (results_dir() / "hts_screen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
