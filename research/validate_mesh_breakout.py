"""9.190 그물망 상단 돌파 검증 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_mesh_breakout.py   → results/mesh_breakout.json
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
from validate_hts_screen import READS
from validate_slope_turn import first_after
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

H, H2 = 20, 60


def events_for(code, b, out):
    n = len(b)
    o, hi, lo, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & (idx >= START)
    valid[max(n - H2 - 3, 0):] = False
    val = c * v / 1e6
    A = v >= 1e7
    C = (val >= 1e5) & (val <= 5e5)
    D = (v - np.r_[np.nan, v[:-1]]) >= 1e6
    v20 = pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    V2 = v >= 2 * v20
    rng_ = hi - lo
    pierce = np.where(rng_ > 0, (hi - c) / np.where(rng_ > 0, rng_, 1), 0) >= 0.5
    sigs = {("C0", "-"): (A & C & valid, None)}
    for rd, ws in READS.items():
        m = np.column_stack([cs.rolling(w).mean().to_numpy() for w in ws])
        fin = np.isfinite(m).all(1)
        top = m.max(1)
        width = top / m.min(1) - 1
        conv = fin & (width <= 0.10)
        gp = np.r_[False, (c[:-1] <= top[:-1]) & fin[:-1]]
        G = conv & (c > top) & gp & valid
        sigs[("G", rd)] = (G, top)
        sigs[("GV", rd)] = (G & V2, top)
        sigs[("GL", rd)] = (G & A & C & D, top)
        sigs[("K1", rd)] = (conv & (c <= top) & valid, top)
    for (strat, rd), (sg, top) in sigs.items():
        for ex in (("X20", "XR") if strat in ("G", "GV", "GL") else ("X20",)):
            busy = -1
            below = first_after(np.isfinite(top) & (c < top)) if ex == "XR" else None
            for p in np.flatnonzero(sg):
                p = int(p)
                if p + 1 <= busy or not (o[p + 1] > 0):
                    continue
                e = o[p + 1]
                if ex == "X20":
                    j = p + H
                    px, hold = o[j + 1], j - p + 1
                    r5 = o[p + 6] / e - 1 - COST
                else:
                    j = max(int(below[p + 1]), p + 1)
                    if j <= p + H2 - 1:
                        px, hold = o[j + 1], j - p + 1
                    else:
                        px, hold = c[p + H2], H2
                    r5 = np.nan
                busy = p + hold
                re10 = bool((c[p + 1:p + 11] < top[p + 1:p + 11]).any()) if top is not None else False
                out.append((strat, rd, ex, code, idx[p + 1], hold, r5, px / e - 1 - COST, max(1 - m60[p] / e, 0.01), bool(pierce[p]), re10))


def st(x):
    if not len(x):
        return {"n": 0}
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "보유일 중앙": float(x.hold.median()), "종목 수": int(x.code.nunique())}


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
    ev = pd.DataFrame(rows, columns=["strat", "rd", "ex", "code", "entry_date", "hold", "r5", "net", "sp", "pierce", "re10"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["reg"] = regime().shift(1).reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    ev["R"] = ev.net / ev.sp
    print("사건", len(ev), flush=True)

    def grp(strat, rd, ex="X20"):
        return ev[(ev.strat == strat) & (ev.rd == rd) & (ev.ex == ex)].sort_values("entry_date").reset_index(drop=True)

    c0 = grp("C0", "-")
    res = {"C0": {p: st(cut(c0, *PERIODS[p])) for p in ("앞", "최근", "최근1", "최근2")}}
    for rd in READS:
        k1 = grp("K1", rd)
        g0 = grp("G", rd)
        res[f"K1 {rd}"] = {p: {**st(cut(k1, *PERIODS[p])), "평균5%": round(float(cut(k1, *PERIODS[p]).r5.mean() * 100), 2)} for p in ("앞", "최근", "최근1", "최근2")}
        for strat in ("G", "GV", "GL"):
            x = grp(strat, rd)
            d = {p: {**st(cut(x, *PERIODS[p])), "평균5%": round(float(cut(x, *PERIODS[p]).r5.mean() * 100), 2) if len(cut(x, *PERIODS[p])) else None} for p in ("앞", "최근", "최근1", "최근2")}
            xr = grp(strat, rd, "XR")
            d["XR"] = {p: st(cut(xr, *PERIODS[p])) for p in ("앞", "최근", "최근1", "최근2")}
            for nm, mask in (("피뢰침", x.pierce), ("재진입10", x.re10)):
                d[nm] = {p: {"예": st(cut(x[mask], *PERIODS[p])), "아니오": st(cut(x[~mask], *PERIODS[p]))} for p in ("앞", "최근")}
            if min(d["앞"]["n"], d["최근"]["n"]) >= 5:
                ctrls = {"K1": k1} if strat != "GL" else {"C0": c0, "G": g0}
                d["차이CI"] = {k: {p: diff_ci(cut(x, *PERIODS[p]), cut(cv, *PERIODS[p]), rng) for p in ("앞", "최근")} for k, cv in ctrls.items()}
                d["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng) if min(d["앞"]["n"], d["최근"]["n"]) >= 30 else "표본 부족"
                d["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
                d["정보 있음"] = bool(min(d["앞"]["n"], d["최근"]["n"]) >= 100 and all(v["앞"][0] > 0 and v["최근"][0] > 0 for v in d["차이CI"].values()))
            res[f"{strat} {rd}"] = d
            print(strat, rd, d["앞"]["n"], d["최근"]["n"], d.get("차이CI"), d.get("정보 있음"), flush=True)
    (results_dir() / "mesh_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
