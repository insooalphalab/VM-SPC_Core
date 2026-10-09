"""9.186 이평선 기울기 변곡점 매수 · 매도 + 15칸 계좌 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_slope_turn.py   → results/slope_turn.json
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

from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_gap_strategy import COST, CTRL, H, START, acct, cut, pth_for, stat
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

STRATS = [(f"{kind}{n} {flt}", kind, n, flt) for n in (20, 60) for kind in ("A", "B") for flt in ("필터없음", "60일선 위")]
EXITS = ("기울기", "60일선 이탈")


def first_after(mask):
    n = len(mask)
    a = np.full(n + 1, n, dtype=int)
    for i in range(n - 1, -1, -1):
        a[i] = i if mask[i] else a[i + 1]
    return a


def events_for(code, b, rng, out):
    n = len(b)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & (idx >= START)
    valid[max(n - H - 2, 0):] = False
    above = c > m60
    below60 = first_after(np.isfinite(m60) & (c < m60))
    S, nxtpos, nxtneg = {}, {}, {}
    for L in (20, 60):
        m = cs.rolling(L).mean().to_numpy()
        s = m / np.r_[np.full(5, np.nan), m[:-5]] - 1
        S[L] = s
        fin = np.isfinite(s)
        nxtpos[L], nxtneg[L] = first_after(fin & (s > 0)), first_after(fin & (s <= 0))
    sigs = {}
    for nm, kind, L, flt in STRATS:
        s = S[L]
        sp_ = np.r_[np.nan, s[:-1]]
        if kind == "A":
            sg = (s > 0) & (sp_ <= 0)
        else:
            m10 = pd.Series(s).rolling(10).min().to_numpy()
            sg = (sp_ < 0) & (s > sp_) & (sp_ <= np.r_[np.nan, m10[:-1]] + 1e-12)
        sg = sg & np.isfinite(s) & np.isfinite(sp_)
        sigs[nm] = (sg & valid & (above if flt == "60일선 위" else True), L)
    r = rng.random(n) < CTRL
    for flt in ("필터없음", "60일선 위"):
        sigs[f"대조 {flt}"] = (r & valid & (above if flt == "60일선 위" else True), None)
    for nm, (sg, L) in sigs.items():
        ctrl = L is None
        for ex in (EXITS if not ctrl else ("기울기20", "기울기60", "60일선 이탈")):
            busy = -1
            for p in np.flatnonzero(sg):
                p = int(p)
                if p + 1 <= busy or not (o[p + 1] > 0):
                    continue
                if ex == "60일선 이탈":
                    j = int(below60[p + 1])
                else:
                    Lx = L if not ctrl else int(ex[-2:])
                    q = int(nxtpos[Lx][p])
                    j = int(nxtneg[Lx][q + 1]) if q < n else n
                    j = max(j, p + 1)
                if j <= p + H - 1:
                    px, hold = o[j + 1], j - p + 1
                else:
                    px, hold = c[p + H], H
                e = o[p + 1]
                busy = p + hold
                out.append((nm, ex, code, idx[p + 1], hold, px / e - 1 - COST, max(1 - m60[p] / e, 0.01)))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows, bars = [], {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        bars[code] = b
        events_for(code, b, rng, rows)
    ev = pd.DataFrame(rows, columns=["strat", "exit", "code", "entry_date", "hold", "net", "sp"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["reg"] = regime().shift(1).reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    ev["R"] = ev.net / ev.sp
    cal_all = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    print("사건", len(ev), flush=True)
    k = load_bars(LONG_HISTORY, "069500")["close"]
    ref = {}
    for per, (lo, hi) in PERIODS.items():
        kk = k[(k.index >= (lo or ev.entry_date.min())) & (k.index < (hi or k.index[-1] + pd.Timedelta(days=1)))]
        yrs = (kk.index[-1] - kk.index[0]).days / 365.25
        cg, md = float((kk.iloc[-1] / kk.iloc[0]) ** (1 / yrs) - 1), float((kk / kk.cummax() - 1).min())
        ref[per] = {"총수익": round(float(kk.iloc[-1] / kk.iloc[0] - 1), 4), "연수익": round(cg, 4), "낙폭": round(md, 4), "연수익÷낙폭": round(cg / -md, 4)}
    res = {"사건": int(len(ev)), "KODEX200 보유": ref, "전략": {}}
    for (nm, ex), x in ev.groupby(["strat", "exit"], sort=False):
        x = x.sort_values("entry_date").reset_index(drop=True)
        key = f"{nm} | {ex}"
        pth_all = pth_for(x, bars, cal_all)
        out = {}
        for per in ("앞", "최근", "최근1", "최근2"):
            lo, hi = PERIODS[per]
            sub = cut(x, lo, hi)
            out[per] = {**stat(sub), "계좌": acct(sub, pth_all, cal_all)}
        if not nm.startswith("대조"):
            out["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng)
            out["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
        res["전략"][key] = out
        print(key, out["앞"]["n"], out["최근"]["n"], out["앞"]["계좌"].get("균등", {}).get("연수익÷낙폭"), out["최근"]["계좌"].get("균등", {}).get("연수익÷낙폭"), out.get("판정", {}).get("판정"), flush=True)
    (results_dir() / "slope_turn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
