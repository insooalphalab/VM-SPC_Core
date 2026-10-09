"""9.184 60일선 이격 기반 매수 전략 26개 + 15칸 계좌 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_gap_strategy.py   → results/gap_strategy.json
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

import validate_position_sizing as vps
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_compression_regime import regime
from validate_fail_doe_market import K, SPLIT, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST, H, START, CTRL = 0.003, 120, pd.Timestamp("2016-03-01"), 0.03
ENTRIES = ([(f"E1 돌파 ≤{x}% " + ("기울기 무관" if s is None else "기울기+"), ("E1", x / 100, s)) for x in (3, 6, 10) for s in (None, 10)]
           + [(f"E2 눌림 고점≥{p}% → ≤{g}%", ("E2", p / 100, g / 100)) for p in (10, 20) for g in (3, 5)]
           + [(f"E3 밴드 {lo}–{hi}%", ("E3", lo / 100, hi / 100)) for lo, hi in ((0, 3), (3, 8), (8, 15))])
EXITS = (60, 120)


def signal(kind, a, b, g, slope, gmax):
    gp = np.r_[np.nan, g[:-1]]
    ok = np.isfinite(g) & np.isfinite(slope)
    if kind == "E1":
        s = (g > 0) & (gp <= 0) & (g <= a)
        return s & ok & (slope > 0) if b is not None else s & ok
    if kind == "E2":
        return ok & (slope > 0) & (g > 0) & (gmax >= a) & (g <= b) & (gp > b)
    inb = (g > a) & (g <= b)
    inp = (gp > a) & (gp <= b)
    return ok & (slope > 0) & inb & ~inp


def events_for(code, b, rng, out):
    n = len(b)
    o, hi, lo, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cs = b["close"]
    m60, m120 = cs.rolling(60).mean().to_numpy(), cs.rolling(120).mean().to_numpy()
    slope = m60 / np.r_[np.full(10, np.nan), m60[:-10]] - 1
    g = c / m60 - 1
    gmax = pd.Series(g).shift(1).rolling(20).max().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & np.isfinite(m120) & (idx >= START)
    valid[max(n - H - 2, 0):] = False
    below = {60: np.isfinite(m60) & (c < m60), 120: np.isfinite(m120) & (c < m120)}
    nxt = {}
    for L, bl in below.items():
        a = np.full(n + 1, n, dtype=int)
        for i in range(n - 1, -1, -1):
            a[i] = i if bl[i] else a[i + 1]
        nxt[L] = a
    lines = {60: m60, 120: m120}
    sigs = {nm: signal(k, a, bb, g, slope, gmax) & valid for nm, (k, a, bb) in ENTRIES}
    ctrl = (c > m60) & (slope > 0) & valid & (rng.random(n) < CTRL)
    sigs["대조 무작위"] = ctrl
    for nm, sg in sigs.items():
        for L in EXITS:
            busy = -1
            for t in np.flatnonzero(sg):
                p = int(t)
                if p + 1 <= busy or not (o[p + 1] > 0):
                    continue
                j = int(nxt[L][p + 1])
                if j <= p + H - 1:
                    px, hold = o[j + 1], j - p + 1
                else:
                    px, hold = c[p + H], H
                e = o[p + 1]
                net = px / e - 1 - COST
                sp = max(1 - lines[L][p] / e, 0.01)
                busy = p + hold
                out.append((nm, L, code, idx[p + 1], hold, net, sp, g[p]))


def cut(x, lo, hi):
    m = pd.Series(True, index=x.index)
    if lo is not None:
        m &= x.entry_date >= lo
    if hi is not None:
        m &= x.entry_date < hi
    return x[m]


def pth_for(ev, bars, cal_all):
    out = []
    for x in ev.itertuples():
        b = bars[x.code]
        e = int(b.index.searchsorted(x.entry_date))
        days = b.index[e:e + int(x.hold)]
        v = b["close"].to_numpy(float)[e:e + int(x.hold)] / b["open"].to_numpy(float)[e]
        v[-1] = 1 + x.net
        s = cal_all.searchsorted(days)
        dense = pd.Series(v, index=s - s[0]).reindex(range(s[-1] - s[0] + 1)).ffill().to_numpy()
        out.append((int(s[0]), int(s[-1]), dense))
    return out


def acct(x, pth_all, cal_all):
    if len(x) < 5:
        return {"n": len(x)}
    off = int(cal_all.searchsorted(x.entry_date.min()))
    ii = x.index.to_numpy()
    pth = [(pth_all[i][0] - off, pth_all[i][1] - off, pth_all[i][2]) for i in ii]
    cal = cal_all[off:]
    d = x.entry_date.to_numpy().astype("int64")
    order = np.lexsort((x.sp.to_numpy(), d))
    r = {}
    for nm, mult in (("균등", np.ones(len(x))), ("K손절", np.minimum(1, K / x.sp.to_numpy()))):
        a = vps.account(cal, pth, mult, order)
        r[nm] = {k: round(float(a[k]), 4) for k in ("연수익", "낙폭", "연수익÷낙폭", "평균 노출", "진입", "슬롯 부족으로 못 산 사건")}
    return r


def stat(x):
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2) if len(x) else None, "승률": round(float((n > 0).mean()), 3) if len(x) else None,
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "보유일 중앙": float(x.hold.median()) if len(x) else None}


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
    ev = pd.DataFrame(rows, columns=["strat", "exit", "code", "entry_date", "hold", "net", "sp", "g"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    reg = regime().shift(1)
    ev["reg"] = reg.reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    ev["R"] = ev.net / ev.sp
    cal_all = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    print("사건", len(ev), ev.groupby("strat").size().to_dict(), flush=True)
    k = load_bars(LONG_HISTORY, "069500")["close"]
    ref = {}
    for per, (lo, hi) in PERIODS.items():
        kk = k[(k.index >= (lo or ev.entry_date.min())) & (k.index < (hi or k.index[-1] + pd.Timedelta(days=1)))]
        yrs = (kk.index[-1] - kk.index[0]).days / 365.25
        cg, md = float((kk.iloc[-1] / kk.iloc[0]) ** (1 / yrs) - 1), float((kk / kk.cummax() - 1).min())
        ref[per] = {"총수익": round(float(kk.iloc[-1] / kk.iloc[0] - 1), 4), "연수익": round(cg, 4), "낙폭": round(md, 4), "연수익÷낙폭": round(cg / -md, 4)}
    res = {"사건": int(len(ev)), "KODEX200 보유": ref, "전략": {}}
    names = [nm for nm, _ in ENTRIES] + ["대조 무작위"]
    for nm in names:
        for L in EXITS:
            x = ev[(ev.strat == nm) & (ev.exit == L)].sort_values("entry_date").reset_index(drop=True)
            key = f"{nm} | {L}일선 이탈"
            pth_all = pth_for(x, bars, cal_all)
            out = {}
            for per in ("앞", "최근", "최근1", "최근2"):
                lo, hi = PERIODS[per]
                sub = cut(x, lo, hi)
                out[per] = {**stat(sub), "계좌": acct(sub, pth_all, cal_all)}
            if nm != "대조 무작위":
                out["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng)
                out["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
            res["전략"][key] = out
            print(key, out["앞"]["n"], out["최근"]["n"], out["앞"]["계좌"].get("균등", {}).get("연수익÷낙폭"), out["최근"]["계좌"].get("균등", {}).get("연수익÷낙폭"), out.get("판정", {}).get("판정"), flush=True)
    (results_dir() / "gap_strategy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
