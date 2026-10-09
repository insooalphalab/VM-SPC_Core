"""9.188 이평선 배열 상태별 매수 · 매도 타이밍 탐색 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_ma_alignment.py   → results/ma_alignment.json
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
from validate_gap_slope_exit import acct, stat
from validate_gap_strategy import COST, CTRL, H, START, cut, pth_for
from validate_slope_turn import first_after
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

NAMES = np.array(["종", "5", "20", "60", "120"])
HS = (5, 20, 60)
MIN_N = 1000
EXITS = ("Y0 20일 고정", "Y1 60일선 이탈", "Y2 매도 상태 진입")


def states(b):
    c = b["close"].to_numpy(float)
    cs = b["close"]
    m = [cs.rolling(k).mean().to_numpy() for k in (5, 20, 60, 120)]
    order = np.argsort(-np.vstack([c] + m), axis=0, kind="stable")
    code = (order * (5 ** np.arange(5))[:, None]).sum(0)
    return code, order, m


def label(code):
    d = [(code // 5 ** k) % 5 for k in range(5)]
    return ">".join(NAMES[x] for x in d)


def stage_a_events(code, b, out):
    n = len(b)
    o = b["open"].to_numpy(float)
    st, order, m = states(b)
    idx = b.index
    valid = np.isfinite(m[3]) & (idx >= START)
    valid[max(n - 62 - 1, 0):] = False
    chg = np.r_[False, st[1:] != st[:-1]] & valid
    for p in np.flatnonzero(chg):
        p = int(p)
        e = o[p + 1]
        if not (e > 0):
            continue
        out.append((int(st[p]), idx[p + 1]) + tuple(o[p + 1 + h] / e - 1 - COST for h in HS))


def stage_b_events(code, b, rng, buys, W, out):
    n = len(b)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    st, order, m = states(b)
    m60, m120 = m[2], m[3]
    idx = b.index
    valid = np.isfinite(m120) & (idx >= START)
    valid[max(n - H - 2, 0):] = False
    chg = np.r_[False, st[1:] != st[:-1]] & valid
    below60 = first_after(np.isfinite(m60) & (c < m60))
    inW = first_after(np.isin(st, list(W)))
    s10 = m60 / np.r_[np.full(10, np.nan), m60[:-10]] - 1
    sigs = {f"B{i + 1}": chg & (st == s) for i, s in enumerate(buys)}
    sigs["대조"] = (rng.random(n) < CTRL) & (c > m60) & (s10 > 0) & valid
    for nm, sg in sigs.items():
        for ex in EXITS:
            busy = -1
            for p in np.flatnonzero(sg):
                p = int(p)
                if p + 1 <= busy or not (o[p + 1] > 0):
                    continue
                if ex.startswith("Y0"):
                    j = p + 20
                elif ex.startswith("Y1"):
                    j = int(below60[p + 1])
                else:
                    j = int(inW[p + 1])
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
    bars, rows = {}, []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        bars[code] = b
        stage_a_events(code, b, rows)
    ev = pd.DataFrame(rows, columns=["st", "entry_date", "r5", "r20", "r60"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    print("상태 진입 사건", len(ev), "상태 수", ev.st.nunique(), flush=True)
    per = {p: PERIODS[p] for p in ("앞", "최근", "최근1", "최근2")}
    sub = {p: cut(ev, *per[p]) for p in per}
    base = {p: {f"r{h}": float(sub[p][f"r{h}"].mean()) for h in HS} for p in per}
    res = {"사건": int(len(ev)), "기준선(평균)": base, "상태": {}}
    tab = {}
    for s, g in ev.groupby("st"):
        d = {}
        for p in ("앞", "최근"):
            x = cut(g, *per[p])
            n = x.r20
            pos, neg = n[n > 0].sum(), -n[n < 0].sum()
            d[p] = {"n": int(len(x)), **{f"평균{h}%": round(float(x[f"r{h}"].mean() * 100), 2) if len(x) else None for h in HS},
                    "승률20": round(float((n > 0).mean()), 3) if len(x) else None, "수익배수20": round(float(pos / neg), 2) if neg > 0 else None}
        tab[int(s)] = d
    ok = [s for s, d in tab.items() if d["앞"]["n"] >= MIN_N and d["최근"]["n"] >= MIN_N]
    print("순위 대상 상태", len(ok), flush=True)
    a = pd.Series({s: tab[s]["앞"]["평균20%"] for s in ok})
    r = pd.Series({s: tab[s]["최근"]["평균20%"] for s in ok})
    res["스피어만(앞-최근, h=20)"] = round(float(a.rank().corr(r.rank())), 3)
    ranked = a.sort_values(ascending=False)
    top, bot = list(ranked.index[:10]), list(ranked.index[-10:])
    res["순위 대상 상태 수"] = len(ok)

    def ci_for(s, p):
        g = ev[ev.st == s]
        x = cut(g, *per[p]).assign(net=lambda d: d.r20)
        bsel = sub[p].assign(net=sub[p].r20)
        return diff_ci(x, bsel, rng)

    for grp, lst in (("상위", top), ("하위", bot)):
        res["상태"][grp] = {}
        for s in lst:
            d = {p: {**tab[s][p], "차이CI%p": ci_for(s, p), "기준선%": round(base[p]["r20"] * 100, 2)} for p in ("앞", "최근")}
            for p in ("최근1", "최근2"):
                x = cut(ev[ev.st == s], *per[p])
                d[p] = {"n": int(len(x)), "평균20%": round(float(x.r20.mean() * 100), 2) if len(x) else None, "기준선%": round(base[p]["r20"] * 100, 2)}
            d["확인"] = bool((grp == "상위" and d["앞"]["차이CI%p"][0] > 0 and d["최근"]["차이CI%p"][0] > 0)
                          or (grp == "하위" and d["앞"]["차이CI%p"][1] < 0 and d["최근"]["차이CI%p"][1] < 0))
            res["상태"][grp][label(s)] = d
            print(grp, label(s), d["앞"]["n"], d["앞"]["평균20%"], d["최근"]["n"], d["최근"]["평균20%"], d["확인"], flush=True)
    buys, W = top[:3], set(bot)
    res["매수 상태"] = [label(s) for s in buys]
    res["매도 상태 집합"] = [label(s) for s in bot]
    del ev, sub
    rows = []
    for code, b in bars.items():
        stage_b_events(code, b, rng, buys, W, rows)
    bev = pd.DataFrame(rows, columns=["strat", "exit", "code", "entry_date", "hold", "net", "sp"])
    bev["entry_date"] = pd.to_datetime(bev.entry_date)
    bev["reg"] = regime().shift(1).reindex(pd.DatetimeIndex(bev.entry_date), method="pad").to_numpy()
    bev["R"] = bev.net / bev.sp
    cal_all = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    k = load_bars(LONG_HISTORY, "069500")["close"]
    ref = {}
    for p, (lo, hi) in PERIODS.items():
        kk = k[(k.index >= (lo or bev.entry_date.min())) & (k.index < (hi or k.index[-1] + pd.Timedelta(days=1)))]
        yrs = (kk.index[-1] - kk.index[0]).days / 365.25
        cg, md = float((kk.iloc[-1] / kk.iloc[0]) ** (1 / yrs) - 1), float((kk / kk.cummax() - 1).min())
        ref[p] = {"연수익": round(cg, 4), "낙폭": round(md, 4), "연수익÷낙폭": round(cg / -md, 4)}
    res["KODEX200 보유"] = ref
    res["전략"] = {}
    for (nm, ex), x in bev.groupby(["strat", "exit"], sort=False):
        x = x.sort_values("entry_date").reset_index(drop=True)
        pth_all = pth_for(x, bars, cal_all)
        out = {}
        for p in ("앞", "최근", "최근1", "최근2"):
            sx = cut(x, *PERIODS[p])
            out[p] = {**stat(sx), "계좌": acct(sx, pth_all, cal_all)}
        if nm != "대조":
            out["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng)
            out["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
        res["전략"][f"{nm} | {ex}"] = out
        print(nm, ex, out["앞"]["n"], out["최근"]["n"], out["앞"]["계좌"].get("연수익÷낙폭"), out["최근"]["계좌"].get("연수익÷낙폭"), out.get("판정", {}).get("판정"), flush=True)
    (results_dir() / "ma_alignment.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
