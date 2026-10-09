"""9.187 진입 17개(9.184 이격 13 + 9.186 기울기 4) × 청산 4개(60일선 이탈 · 기울기 하향 · 기울기 둔화) 15칸 계좌 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_gap_slope_exit.py   → results/gap_slope_exit.json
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
from describe_gap_band_period import diff_ci
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_gap_strategy import COST, CTRL, ENTRIES, H, START, cut, pth_for, signal
from validate_slope_turn import first_after
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

EXITS = ("X0 60일선 이탈", "X1 20일선 기울기 하향", "X2 60일선 기울기 하향", "X3 20일선 기울기 둔화")
SLOPE_ENTRIES = [(f"{k}{n} 60일선 위", k, n) for n in (20, 60) for k in ("A", "B")]


def events_for(code, b, rng, out):
    n = len(b)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    m120 = cs.rolling(120).mean().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & np.isfinite(m120) & (idx >= START)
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
    s10 = m60 / np.r_[np.full(10, np.nan), m60[:-10]] - 1
    g = c / m60 - 1
    gmax = pd.Series(g).shift(1).rolling(20).max().to_numpy()
    sigs = {nm: signal(k, a, bb, g, s10, gmax) & valid for nm, (k, a, bb) in ENTRIES}
    for nm, kind, L in SLOPE_ENTRIES:
        s = S[L]
        sp_ = np.r_[np.nan, s[:-1]]
        if kind == "A":
            sg = (s > 0) & (sp_ <= 0)
        else:
            m10 = pd.Series(s).rolling(10).min().to_numpy()
            sg = (sp_ < 0) & (s > sp_) & (sp_ <= np.r_[np.nan, m10[:-1]] + 1e-12)
        sigs[nm] = sg & np.isfinite(s) & np.isfinite(sp_) & valid & above
    sigs["대조"] = (rng.random(n) < CTRL) & above & (s10 > 0) & valid
    s20 = S[20]
    for nm, sg in sigs.items():
        for ex in EXITS:
            busy = -1
            for p in np.flatnonzero(sg):
                p = int(p)
                if p + 1 <= busy or not (o[p + 1] > 0):
                    continue
                if ex.startswith("X0"):
                    j = int(below60[p + 1])
                elif ex.startswith("X3"):
                    seg = s20[p:p + H + 1]
                    rm = np.maximum.accumulate(np.nan_to_num(seg, nan=-9.0))
                    hit = np.flatnonzero((rm[1:] > 0) & (seg[1:] <= 0.5 * rm[1:]))
                    j = p + 1 + int(hit[0]) if len(hit) else n
                else:
                    Lx = 20 if ex.startswith("X1") else 60
                    q = int(nxtpos[Lx][p])
                    j = max(int(nxtneg[Lx][q + 1]) if q < n else n, p + 1)
                if j <= p + H - 1:
                    px, hold = o[j + 1], j - p + 1
                else:
                    px, hold = c[p + H], H
                e = o[p + 1]
                busy = p + hold
                out.append((nm, ex, code, idx[p + 1], hold, px / e - 1 - COST, max(1 - m60[p] / e, 0.01)))


def acct(x, pth_all, cal_all):
    if len(x) < 5:
        return {"n": len(x)}
    off = int(cal_all.searchsorted(x.entry_date.min()))
    pth = [(pth_all[i][0] - off, pth_all[i][1] - off, pth_all[i][2]) for i in x.index.to_numpy()]
    d = x.entry_date.to_numpy().astype("int64")
    a = vps.account(cal_all[off:], pth, np.ones(len(x)), np.lexsort((x.sp.to_numpy(), d)))
    return {k: round(float(a[k]), 4) for k in ("연수익", "낙폭", "연수익÷낙폭", "평균 노출", "진입", "슬롯 부족으로 못 산 사건")}


def stat(x):
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "보유일 중앙": float(x.hold.median()),
            "보유일당 bp": round(float(n.sum() / x.hold.sum() * 1e4), 1)}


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
    groups = {}
    for (nm, ex), x in ev.groupby(["strat", "exit"], sort=False):
        x = x.sort_values("entry_date").reset_index(drop=True)
        groups[(nm, ex)] = x
        pth_all = pth_for(x, bars, cal_all)
        out = {}
        for per in ("앞", "최근"):
            lo, hi = PERIODS[per]
            sub = cut(x, lo, hi)
            out[per] = {**stat(sub), "계좌": acct(sub, pth_all, cal_all)}
        if nm != "대조":
            out["판정"] = judge(x[["code", "entry_date", "R", "sp"]], rng)
            out["장세 건수(최근)"] = x[x.entry_date >= SPLIT].reg.value_counts().to_dict()
        res["전략"][f"{nm} | {ex}"] = out
        print(nm, ex, out["앞"]["n"], out["최근"]["n"], out["앞"]["계좌"].get("연수익÷낙폭"), out["최근"]["계좌"].get("연수익÷낙폭"), out.get("판정", {}).get("판정"), flush=True)
    res["청산 효과"] = {}
    for nm in {n for n, _ in groups}:
        if nm == "대조":
            continue
        base = groups[(nm, EXITS[0])]
        for ex in EXITS[1:]:
            x = groups[(nm, ex)]
            bs, xs = res["전략"][f"{nm} | {EXITS[0]}"], res["전략"][f"{nm} | {ex}"]
            diff_a = xs["앞"]["평균%"] - bs["앞"]["평균%"]
            diff_r = xs["최근"]["평균%"] - bs["최근"]["평균%"]
            ci = diff_ci(x[x.entry_date >= SPLIT], base[base.entry_date >= SPLIT], rng)
            acc_ok = xs["최근"]["계좌"]["연수익÷낙폭"] >= bs["최근"]["계좌"]["연수익÷낙폭"]
            res["청산 효과"][f"{nm} | {ex}"] = {"앞 차이%p": round(diff_a, 2), "최근 차이%p": round(diff_r, 2), "최근 차이 CI": ci,
                                            "계좌 비율 최근 청산 vs X0": [xs["최근"]["계좌"]["연수익÷낙폭"], bs["최근"]["계좌"]["연수익÷낙폭"]],
                                            "개선 확인": bool(ci[0] > 0 and diff_a > 0 and acc_ok)}
    (results_dir() / "gap_slope_exit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
