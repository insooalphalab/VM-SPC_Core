"""9.177 하락형(천정) 차트패턴 5종 경고 신호 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_top_patterns.py   → results/top_patterns.json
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

import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime

START = pd.Timestamp("2016-01-01")
PATS = ("헤드앤숄더", "이중 천정", "상승 쐐기", "하락 삼각", "섬꼴")
REGS = ("상승장", "횡보·전환", "하락장")
CTRL = 0.03
FWD = (20, 60)


def pivots(x, hi):
    n = len(x)
    out = []
    for i in range(3, n - 3):
        w = x[i - 3:i + 4]
        if hi and x[i] >= w.max() and x[i] > x[i - 3:i].max():
            out.append(i)
        if (not hi) and x[i] <= w.min() and x[i] < x[i - 3:i].min():
            out.append(i)
    return np.array(out, dtype=int)


def slope_mean(y, N):
    xm = (N - 1) / 2
    w = np.arange(N) - xm
    sxx = (w ** 2).sum()
    s = np.convolve(y, w[::-1], "valid") / sxx
    mu = np.convolve(y, np.ones(N) / N, "valid")
    pad = np.full(N - 1, np.nan)
    return np.r_[pad, s], np.r_[pad, mu]


def signals(o, h, l, c):
    n = len(c)
    sig = {p: np.zeros(n, bool) for p in PATS}
    ph, pl = pivots(h, True), pivots(l, False)
    lbH = np.array([l[ph[j]:ph[j + 1] + 1].min() for j in range(len(ph) - 1)]) if len(ph) > 1 else np.array([])
    low120 = pd.Series(l).rolling(121, min_periods=60).min().to_numpy()
    t = np.arange(n)
    kH = np.searchsorted(ph, t - 3, side="right")
    kL = np.searchsorted(pl, t - 3, side="right")
    cp = np.r_[np.nan, c[:-1]]
    for i in range(4, n):
        k = kH[i]
        if k >= 3:
            j1, j2, j3 = k - 3, k - 2, k - 1
            i1, i2, i3 = ph[j1], ph[j2], ph[j3]
            h1, h2, h3 = h[i1], h[i2], h[i3]
            if i2 - i1 >= 5 and i3 - i2 >= 5 and i3 - i1 <= 120 and h2 > max(h1, h3) and abs(h1 - h3) / max(h1, h3) <= 0.03 \
                    and np.isfinite(low120[i2]) and h2 / low120[i2] - 1 >= 0.20 and i - i3 <= 30:
                neck = min(lbH[j1], lbH[j2])
                if c[i] < neck <= cp[i]:
                    sig["헤드앤숄더"][i] = True
        if k >= 2:
            j1, j2 = k - 2, k - 1
            i1, i2 = ph[j1], ph[j2]
            h1, h2 = h[i1], h[i2]
            if 20 <= i2 - i1 <= 90 and abs(h1 - h2) / max(h1, h2) <= 0.02 and i - i2 <= 30:
                v = lbH[j1]
                dep = (max(h1, h2) - v) / max(h1, h2)
                if 0.10 <= dep <= 0.35 and c[i] < v <= cp[i]:
                    sig["이중 천정"][i] = True
        kl = kL[i]
        if kl >= 2 and k >= 3:
            l1, l2 = l[pl[kl - 2]], l[pl[kl - 1]]
            if pl[kl - 2] >= i - 60 and abs(l1 - l2) / min(l1, l2) <= 0.015:
                sup = min(l1, l2)
                a, b, d = h[ph[k - 3]], h[ph[k - 2]], h[ph[k - 1]]
                if a > b > d and ph[k - 3] >= i - 90 and (a - sup) / a >= 0.10 and c[i] < sup <= cp[i]:
                    sig["하락 삼각"][i] = True
    atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - cp), abs(l - cp)))).rolling(14).mean().to_numpy()
    for N in (30, 40):
        sH, mH = slope_mean(h, N)
        sL, mL = slope_mean(l, N)
        for i in range(N + 1, n):
            s = i - 1
            if sH[s] > 0 and sL[s] > 0 and sL[s] > sH[s]:
                line = mL[s] + sL[s] * ((N - 1) / 2 + 1)
                if c[i] < line and c[i] < o[i] and (o[i] - c[i]) >= 0.5 * atr[i]:
                    sig["상승 쐐기"][i] = True
    for g in range(1, n - 12):
        if l[g] > h[g - 1] * 1.01:
            lowmin = l[g]
            for j in range(g + 1, min(g + 11, n)):
                if l[j - 1] <= h[g - 1]:
                    break
                lowmin = min(lowmin, l[j - 1])
                if h[j] < lowmin and h[j] < l[j - 1]:
                    sig["섬꼴"][j] = True
                    break
    return sig


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        sig = signals(o, h, l, c)
        def meas(t):
            if t + 1 + max(FWD) >= n or not o[t + 1] > 0:
                return None
            return {f"r{H}": (c[t + H] / o[t + 1] - 1) * 100 for H in FWD}
        for p in PATS:
            last = -99
            for t in np.where(sig[p])[0]:
                if t - last < 20:
                    continue
                last = t
                if idx[t] < START:
                    continue
                r = meas(t)
                if r:
                    rows.append({"pat": p, "code": code, "date": idx[t], "entry_date": idx[min(t + 1, n - 1)], **r})
        for t in np.where(rng.random(n) < CTRL)[0]:
            if idx[t] < START:
                continue
            r = meas(t)
            if r:
                rows.append({"pat": "ct", "code": code, "date": idx[t], "entry_date": idx[t + 1], **r})
    d = pd.DataFrame(rows)
    reg = regime()
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.date), method="pad").to_numpy()
    res = {"건수": d.groupby("pat").size().to_dict()}
    for p in PATS:
        res[p] = {}
        for rg in REGS:
            e, ct = d[(d.pat == p) & (d.reg == rg)], d[(d.pat == "ct") & (d.reg == rg)]
            out = {}
            for H in FWD:
                if len(e[e.entry_date >= m.SPLIT]) < 30:
                    out[f"{H}"] = {"판정": "표본 부족", "n": [int((e.entry_date < m.SPLIT).sum()), int((e.entry_date >= m.SPLIT).sum())]}
                    continue
                a = e.assign(R=-e[f"r{H}"])[["code", "entry_date", "R"]]
                cc = ct.assign(R=-ct[f"r{H}"])[["code", "entry_date", "R"]]
                j = judge_diff(a, cc, rng)
                f = lambda x, s: round(float(x[x.entry_date >= m.SPLIT][f"r{H}"].mean()) if s else float(x[x.entry_date < m.SPLIT][f"r{H}"].mean()), 2)
                j["n 앞/최근"] = [int((e.entry_date < m.SPLIT).sum()), int((e.entry_date >= m.SPLIT).sum())]
                j["신호 평균% 앞/최근"] = [f(e, 0), f(e, 1)]
                j["대조 평균% 앞/최근"] = [f(ct, 0), f(ct, 1)]
                er = e[e.entry_date >= m.SPLIT][f"r{H}"]
                cr = ct[ct.entry_date >= m.SPLIT][f"r{H}"]
                j["20/60일 뒤 하락 비율 최근 신호/대조"] = [round(float((er < 0).mean()), 3), round(float((cr < 0).mean()), 3)]
                out[f"{H}"] = j
            res[p][rg] = out
    (results_dir() / "top_patterns.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(res["건수"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
