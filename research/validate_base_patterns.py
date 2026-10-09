"""오닐식 대표 기저 패턴 9종(룰북 수치 그대로) — docs/검증/02_패턴_레벨.md 9.115 사전 등록 그대로.

  python research/validate_base_patterns.py   → results/base_patterns.json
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

import validate_rebreakout as vr
from build_winrate_table import pf
from reclassify_recent import level_ci
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
START, SPLIT, HALF, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
NAMES = ["1 컵앤핸들", "2 이중 바닥", "3 접시형", "4 평면형", "5 사각 박스", "6 계단식", "7 하이 타이트 플래그", "8 3개 종가 밀집", "9 숏 스트로크"]


class S:
    """한 종목의 배열과 보조 계산."""

    def __init__(self, b: pd.DataFrame):
        self.o, self.h, self.l, self.c, self.v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        c = pd.Series(self.c)
        self.ma50 = c.rolling(50).mean().to_numpy()
        self.ma50_up = self.ma50 > np.r_[[np.nan] * 10, self.ma50[:-10]]
        self.va20 = pd.Series(self.v).rolling(20).mean().shift(1).to_numpy()
        self.va50 = pd.Series(self.v).rolling(50).mean().shift(1).to_numpy()
        self.lo120 = pd.Series(self.l).rolling(120, min_periods=60).min().to_numpy()

    def prior(self, i: int) -> float:
        """기저 시작 i의 고가 ÷ 그 전 120일 최저가 − 1."""
        if i < 1 or not np.isfinite(self.lo120[i - 1]):
            return np.nan
        return self.h[i] / self.lo120[i - 1] - 1


def bp_cup(s: S, t: int):
    h, l = s.h, s.l
    if t < 340:
        return None
    hs = t - 25 + int(np.argmax(h[t - 25:t - 4]))          # 손잡이 시작(최근 5–25일 최고가일)
    bp = h[hs]
    if t - hs < 5:
        return None
    lo, hi = max(0, hs - 300), hs - 30
    if hi <= lo:
        return None
    ip = lo + int(np.argmax(h[lo:hi]))
    P = h[ip]
    cup_low = l[ip:hs].min()
    depth = 1 - cup_low / P
    if not (0.12 <= depth <= 0.35 and bp >= 0.90 * P and bp <= 1.02 * P):
        return None
    hl = l[hs:t].min()
    if 1 - hl / bp > 0.15 or hl < (P + cup_low) / 2 or s.prior(ip) < 0.25:
        return None
    return bp


def bp_double(s: S, t: int):
    h, l = s.h, s.l
    if t < 280:
        return None
    for ip in (t - 150 + int(np.argmax(h[t - 150:t - 34])),):
        P = h[ip]
        if t - ip < 35:
            return None
        a0, a1 = ip + 5, t - 15
        if a1 - a0 < 5:
            return None
        b1 = a0 + int(np.argmin(l[a0:a1]))
        if t - b1 < 12:
            return None
        m = b1 + 1 + int(np.argmax(h[b1 + 1:t - 5]))
        if m - b1 < 5 or t - m < 6:
            return None
        b2 = m + 1 + int(np.argmin(l[m + 1:t]))
        if b2 - m < 5:
            return None
        depth = 1 - min(l[b1], l[b2]) / P
        M = h[m]
        if not (0.20 <= depth <= 0.50 and 0.80 * P <= M <= 0.92 * P and 0.95 * l[b1] <= l[b2] <= 1.05 * l[b1]):
            return None
        if (s.c[b2:t] > M).any() or s.prior(ip) < 0.20 or not s.v[t] >= 1.5 * s.va50[t]:
            return None
        return M
    return None


def bp_saucer(s: S, t: int):
    h, l = s.h, s.l
    if t < 320:
        return None
    lo, hi = t - 300, t - 34
    ip = lo + int(np.argmax(h[lo:hi]))
    P = h[ip]
    n = t - ip
    if n < 35 or (h[ip + 1:t] > P).any():
        return None
    seg = l[ip:t]
    depth = 1 - seg.min() / P
    pos = int(np.argmin(seg)) / n
    if not (0.08 <= depth < 0.20 and 1 / 3 <= pos <= 2 / 3):
        return None
    return P


def flat_like(s: S, t: int, nmin: int, nmax: int, prior_min: float | None, loose: float | None):
    h, l, c = s.h, s.l, s.c
    if t < nmax + 130:
        return None
    best = None
    for n in range(nmin, nmax + 1):
        hh, ll = h[t - n:t].max(), l[t - n:t].min()
        if hh / ll - 1 <= 0.15:
            best = (n, hh)
    if best is None:
        return None
    n, hh = best
    if prior_min is not None and s.prior(t - n) < prior_min:
        return None
    if loose is not None and np.mean(np.abs(np.diff(c[t - n:t]) / c[t - n:t - 1])) > loose:
        return None
    return hh


def bp_ascending(s: S, t: int):
    h, l = s.h, s.l
    if t < 220:
        return None
    w0 = t - 80
    piv = [i for i in range(w0 + 5, t - 5) if h[i] == h[i - 5:i + 6].max()]
    if len(piv) < 3:
        return None
    piv = piv[-3:]
    if piv[-1] - piv[0] < 20 or t - piv[0] > 80 or t - piv[0] < 45:
        return None
    if not (h[piv[0]] < h[piv[1]] < h[piv[2]]):
        return None
    lows = []
    for k, i in enumerate(piv):
        j = piv[k + 1] if k + 1 < len(piv) else t
        pl = l[i:j].min()
        dd = 1 - pl / h[i]
        if not 0.10 <= dd <= 0.20:
            return None
        lows.append(pl)
    if not (lows[0] < lows[1] < lows[2]) or s.prior(piv[0]) < 0.20:
        return None
    return h[piv[-1]]


def bp_htf(s: S, t: int):
    h, l = s.h, s.l
    if t < 80:
        return None
    for k in range(15, 26):
        ip = t - k
        P = h[ip]
        if (h[ip + 1:t] > P).any():
            continue
        if P / l[ip - 40:ip - 19].min() - 1 < 1.0 and P / l[ip - 40:ip].min() - 1 < 1.0:
            continue
        if 1 - l[ip:t].min() / P > 0.25:
            continue
        return h[ip:t].max()
    return None


def bp_tight(s: S, t: int, band: float, vmul: float, rng_max: float | None):
    c, h, l = s.c, s.h, s.l
    if t < 60 or not (np.isfinite(s.ma50[t - 1]) and c[t - 1] > s.ma50[t - 1] and s.ma50_up[t - 1]):
        return None
    w = slice(t - 3, t)
    if c[w].max() / c[w].min() - 1 > band or not s.v[w].mean() < vmul * s.va20[t - 3]:
        return None
    if rng_max is not None and ((h[w] - l[w]) / c[w] > rng_max).any():
        return None
    return h[w].max()


FUNCS = [bp_cup, bp_double, bp_saucer,
         lambda s, t: flat_like(s, t, 25, 60, 0.30, None),
         lambda s, t: flat_like(s, t, 20, 35, None, 0.025),
         bp_ascending, bp_htf,
         lambda s, t: bp_tight(s, t, 0.015, 0.8, None),
         lambda s, t: bp_tight(s, t, 0.01, 0.7, 0.03)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    bars = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= 400:
            bars[code] = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    rows = []
    for code, b in bars.items():
        s = S(b)
        o, h, l, c = s.o, s.h, s.l, s.c
        n = len(c)
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        rs = RS[code].reindex(b.index).to_numpy()
        busy = [-1] * len(FUNCS)
        first = max(int(b.index.searchsorted(START)), 6)
        cand = [t for t in range(first, n - 2) if c[t] > c[t - 5:t].max() and np.isfinite(atr[t]) and np.isfinite(s.ma50[t])]
        for t in cand:
            for k, f in enumerate(FUNCS):
                if t <= busy[k]:
                    continue
                bp = f(s, t)
                if bp is None or not (c[t] > bp >= c[t - 1]):
                    continue
                e, stop = t + 1, c[t] - atr[t]
                if not o[e] > stop:
                    continue
                ret, days = simulate(o, h, l, c, s.ma50, atr, e, stop, EXITS["E2 50일선"])
                busy[k] = e + days - 1
                rows.append({"code": code, "pattern": NAMES[k], "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan),
                             "rs": rs[t], "R": (ret - COST) / max(1 - stop / o[e], 0.01)})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "base_patterns_events.csv", index=False)
    base = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"])
    base = base[(base.reg == "상승장") & (base.rs >= 0.70)].assign(R=lambda z: z.R2)

    def level(x: pd.DataFrame) -> dict:
        per = lambda lo, hi: x[(x.entry_date >= lo) & (x.entry_date < hi)]
        o_, r2 = per(START, SPLIT), per(SPLIT, END)
        oc = level_ci(o_, rng) if len(o_) >= 30 else (np.nan,) * 3
        rc = level_ci(r2, rng) if len(r2) >= 30 else (np.nan,) * 3
        h1, h2 = float(per(SPLIT, HALF).R.mean()), float(per(HALF, END).R.mean())
        if len(o_) < 30 or len(r2) < 30:
            v_ = "표본 부족"
        elif rc[0] >= 0.20 and rc[1] > 0:
            v_ = "검증됨" if oc[0] >= 0.20 and oc[1] > 0 else ("최근경향" if min(h1, h2) >= 0.10 else "아님")
        else:
            v_ = "아님"
        return {"건수 앞/최근": [len(o_), len(r2)], "앞 R [CI]": [round(q, 2) for q in oc], "최근 R [CI]": [round(q, 2) for q in rc],
                "반쪽": [round(h1, 2), round(h2, 2)], "승률": round(float((x.R > 0).mean()), 3) if len(x) else None,
                "R": round(float(x.R.mean()), 2) if len(x) else None, "수익 배수": pf(x.R) if len(x) else None, "판정": v_}

    res = {"사건": len(d), "현행 상승장 RS ≥ 70 박스 돌파 R": round(float(base.R.mean()), 2)}
    for nm in NAMES:
        x = d[d.pattern == nm]
        out = {rg: level(x[x.reg == rg]) for rg in REGS}
        up = x[(x.reg == "상승장")]
        cmp = {}
        for pn, lo, hi in (("앞", START, SPLIT), ("최근", SPLIT, END)):
            a = up[(up.entry_date >= lo) & (up.entry_date < hi)]
            bb = base[(base.entry_date >= lo) & (base.entry_date < hi)]
            cmp[pn] = [round(q, 2) for q in vr.diff_ci(a, bb, rng)] if len(a) >= 30 else None
        out["상승장 − 현행 돌파 R [CI]"] = cmp
        out["상승장 추가 후보"] = bool(cmp["앞"] and cmp["최근"] and cmp["최근"][0] >= 0.15 and cmp["앞"][0] > 0 and out["상승장"]["판정"] != "아님")
        out["서술: 상승장 RS ≥ 70"] = level(up[up.rs >= 0.70])
        res[nm] = out
    (results_dir() / "base_patterns.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm in NAMES:
        r = res[nm]
        print(nm, "|", " · ".join(f"{rg} {r[rg]['건수 앞/최근']} {r[rg]['앞 R [CI]'][0]}/{r[rg]['최근 R [CI]'][0]} {r[rg]['승률']} ×{r[rg]['수익 배수']} {r[rg]['판정']}" for rg in REGS),
              "| 현행 대비", r["상승장 − 현행 돌파 R [CI]"], r["상승장 추가 후보"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
