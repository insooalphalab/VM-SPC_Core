"""9.250 컵앤핸들 12조건 DOE — 기간 · 비율 · 위치 · 거래량 4요인 × 2수준, 장세별 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_cup_doe.py   → results/cup_doe.json · results/cup_doe_events.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd

from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
A_LV = {0: (20, 3, 30), 1: (35, 5, 20)}        # 컵 최소 · 손잡이 최소 · 최대
CELLS = list(itertools.product((0, 1), repeat=4))


def geometry(h, l, c, v, ma50, ma150, ma200, lo120, va50, t, a):
    """t일 돌파에 대한 A 수준 a의 컵 · 손잡이. 고정 조건을 통과하면 요인 판정용 값, 아니면 None."""
    cup_min, hmin, hmax = A_LV[a]
    if t - hmax - cup_min - 5 < 260:
        return None
    hs = t - hmax + int(np.argmax(h[t - hmax:t - hmin + 1]))
    if t - hs < hmin or t - hs > hmax:
        return None
    bp = h[hs]
    lo, hi = max(1, hs - 300), hs - cup_min
    if hi <= lo:
        return None
    ip = lo + int(np.argmax(h[lo:hi + 1]))
    P = h[ip]
    ib = ip + int(np.argmin(l[ip:hs]))
    cup_low = l[ib]
    if not (0.95 * P <= bp <= 1.05 * P) or hs - ib < 3 or ib - ip < 3:      # ⑤ 양쪽 고점 일치
        return None
    prior = P / lo120[ip - 1] - 1 if np.isfinite(lo120[ip - 1]) else np.nan
    if not (prior >= 0.30 or (np.isfinite(ma200[ip]) and ma200[ip] > ma200[ip - 20])):  # ① 사전 추세
        return None
    if np.mean(c[ip:hs] < ma150[ip:hs]) > 0.20:                                       # ② 장기 이평 지지
        return None
    if not v[ib:hs].mean() > v[ip:ib].mean():                                          # ⑪ 우측 반등 거래량 증가
        return None
    depth = 1 - cup_low / P
    hl = l[hs:t].min()
    height = P - cup_low
    return {"depth": depth, "hratio": (bp - hl) / height if height > 0 else np.inf,
            "pos": bool(hl > ma50[t - 1] and hl > cup_low + height / 2),
            "vol": bool(v[hs:t].mean() < va50[t] and v[t] >= 1.5 * va50[t])}


def ok_b(g, b):
    return (0.15 <= g["depth"] <= 0.35 and g["hratio"] <= 0.33) if b else (0.12 <= g["depth"] <= 0.50 and g["hratio"] <= 0.50)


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
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        cs = pd.Series(c)
        ma50, ma150, ma200 = (cs.rolling(w).mean().to_numpy() for w in (50, 150, 200))
        va50 = pd.Series(v).rolling(50).mean().shift(1).to_numpy()
        lo120 = pd.Series(l).rolling(120, min_periods=60).min().to_numpy()
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        rs = RS[code].reindex(b.index).to_numpy()
        n = len(c)
        busy = {cell: -1 for cell in CELLS}
        first = max(int(b.index.searchsorted(START)), 6)
        for t in range(first, n - 2):
            if not (c[t] > c[t - 5:t].max() and np.isfinite(atr[t]) and np.isfinite(ma50[t])):
                continue
            geo = {a: geometry(h, l, c, v, ma50, ma150, ma200, lo120, va50, t, a) for a in (0, 1)}
            sim = None
            for cell in CELLS:
                a, bb, cc, dd = cell
                g = geo[a]
                if g is None or t <= busy[cell] or not ok_b(g, bb) or (cc and not g["pos"]) or (dd and not g["vol"]):
                    continue
                bpv = h[t - A_LV[a][2] + int(np.argmax(h[t - A_LV[a][2]:t - A_LV[a][1] + 1]))]
                if not (c[t] > bpv >= c[t - 1]):
                    continue
                e, stop = t + 1, c[t] - atr[t]
                if not o[e] > stop:
                    continue
                if sim is None:
                    sim = simulate(o, h, l, c, ma50, atr, e, stop, EXITS["E2 50일선"])
                ret, days = sim
                busy[cell] = e + days - 1
                rows.append({"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan), "rs": rs[t], "sp": 1 - stop / o[e],
                             "A": a, "B": bb, "C": cc, "D": dd, "R": (ret - COST) / max(1 - stop / o[e], 0.01), "net": ret - COST})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "cup_doe_events.csv", index=False)
    print("사건(칸 중복 포함)", len(d), flush=True)
    base = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"])
    base = base[(base.reg == "상승장") & (base.rs >= 0.70)].assign(R=lambda z: z.R2)
    fb = base[["code", "entry_date", "R"]].assign(sp=base.stop_pct)
    res = {"현행 RS ≥ 70 박스 돌파(상승장) R": round(float(base.R.mean()), 2), "칸": {}, "주 효과": {}}
    for rg in REGS:
        for cell in CELLS:
            x = d[(d.reg == rg) & (d.A == cell[0]) & (d.B == cell[1]) & (d.C == cell[2]) & (d.D == cell[3])]
            j = judge(x[["code", "entry_date", "sp", "R"]], rng)
            out = {"판정": j}
            if rg == "상승장" and len(x) >= 30:
                out["− 현행 돌파"] = judge_diff(x[["code", "entry_date", "sp", "R"]], fb, rng)
            key = f"{rg} | A{cell[0]} B{cell[1]} C{cell[2]} D{cell[3]}"
            res["칸"][key] = out
            dv = out.get("− 현행 돌파") or {}
            print(key, j.get("n 앞/최근"), j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"), j.get("상위1주 뺀 최근"),
                  j.get("승률(R>0)"), j.get("수익 배수"), j.get("판정"), "| 현행 대비", dv.get("앞"), dv.get("최근"), dv.get("판정"), flush=True)
        for f in "ABCD":
            x = d[d.reg == rg]
            k1, k0 = x[x[f] == 1], x[x[f] == 0]
            k1 = k1.drop_duplicates(["code", "entry_date"])
            k0 = k0.drop_duplicates(["code", "entry_date"])
            keys = set(zip(k1.code, k1.entry_date))                   # 1(엄격)은 0(느슨)의 부분집합 — 0은 "느슨만 통과"로
            k0 = k0[[(a, b) not in keys for a, b in zip(k0.code, k0.entry_date)]]
            jd = judge_diff(k1[["code", "entry_date", "sp", "R"]], k0[["code", "entry_date", "sp", "R"]], rng)
            res["주 효과"][f"{rg} | {f}"] = {"n 1/0": [int(len(k1)), int(len(k0))], "R 1": round(float(k1.R.mean()), 2), "R 0": round(float(k0.R.mean()), 2), "차이": jd}
            print("주 효과", rg, f, len(k1), len(k0), round(float(k1.R.mean()), 2), round(float(k0.R.mean()), 2), "| 차이", jd["앞"], jd["최근"], jd["최근 CI"], jd["판정"], flush=True)
    (results_dir() / "cup_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
