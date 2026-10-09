"""9.219 보유 종목이 30일 박스 상단을 처음 넘었을 때 팔기 vs 계속 보유 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_box_top_hold.py   → results/box_top_hold.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from box_rules import BOX
from client import dart_dir
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, SAMPLE, MAXH = 20, 10, 120
HOLDS = ("H1 20일", "H2 50일선 이탈", "H3 60일")


def fwd(o, c, ma50, t):
    """t+1 시가 기준 세 가지 보유 수익. 자료가 모자라면 None."""
    e, n = t + 1, len(c)
    if e + 60 >= n:
        return None
    h1 = c[e + 19] / o[e] - 1
    j = next((k for k in range(e, min(e + MAXH, n - 1)) if c[k] < ma50[k]), min(e + MAXH, n - 1) - 1)
    h2 = (o[j + 1] if j + 1 < n else c[j]) / o[e] - 1
    h3 = c[e + 59] / o[e] - 1
    return h1, h2, h3


def collect(reg):
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    ev, base, dev = [], [], {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
        idx = b.index
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        ma60 = b["close"].rolling(60).mean()
        dev[code] = (b["close"] / ma60 - 1)
        f = funda.get(code, {})
        pbr = None
        if "eq" in f:
            eq = _asof(f["eq"], "equity", idx)
            pbr = (b["close"] / eq.where(eq > 0))
        start = max(int(idx.searchsorted(START)), 120)
        last = -GAP
        for t in range(start, len(c) - 61):
            if t % SAMPLE == 0:
                r = fwd(o, c, ma50, t)
                if r:
                    base.append({"code": code, "date": idx[t], "entry_date": idx[t + 1], "reg": reg.get(idx[t]), **dict(zip(HOLDS, r))})
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            r = fwd(o, c, ma50, t)
            if r is None:
                continue
            last = t
            pp = np.nan
            if pbr is not None and pd.notna(pbr.iloc[t]):
                w = pbr.iloc[max(0, t - 1250):t + 1].dropna()
                if len(w) >= 250:
                    pp = float((w <= pbr.iloc[t]).mean())
            ev.append({"code": code, "date": idx[t], "entry_date": idx[t + 1], "reg": reg.get(idx[t]), "pbr_pct": pp, **dict(zip(HOLDS, r))})
    ev, base = pd.DataFrame(ev), pd.DataFrame(base)
    rank = pd.DataFrame(dev).rank(axis=1, pct=True)
    ev["ma60_pct"] = [rank.at[d, c] if d in rank.index else np.nan for d, c in zip(ev.date, ev.code)]
    return ev, base


def stat(x: pd.DataFrame, col: str) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        v = d[col].dropna()
        if not len(v):
            out[pn] = {"n": 0}
            continue
        out[pn] = {"n": int(len(v)), "평균%": round(float(v.mean() * 100), 2), "중앙%": round(float(v.median() * 100), 2), "상승 비율": round(float((v > 0).mean()), 3),
                   "하위10%": round(float(v.quantile(0.1) * 100), 1), "상위10%": round(float(v.quantile(0.9) * 100), 1)}
    return out


def frame(x: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x[col] * 100})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev, base = collect(regime())
    print("사건", len(ev), "평소 표본", len(base), flush=True)
    masks = {"전체": lambda d: pd.Series(True, index=d.index), "60일선 위치 상위 10%": lambda d: d.ma60_pct >= 0.90,
             "PBR 5년 상위 20%": lambda d: d.pbr_pct >= 0.80, "둘 다": lambda d: (d.ma60_pct >= 0.90) & (d.pbr_pct >= 0.80)}
    res = {"사건": int(len(ev)), "평소 표본": int(len(base)), "칸": {}}
    for rg in ("상승장", "횡보·전환", "하락장"):
        x, bs = ev[ev.reg == rg], base[base.reg == rg]
        res["칸"][rg] = {"평소": {h: stat(bs, h) for h in HOLDS}}
        for mn, mf in masks.items():
            y = x[mf(x)]
            cell = {"n": int(len(y))}
            for h in HOLDS:
                cell[h] = {"통계": stat(y, h), "보유 판정": judge(frame(y, h), rng), "− 평소": judge_diff(frame(y, h), frame(bs, h), rng)}
            res["칸"][rg][mn] = cell
            print(rg, mn, len(y), {h: (cell[h]["통계"]["앞"].get("평균%"), cell[h]["통계"]["최근"].get("평균%"), cell[h]["보유 판정"].get("판정")) for h in HOLDS}, flush=True)
    (results_dir() / "box_top_hold.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
