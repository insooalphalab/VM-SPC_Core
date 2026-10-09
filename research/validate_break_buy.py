"""9.171 이탈 직후(복귀 확인 전) 매수 + 이탈 저점 근처 손절 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_break_buy.py   → results/break_buy.json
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

import validate_box as vb
import validate_fail_doe_market as m
from box_rules import BOX
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime

MASS = 88
STOPS = ("저가", "저가×0.98", "저가−ATR")
HOLDS = (10, 20, 40)
CTRL_FRAC = 0.03
START = pd.Timestamp("2016-01-01")


def sim(o, h, lo, c, t, stop, H):
    e = o[t + 1]
    if not (e > 0 and stop > 0) or e <= stop:
        return None
    sp = max(1 - stop / e, 0.01)
    for k in range(t + 1, t + 1 + H):
        if lo[k] <= stop:
            px = min(stop, o[k]) if k > t + 1 else stop
            return (px / e - 1 - vb.COST) / sp
    return (c[t + H] / e - 1 - vb.COST) / sp


def stops_for(lo, atr, t):
    return {"저가": lo[t], "저가×0.98": lo[t] * 0.98, "저가−ATR": lo[t] - atr[t]}


def collect(rng):
    ev, ct, gap = [], [], 0
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        c, o, h, lo = (b[k].to_numpy(float) for k in ("close", "open", "high", "low"))
        pc = np.r_[np.nan, c[:-1]]
        tr = np.maximum(h - lo, np.maximum(abs(h - pc), abs(lo - pc)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        L = b["low"].rolling(BOX).min().shift(1).to_numpy()
        idx, n = b.index, len(c)
        for t in range(BOX + 1, n - max(HOLDS) - 1):
            if idx[t] < START or not np.isfinite(atr[t]):
                continue
            brk = np.isfinite(L[t]) and c[t] < L[t] and c[t - 1] >= L[t - 1]
            if brk:
                row = {"code": code, "date": idx[t], "entry_date": idx[t + 1], "depth": c[t] / L[t] - 1, "kind": "ev"}
                ss = stops_for(lo, atr, t)
                for sn, s in ss.items():
                    for H in HOLDS:
                        row[f"{sn}|{H}"] = sim(o, h, lo, c, t, s, H)
                gap += o[t + 1] <= lo[t]
                ev.append(row)
            elif rng.random() < CTRL_FRAC:
                row = {"code": code, "date": idx[t], "entry_date": idx[t + 1], "kind": "ct"}
                ss = stops_for(lo, atr, t)
                for sn, s in ss.items():
                    for H in HOLDS:
                        row[f"{sn}|{H}"] = sim(o, h, lo, c, t, s, H)
                ct.append(row)
    return pd.DataFrame(ev), pd.DataFrame(ct), int(gap)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev, ct, gap = collect(rng)
    reg = regime().shift(1)
    nb = ev.groupby("date").size()
    ev["mass"] = ev.date.map(nb) >= MASS
    for d in (ev, ct):
        d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    ev, ct = ev[ev.reg.isin(["횡보·전환", "하락장"])], ct[ct.reg.isin(["횡보·전환", "하락장"])]
    def pick(d, nm):
        if "mass" in d:
            d = d[d.mass] if nm.startswith("대량") else d[~d.mass]
        return d[d.reg == "횡보·전환"] if "횡보·전환 ·" in nm else d[d.reg == "하락장"] if "하락장 ·" in nm else d

    segs = ["주: 횡보·하락 · 비대량 이탈일", "횡보·전환 · 비대량", "하락장 · 비대량", "대량 이탈일(참고)"]
    res = {"사건": len(ev), "대조": len(ct), "갭 하락(진입가 ≤ 이탈일 저가) 사건 수(전체 이탈)": gap, "대량 이탈일 사건": int(ev.mass.sum())}
    for sname in segs:
        out = {}
        for col in [f"{s}|{H}" for s in STOPS for H in HOLDS]:
            a = ev.assign(R=ev[col])
            a = pick(a, sname).dropna(subset=["R"])
            cc = ct.assign(R=ct[col])
            cc = pick(cc, sname)
            cc = cc.dropna(subset=["R"])
            if len(a) < 30:
                out[col] = {"판정": "표본 부족", "n": len(a)}
                continue
            j = judge(a[["code", "entry_date", "R"]], rng)
            j["대조 R(최근)"] = round(float(cc[cc.entry_date >= m.SPLIT].R.mean()), 2)
            j["대조 R(앞)"] = round(float(cc[cc.entry_date < m.SPLIT].R.mean()), 2)
            j["이탈 − 대조"] = judge_diff(a[["code", "entry_date", "R"]], cc[["code", "entry_date", "R"]], rng)
            out[col] = j
        res[sname] = out
        if sname.startswith("주"):
            print(sname, json.dumps(out["저가|20"], ensure_ascii=False))
    (results_dir() / "break_buy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
