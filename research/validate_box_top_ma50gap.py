"""9.221 박스 상단 돌파일의 50일선 이격 × 장세 — 되돌림 · 50일선 이탈 확률 · 보유 기대수익 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_box_top_ma50gap.py   → results/box_top_ma50gap.json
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

from box_rules import BOX
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, MAXH = 20, 120
BINS = [("<5%", -9, 0.05), ("5–10%", 0.05, 0.10), ("10–15%", 0.10, 0.15), ("15–25%", 0.15, 0.25), ("≥25%", 0.25, 99)]
REGS = ("상승장", "횡보·전환", "하락장")


def collect(reg) -> pd.DataFrame:
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c = (b[k].to_numpy(float) for k in ("open", "high", "close"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 61):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            last, e = t, t + 1
            j = next((k for k in range(e, min(e + MAXH, n - 1)) if c[k] < ma50[k]), min(e + MAXH, n - 1) - 1)
            w = e + 20
            peak = np.maximum.accumulate(h[e:w])
            below = c[e:e + 60] < ma50[e:e + 60]
            rows.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "D": c[t] / ma50[t] - 1,
                         "dd20": float((c[e:w] / peak - 1).min()), "low20": float(c[e:w].min() / o[e] - 1),
                         "brk20": bool(below[:20].any()), "brk60": bool(below.any()),
                         "H1": c[e + 19] / o[e] - 1, "H2": (o[j + 1] if j + 1 < n else c[j]) / o[e] - 1})
    return pd.DataFrame(rows)


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        out[pn] = {"n": int(len(d)), "되돌림 중앙%": round(float(d.dd20.median() * 100), 1), "되돌림 25%": round(float(d.dd20.quantile(0.25) * 100), 1),
                   "되돌림 10%": round(float(d.dd20.quantile(0.10) * 100), 1), "진입가 대비 최저 중앙%": round(float(d.low20.median() * 100), 1),
                   "50일선 이탈 20일": round(float(d.brk20.mean()), 3), "50일선 이탈 60일": round(float(d.brk60.mean()), 3),
                   "H1 평균%": round(float(d.H1.mean() * 100), 2), "H2 평균%": round(float(d.H2.mean() * 100), 2),
                   "H2 중앙%": round(float(d.H2.median() * 100), 2), "H2 상승 비율": round(float((d.H2 > 0).mean()), 3)}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ev["bin"] = np.searchsorted([0.05, 0.10, 0.15, 0.25], ev.D, side="right")
    print("사건", len(ev), flush=True)
    res = {"사건": int(len(ev)), "장세": {}}
    for rg in REGS:
        x = ev[ev.reg == rg]
        d = {"n": int(len(x)), "D 중앙%": round(float(x.D.median() * 100), 1), "구간": {}, "순위 상관": {}}
        for i, (nm, _, _) in enumerate(BINS):
            y = x[x.bin == i]
            d["구간"][nm] = {"통계": stat(y), "판 쪽 이득 판정(H2)": judge(pd.DataFrame({"code": y.code, "entry_date": y.entry_date, "sp": 1.0, "R": -y.H2 * 100}), rng)}
        for col in ("dd20", "H2"):
            d["순위 상관"][f"D − {col}"] = {pn: spearman_ci(z, "D", col, rng) for pn, z in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]))}
        res["장세"][rg] = d
        print(rg, {k: (v["통계"]["앞"].get("되돌림 중앙%"), v["통계"]["최근"].get("되돌림 중앙%"), v["통계"]["앞"].get("H2 평균%"), v["통계"]["최근"].get("H2 평균%"), v["판 쪽 이득 판정(H2)"].get("판정")) for k, v in d["구간"].items()}, flush=True)
    (results_dir() / "box_top_ma50gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
