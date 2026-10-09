"""9.222 박스 상단 돌파일의 20일선 이격 — 50일선 이격과 비교 · 더해 주는 정보 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_box_top_ma20gap.py   → results/box_top_ma20gap.json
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
from validate_box_top_ma50gap import GAP, MAXH, REGS, stat
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, START, clean
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

BINS20 = ["<3%", "3–6%", "6–10%", "10–15%", "≥15%"]
CUT20, CUT50 = [0.03, 0.06, 0.10, 0.15], [0.05, 0.10, 0.15, 0.25]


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
        ma20 = b["close"].rolling(20).mean().to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 61):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            last, e = t, t + 1
            j = next((k for k in range(e, min(e + MAXH, n - 1)) if c[k] < ma50[k]), min(e + MAXH, n - 1) - 1)
            w = e + 20
            peak = np.maximum.accumulate(h[e:w])
            below = c[e:e + 60] < ma50[e:e + 60]
            rows.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "D": c[t] / ma50[t] - 1, "D20": c[t] / ma20[t] - 1,
                         "dd20": float((c[e:w] / peak - 1).min()), "low20": float(c[e:w].min() / o[e] - 1),
                         "brk20": bool(below[:20].any()), "brk60": bool(below.any()),
                         "H1": c[e + 19] / o[e] - 1, "H2": (o[j + 1] if j + 1 < n else c[j]) / o[e] - 1})
    return pd.DataFrame(rows)


def within(x: pd.DataFrame, rng) -> dict:
    """D50 구간 안에서 D20 − dd20 순위 상관의 건수 가중 평균(블록 부트스트랩은 구간별 CI)."""
    out, w, s = {}, 0, 0.0
    for i in range(5):
        y = x[x.b50 == i]
        r = spearman_ci(y, "D20", "dd20", rng)
        out[f"D50 구간 {i}"] = r
        if "ρ" in r:
            w += r["n"]
            s += r["ρ"] * r["n"]
    out["가중 평균 ρ"] = round(s / w, 3) if w else None
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ev["b20"] = np.searchsorted(CUT20, ev.D20, side="right")
    ev["b50"] = np.searchsorted(CUT50, ev.D, side="right")
    print("사건", len(ev), "D20 − D50 순위 상관", round(float(ev[["D20", "D"]].corr("spearman").iloc[0, 1]), 3), flush=True)
    res = {"사건": int(len(ev)), "D20 − D50 순위 상관(전체)": round(float(ev[["D20", "D"]].corr("spearman").iloc[0, 1]), 3), "장세": {}}
    for rg in REGS:
        x = ev[ev.reg == rg]
        d = {"n": int(len(x)), "D20 중앙%": round(float(x.D20.median() * 100), 1), "구간": {}, "① 순위 상관": {}, "② 50일선 이격 구간 안": {}}
        for i, nm in enumerate(BINS20):
            y = x[x.b20 == i]
            d["구간"][nm] = {"통계": stat(y), "판 쪽 이득 판정(H2)": judge(pd.DataFrame({"code": y.code, "entry_date": y.entry_date, "sp": 1.0, "R": -y.H2 * 100}), rng)}
        for pn, z in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
            d["① 순위 상관"][pn] = {"D20 − dd20": spearman_ci(z, "D20", "dd20", rng), "D50 − dd20": spearman_ci(z, "D", "dd20", rng),
                                   "D20 − H2": spearman_ci(z, "D20", "H2", rng)}
            d["② 50일선 이격 구간 안"][pn] = within(z, rng)
        res["장세"][rg] = d
        print(rg, {pn: (v["D20 − dd20"].get("ρ"), v["D50 − dd20"].get("ρ")) for pn, v in d["① 순위 상관"].items()},
              {pn: v["가중 평균 ρ"] for pn, v in d["② 50일선 이격 구간 안"].items()}, flush=True)
    (results_dir() / "box_top_ma20gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
