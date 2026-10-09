"""돌파의 기저 크기(깊이 · 기간)와 저항 재도전 횟수 — 4수준 요인 + 정의 27조합 — docs/검증/04_돌파.md 9.116 사전 등록 그대로.

  python research/validate_base_size_touch.py   → results/base_size_touch.json  (먼저 validate_sideways_breakout.py)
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

import validate_rebreakout as vr
from build_winrate_table import pf
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
LOOK, T = 250, 0.15
GRID = list(itertools.product((0.98, 0.97, 0.95), (3, 5, 10), (1.00, 1.03, 1.05)))
BASE = (0.97, 5, 1.03)
LEVELS = {"D": ([-1, 0.15, 0.25, 0.35, 9], ["< 15%", "15–25%", "25–35%", "≥ 35%"]),
          "L": ([0, 60, 120, 200, 9999], ["30–60", "60–120", "120–200", "≥ 200"]),
          "K": ([0, 1.5, 2.5, 3.5, 999], ["1", "2", "3", "≥ 4"])}


def features(h, l, t: int, near: float, gap: int, tol: float) -> tuple[float, float, int]:
    H30 = h[t - 30:t].max()
    lo = max(0, t - LOOK)
    s = t - 30
    while s - 1 >= lo and h[s - 1] <= tol * H30:
        s -= 1
    seg_h, seg_l = h[s:t], l[s:t]
    Hb = seg_h.max()
    D = 1 - seg_l.min() / Hb
    idx = np.flatnonzero(seg_h >= near * Hb)
    K = 1 + int((np.diff(idx) > gap).sum()) if len(idx) else 0
    return D, float(t - s), K


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6), R=lambda z: z.R2).reset_index(drop=True)
    feats = {g: [] for g in GRID}
    keep = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        h, l = b["high"].to_numpy(float), b["low"].to_numpy(float)
        pos = b.index.searchsorted(g.entry_date) - 1
        for i, t in zip(g.index, pos):
            if t < 40:
                continue
            keep.append(i)
            for gg in GRID:
                feats[gg].append((i, *features(h, l, t, *gg)))
    d = d.loc[sorted(set(keep))]
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    cut1 = d.R.quantile(0.99)

    def factor_eff(x: pd.DataFrame, col: str, edges, labs, ci: bool = True):
        x = x.assign(lv=pd.cut(x[col], edges, labels=labs))
        top, bot = x[x.lv == labs[-1]], x[x.lv == labs[0]]
        if ci:
            o = vr.diff_ci(per(top, OLD, SPLIT), per(bot, OLD, SPLIT), rng)
            r = vr.diff_ci(per(top, SPLIT, END), per(bot, SPLIT, END), rng)
        else:
            o = (float(per(top, OLD, SPLIT).R.mean() - per(bot, OLD, SPLIT).R.mean()), np.nan, np.nan)
            r = (float(per(top, SPLIT, END).R.mean() - per(bot, SPLIT, END).R.mean()), np.nan, np.nan)
        h1 = float(per(top, SPLIT, HALF).R.mean() - per(bot, SPLIT, HALF).R.mean())
        h2 = float(per(top, HALF, END).R.mean() - per(bot, HALF, END).R.mean())
        lv = {str(k): {"건수": len(g), "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                       "승률": round(float((g.R > 0).mean()), 3), "수익 배수": pf(g.R)} for k, g in x.groupby("lv")}
        return o, r, h1, h2, lv

    def verdict(o, r, h1, h2):
        excl = lambda q: q[1] > 0 or q[2] < 0
        if abs(r[0]) >= T and abs(o[0]) >= T and np.sign(o[0]) == np.sign(r[0]) and excl(o) and excl(r):
            return "검증됨"
        if abs(r[0]) >= T and excl(r) and np.sign(h1) == np.sign(h2) == np.sign(r[0]):
            return "최근경향"
        return "아님"

    res = {"사건": len(d)}
    for gg in GRID:
        f = pd.DataFrame(feats[gg], columns=["i", "D", "L", "K"]).set_index("i")
        for col in ("D", "L", "K"):
            d.loc[f.index, f"{col}_{gg}"] = f[col]
        d.loc[f.index, f"S_{gg}"] = f.D * f.L
    out = {}
    for col in ("D", "L", "K", "S"):
        key = f"{col}_{BASE}"
        if col == "S":
            qs = d[key].quantile([0.25, 0.5, 0.75]).tolist()
            edges, labs = [-1, *qs, 1e9], ["Q1", "Q2", "Q3", "Q4"]
        else:
            edges, labs = LEVELS[col]
        o, r, h1, h2, lv = factor_eff(d.assign(**{col: d[key]}), col, edges, labs)
        v = verdict(o, r, h1, h2)
        sign = np.sign(r[0])
        same = 0
        for gg in GRID:
            k2 = f"{col}_{gg}"
            if col == "S":
                q2 = d[k2].quantile([0.25, 0.5, 0.75]).tolist()
                e2 = [-1, *q2, 1e9]
            else:
                e2 = edges
            oo, rr_, *_ = factor_eff(d.assign(**{col: d[k2]}), col, e2, labs, ci=False)
            same += int(np.sign(oo[0]) == np.sign(rr_[0]) == sign)
        trim = d[d.R <= cut1]
        ot, rt, *_ = factor_eff(trim.assign(**{col: trim[key]}), col, edges, labs, ci=False)
        adopt = v != "아님" and same / len(GRID) >= 0.8 and np.sign(ot[0]) == np.sign(rt[0]) == sign
        out[{"D": "깊이", "L": "기간", "K": "재도전 횟수", "S": "크기(깊이 × 기간)"}[col]] = {
            "최상위 − 최하위 앞 [CI]": [round(q, 2) for q in o], "최근 [CI]": [round(q, 2) for q in r], "반쪽": [round(h1, 2), round(h2, 2)],
            "판정": v, "27조합 중 같은 부호(두 기간)": f"{same}/{len(GRID)}", "상위 1% 뺀 앞 / 최근": [round(ot[0], 2), round(rt[0], 2)],
            "채택(칩 후보)": bool(adopt), "수준별": lv}
    res["요인"] = out
    x = d.assign(Dl=pd.cut(d[f"D_{BASE}"], *LEVELS["D"]), Kl=pd.cut(d[f"K_{BASE}"], *LEVELS["K"]))
    res["교차 D × K (R, 건수)"] = {f"{a} · K {b}": [round(float(g.R.mean()), 2), len(g)] for (a, b), g in x.groupby(["Dl", "Kl"]) if len(g)}
    (results_dir() / "base_size_touch.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
