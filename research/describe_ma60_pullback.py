"""60일선 위치 상위 %별 20일 안 되돌림 확률 — docs/검증/06_보유판단.md 9.181 서술(판정 없음).

  python research/describe_ma60_pullback.py   → results/ma60_pullback.json  (holding_factors_panel.csv 필요)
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

from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT = pd.Timestamp("2021-06-01")
H = 20
EDGES = [0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]
LABS = ["상위 0–5%", "5–10%", "10–20%", "20–30%", "30–50%", "50% 아래"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl["top"] = 1 - pnl.groupby("date").ma60.rank(pct=True)
    pnl["reg"] = regime().reindex(pnl.date).to_numpy()
    rows = []
    for code, g in pnl.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(axis=1)]
        c, l = b["close"].to_numpy(float), b["low"].to_numpy(float)
        ma = b["close"].rolling(60).mean().to_numpy()
        pos = b.index.searchsorted(g.date)
        for i, p in zip(g.index, pos):
            if p + H >= len(c) or not np.isfinite(ma[p]) or c[p] <= ma[p]:
                continue
            fc, fm = c[p + 1:p + H + 1], ma[p + 1:p + H + 1]
            path = c[p:p + H + 1]
            first = np.flatnonzero(fc <= fm)
            rows.append({"i": i, "A": bool(len(first)), "dayA": int(first[0]) + 1 if len(first) else np.nan,
                         "B": float((path / np.maximum.accumulate(path) - 1).min()) <= -0.05,
                         "C": float(l[p + 1:p + H + 1].min() / c[p] - 1) <= -0.10,
                         "ret": float(c[p + H] / c[p] - 1), "gap": float(c[p] / ma[p] - 1)})
    d = pnl.join(pd.DataFrame(rows).set_index("i"), how="inner")
    d["bin"] = pd.cut(d.top, EDGES, labels=LABS, include_lowest=True)

    def summ(g):
        return {"건수": int(len(g)), "60일선 이격 중앙": round(float(g.gap.median()), 3), "A 60일선 복귀": round(float(g.A.mean()), 3),
                "B 고점 −5%": round(float(g.B.mean()), 3), "C −10% 하락": round(float(g.C.mean()), 3),
                "복귀 일수 중앙": None if g.dayA.isna().all() else float(g.dayA.median()), "20일 수익 중앙": round(float(g.ret.median()), 4)}

    res = {"전체": {l: summ(g) for l, g in d.groupby("bin") if len(g)}}
    for nm, m in (("앞", d.date < SPLIT), ("최근", d.date >= SPLIT)):
        res[nm] = {l: summ(g) for l, g in d[m].groupby("bin") if len(g)}
    for rg in ("상승장", "횡보·전환", "하락장"):
        res[rg] = {l: summ(g) for l, g in d[d.reg == rg].groupby("bin") if len(g)}
    res["기준(전체 종가>60일선)"] = summ(d)
    for k, v in res.items():
        print(k)
        if "건수" in v:
            print(" ", v)
        else:
            for l, s in v.items():
                print(" ", l, s)
    (results_dir() / "ma60_pullback.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
