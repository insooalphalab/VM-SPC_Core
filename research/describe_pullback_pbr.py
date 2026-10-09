"""보유 약세 판단(횡보 되돌림 주의 · 하락장 이익 실현 고려) 종목의 PBR 구간별 이후 성과와 되돌림 크기 — docs/검증/06_보유판단.md 9.130 서술(판정 없음).

  python research/describe_pullback_pbr.py   → results/pullback_pbr.json  (먼저 validate_hold_valuation_doe.py 와 같은 패널)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from client import dart_dir
from validate_compression_regime import regime
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT = pd.Timestamp("2021-06-01")
EDGES, LABS = [-1, 0.5, 0.8, 0.9, 0.95, 1.01], ["< 50%", "50–80%", "80–90%", "90–95%", "95–100%"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl = pnl[pnl.x20.notna()]
    pnl["trend"] = pnl.groupby("date")[["ma60", "ma120", "hi52", "rs"]].rank(pct=True).mean(axis=1, skipna=False)
    pnl["sT"] = pnl.groupby("date").trend.rank(pct=True)
    pnl["sM"] = pnl.groupby("date").ma60.rank(pct=True)
    pnl["reg"] = regime().reindex(pnl.date).to_numpy()
    cell = ((pnl.reg == "횡보·전환") & (pnl.sM > 0.8)) | ((pnl.reg == "하락장") & (pnl.sT > 0.8)) | ((pnl.reg == "상승장") & (pnl.sT > 0.8))
    pnl = pnl[cell]
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    rows = []
    for code, g in pnl.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        f = funda.get(code, {})
        if b is None or "eq" not in f:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        h, l, c = (b[k].to_numpy(float) for k in ("high", "low", "close"))
        eq = _asof(f["eq"], "equity", b.index)
        pbr = (b["close"] / eq.where(eq > 0)).to_numpy()
        for i, p in zip(g.index, b.index.searchsorted(g.date)):
            if p + 20 >= len(c) or not np.isfinite(pbr[p]):
                continue
            w = pbr[max(0, p - 1250):p + 1]
            w = w[np.isfinite(w)]
            if len(w) < 250:
                continue
            path = c[p:p + 21]
            run = np.maximum.accumulate(path)
            rows.append({"i": i, "pct": float((w <= pbr[p]).mean()), "dd_close": l[p + 1:p + 21].min() / c[p] - 1,
                         "mdd": float((path / run - 1).min()), "ret20": c[p + 20] / c[p] - 1})
    d = pnl.join(pd.DataFrame(rows).set_index("i"), how="inner")
    d["bin"] = pd.cut(d.pct, EDGES, labels=LABS)
    d.to_csv(results_dir() / "pullback_pbr_panel.csv", index=False)
    res = {}
    for rg in ("횡보·전환", "하락장", "상승장"):
        x = d[d.reg == rg]
        out = {}
        for lab, g in x.groupby("bin"):
            if not len(g):
                continue
            out[str(lab)] = {"건수": len(g), "20일 초과 앞 / 최근 %": [round(float(g[g.date < SPLIT].x20.mean() * 100), 2), round(float(g[g.date >= SPLIT].x20.mean() * 100), 2)],
                             "20일 안 최저(신호일 종가 대비) 중앙 · 하위 25%": [f"{g.dd_close.median():.1%}", f"{g.dd_close.quantile(0.25):.1%}"],
                             "20일 안 고점 대비 최대 낙폭 중앙 · 하위 25%": [f"{g.mdd.median():.1%}", f"{g.mdd.quantile(0.25):.1%}"],
                             "−10% 넘게 빠진 비율": round(float((g.dd_close <= -0.10).mean()), 3), "20일 뒤 수익 중앙": f"{g.ret20.median():+.1%}"}
        res[rg] = out
    (results_dir() / "pullback_pbr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for rg, out in res.items():
        print("==", rg)
        for k, v in out.items():
            print(" ", k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
