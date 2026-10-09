"""보유 판단 × PBR 밴드 상단 — 비싼 자리의 강한 종목은 더 되돌리는가 — docs/검증/06_보유판단.md 9.128 사전 등록 그대로.

  python research/validate_hold_valuation.py   → results/hold_valuation.json  (9.80 패널)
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
from validate_holding_factors import boot
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl["trend"] = pnl.groupby("date")[["ma60", "ma120", "hi52", "rs"]].rank(pct=True).mean(axis=1, skipna=False)
    pnl["ma60p"] = pnl.groupby("date").ma60.rank(pct=True)
    pnl["reg"] = regime().reindex(pnl.date).to_numpy()
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    vals = []
    for code, g in pnl.groupby("code"):
        f = funda.get(code, {})
        b = load_bars(LONG_HISTORY, code)
        if b is None or "eq" not in f:
            continue
        eq = _asof(f["eq"], "equity", b.index)
        pbr = b["close"] / eq.where(eq > 0)
        ni = _asof(f["ni"], "ttm", b.index) if "ni" in f else None
        per = b["close"] / ni.where(ni > 0) if ni is not None else None
        pos = b.index.searchsorted(g.date)
        for i, p in zip(g.index, pos):
            if p >= len(b):
                continue
            row = {"i": i}
            for nm, ser in (("pbr_hi", pbr), ("per_hi", per)):
                if ser is None:
                    continue
                w = ser.iloc[max(0, p - 1250):p + 1].dropna()
                if len(w) >= 250 and pd.notna(ser.iloc[p]):
                    row[nm] = float((w <= ser.iloc[p]).mean() >= 0.80)
            vals.append(row)
    pnl = pnl.join(pd.DataFrame(vals).set_index("i"))
    pnl.to_csv(results_dir() / "hold_valuation_panel.csv", index=False)
    cells = {"하락장 · 추세 강도 상위 20%": (pnl.reg == "하락장") & (pnl.groupby("date").trend.rank(pct=True) > 0.8),
             "횡보·전환 · 60일선 위치 상위 20%": (pnl.reg == "횡보·전환") & (pnl.ma60p > 0.8),
             "상승장 · 추세 강도 상위 20%": (pnl.reg == "상승장") & (pnl.groupby("date").trend.rank(pct=True) > 0.8)}
    res = {}
    for nm, m in cells.items():
        x = pnl[m & pnl.x20.notna()]
        out = {}
        for col in ("pbr_hi", "per_hi"):
            y = x[x[col].notna()]
            s = y.groupby("date").apply(lambda g: g[g[col] == 1].x20.mean() - g[g[col] == 0].x20.mean()).dropna()
            o, r = s[s.index < SPLIT], s[s.index >= SPLIT]
            oc = boot(o, rng) if len(o) >= 20 else (np.nan,) * 3
            rc = boot(r, rng) if len(r) >= 20 else (np.nan,) * 3
            h1, h2 = float(r[r.index < HALF].mean()), float(r[r.index >= HALF].mean())
            excl = lambda q: q[1] > 0 or q[2] < 0
            if np.isfinite(oc[0]) and np.isfinite(rc[0]) and abs(oc[0]) >= 0.01 and abs(rc[0]) >= 0.01 and np.sign(oc[0]) == np.sign(rc[0]) and excl(oc) and excl(rc):
                v = "검증됨"
            elif np.isfinite(rc[0]) and abs(rc[0]) >= 0.01 and excl(rc) and np.sign(h1) == np.sign(h2) == np.sign(rc[0]):
                v = "최근경향"
            else:
                v = "아님"
            out["PBR" if col == "pbr_hi" else "PER"] = {
                "밴드 상단 비율": round(float((y[col] == 1).mean()), 3), "주 수 앞/최근": [len(o), len(r)],
                "상단 − 나머지 앞 %p [CI]": [round(q * 100, 2) for q in oc], "최근 %p [CI]": [round(q * 100, 2) for q in rc],
                "반쪽 %p": [round(h1 * 100, 2), round(h2 * 100, 2)],
                "상단 / 나머지 x20 % (전체)": [round(float(y[y[col] == 1].x20.mean() * 100), 2), round(float(y[y[col] == 0].x20.mean() * 100), 2)], "판정": v}
        res[nm] = out
    (results_dir() / "hold_valuation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
