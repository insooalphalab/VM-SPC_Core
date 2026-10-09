"""9.128 조건 DOE — PBR 밴드 상단 완화 규칙의 가장 짧은 형태 — docs/검증/06_보유판단.md 9.129 사전 등록 그대로.

  python research/validate_hold_valuation_doe.py   → results/hold_valuation_doe.json  (9.80 패널)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import itertools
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
BANDS, YEARS, STRS = (0.70, 0.80, 0.90), (750, 1250), (0.90, 0.80, 0.70)
REGS = ("상승장", "횡보·전환", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl = pnl[pnl.x20.notna()]
    pnl["trend"] = pnl.groupby("date")[["ma60", "ma120", "hi52", "rs"]].rank(pct=True).mean(axis=1, skipna=False)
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
        pbr = (b["close"] / eq.where(eq > 0)).to_numpy()
        for i, p in zip(g.index, b.index.searchsorted(g.date)):
            if p >= len(b) or not np.isfinite(pbr[p]):
                continue
            row = {"i": i}
            for Y in YEARS:
                w = pbr[max(0, p - Y):p + 1]
                w = w[np.isfinite(w)]
                if len(w) >= 250:
                    row[f"pct{Y}"] = float((w <= pbr[p]).mean())
            vals.append(row)
    pnl = pnl.join(pd.DataFrame(vals).set_index("i"))
    pnl["str_trend"] = pnl.groupby("date").trend.rank(pct=True)
    pnl["str_ma60"] = pnl.groupby("date").ma60.rank(pct=True)

    def spread(x: pd.DataFrame, hi: pd.Series, col: str = "x20") -> tuple[float, float, float, float]:
        y = x.assign(hi=hi)
        s = y.groupby("date").apply(lambda g: g[g.hi].x20.mean() - g[~g.hi].x20.mean() if g.hi.any() and (~g.hi).any() else np.nan).dropna()
        s60 = y[y.x60.notna()].groupby("date").apply(lambda g: g[g.hi].x60.mean() - g[~g.hi].x60.mean() if g.hi.any() and (~g.hi).any() else np.nan).dropna()
        return (float(s[s.index < SPLIT].mean()) * 100, float(s[s.index >= SPLIT].mean()) * 100,
                float(s60[s60.index < SPLIT].mean()) * 100, float(s60[s60.index >= SPLIT].mean()) * 100)

    res = {}
    for rg in REGS:
        x = pnl[pnl.reg == rg]
        sc = "str_ma60" if rg == "횡보·전환" else "str_trend"
        cells, passed = [], 0
        for B, Y, S in itertools.product(BANDS, YEARS, STRS):
            y = x[(x[sc] > S) & x[f"pct{Y}"].notna()]
            o, r, o60, r60 = spread(y, y[f"pct{Y}"] >= B)
            ok = o > 0 and r >= 0.5
            passed += ok
            cells.append({"밴드 상위": f"{100 - B * 100:.0f}%", "기간": f"{Y // 250}년", "강도 상위": f"{100 - S * 100:.0f}%",
                          "20일 앞 / 최근 %p": [round(o, 2), round(r, 2)], "60일 앞 / 최근 %p": [round(o60, 2), round(r60, 2)], "통과": ok})
        nost, passed2 = [], 0
        for B, Y in itertools.product(BANDS, YEARS):
            y = x[x[f"pct{Y}"].notna()]
            o, r, o60, r60 = spread(y, y[f"pct{Y}"] >= B)
            ok = o > 0 and r >= 0.5
            passed2 += ok
            nost.append({"밴드 상위": f"{100 - B * 100:.0f}%", "기간": f"{Y // 250}년", "20일 앞 / 최근 %p": [round(o, 2), round(r, 2)],
                         "60일 앞 / 최근 %p": [round(o60, 2), round(r60, 2)], "통과": ok})
        eff1 = np.mean([c["20일 앞 / 최근 %p"][1] for c in cells])
        eff2 = np.mean([c["20일 앞 / 최근 %p"][1] for c in nost])
        rule1 = passed / len(cells) >= 0.8
        rule2 = passed2 / len(nost) >= 0.8 and abs(eff2 - eff1) <= 0.5
        base_ok = next(c["통과"] for c in cells if c["밴드 상위"] == "20%" and c["기간"] == "5년" and c["강도 상위"] == "20%")
        res[rg] = {"강한 종목 + PBR 상단 통과": f"{passed}/{len(cells)}", "강도 조건 없이 통과": f"{passed2}/{len(nost)}",
                   "평균 효과(최근 %p) 강도 있음 / 없음": [round(eff1, 2), round(eff2, 2)],
                   "판정": "PBR 상단 하나로 충분" if rule2 else ("강한 종목 + PBR 상단" if rule1 else "반영 안 함"),
                   "기본값(5년 · 상위 20% · 강도 20%) 통과": bool(base_ok), "칸": cells, "강도 조건 없음 칸": nost}
    (results_dir() / "hold_valuation_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for rg in REGS:
        r = res[rg]
        print(rg, r["강한 종목 + PBR 상단 통과"], r["강도 조건 없이 통과"], r["평균 효과(최근 %p) 강도 있음 / 없음"], r["판정"], r["기본값(5년 · 상위 20% · 강도 20%) 통과"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
