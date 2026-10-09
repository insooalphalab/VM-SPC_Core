"""9.217 응축 첫 위쪽 탈출 × 거래량(응축 평균 대비) · 저평가 — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_escape_volume.py   → results/escape_volume.json  (먼저 validate_squeeze_escape.py)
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

from client import dart_dir
from rejudge_top_rules import judge
from validate_fail_doe_market import SPLIT, clean
from validate_squeeze_t2_pbr import compare, stat
from validate_target_gap import spearman_ci
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

KEYS = ["code", "entry_date", "sp", "R"]
V_CUT = 2.12
V_BINS = ["<1", "1–1.5", "1.5–2", "2–3", "≥3"]


def features(ev: pd.DataFrame) -> pd.DataFrame:
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    out = {}
    for code, g in ev.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        v = b["volume"].to_numpy(float)
        f = funda.get(code, {})
        pbr = None
        if "eq" in f:
            eq = _asof(f["eq"], "equity", b.index)
            pbr = b["close"] / eq.where(eq > 0)
        for i, x in g.iterrows():
            t = int(b.index.searchsorted(x.date))
            if t < 120 or b.index[t] != x.date:
                continue
            avg = v[t - 20:t].mean()
            if not avg > 0:
                continue
            row = {"V": v[t] / avg, "X": float(v[t] > v[t - 120:t].max()), "pbr_pct": np.nan}
            if pbr is not None and pd.notna(pbr.iloc[t]):
                w = pbr.iloc[max(0, t - 1250):t + 1].dropna()
                if len(w) >= 250:
                    row["pbr_pct"] = float((w <= pbr.iloc[t]).mean())
            out[i] = row
    return ev.join(pd.DataFrame.from_dict(out, orient="index"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "squeeze_escape_events.csv", dtype={"code": str}, parse_dates=["date", "entry_date"])
    d = features(d).dropna(subset=["V"]).reset_index(drop=True)
    d["vb"] = np.searchsorted([1, 1.5, 2, 3], d.V, side="right")
    s, ns = d[d.kind == "응축"].reset_index(drop=True), d[d.kind == "비응축"].reset_index(drop=True)
    flag = lambda z: (z.V >= V_CUT).astype(float)
    res = {"응축 위쪽 탈출": int(len(s)), "V ≥ 2.12 비율": round(float((s.V >= V_CUT).mean()), 3), "V 중앙값": round(float(s.V.median()), 2)}
    res["① V ≥ 2.12: 응축 위쪽 탈출"] = compare(s, flag(s), rng)
    res["② V 구간"] = {nm: {"통계": stat(s[s.vb == i]), "판정": judge(s[s.vb == i][KEYS], rng)} for i, nm in enumerate(V_BINS)}
    res["② 순위 상관(V 연속값)"] = {pn: spearman_ci(z, "V", "R", rng) for pn, z in (("앞", s[s.entry_date < SPLIT]), ("최근", s[s.entry_date >= SPLIT]))}
    sp_ = s[s.pbr_pct <= 0.10]
    res["③ 재현 칸: 응축 ∧ 저평가 — V ≥ 2.12 vs V < 2.12"] = compare(sp_, flag(sp_), rng)
    sv = s[s.pbr_pct.notna()]
    res["④ 저평가 단독(응축 위쪽 탈출 안)"] = compare(sv, (sv.pbr_pct <= 0.10).astype(float), rng)
    res["⑤ X 직전 120일 최대 초과"] = compare(s, s.X, rng)
    for rg in ("상승장", "횡보·전환", "하락장"):
        z = s[s.reg == rg]
        res[f"⑥ 장세별 ①: {rg}"] = compare(z, flag(z), rng)
    res["참고: 비응축 첫 돌파 V ≥ 2.12"] = compare(ns, flag(ns), rng)
    res["참고: 비응축 순위 상관"] = {pn: spearman_ci(z, "V", "R", rng) for pn, z in (("앞", ns[ns.entry_date < SPLIT]), ("최근", ns[ns.entry_date >= SPLIT]))}
    for k, v in res.items():
        if isinstance(v, dict) and "해당" in v:
            print(k, v["해당"]["통계"]["앞"].get("n"), v["해당"]["통계"]["최근"].get("n"), v["해당"]["판정"].get("판정"), v["해당 − 나머지 R"].get("판정"), flush=True)
    (results_dir() / "escape_volume.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
