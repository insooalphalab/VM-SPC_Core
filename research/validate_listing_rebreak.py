"""신규 상장주 상장일 종가 첫 재돌파 — 최근 상장일수록 강한가 — docs/검증/04_돌파.md 9.113 사전 등록 그대로.

  python research/validate_listing_rebreak.py   → results/listing_rebreak.json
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

import validate_rebreakout as vr
from build_winrate_table import pf
from reclassify_recent import level_ci
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
LIST_FROM, RECENT_LIST, WAIT = pd.Timestamp("2016-02-01"), pd.Timestamp("2023-07-01"), 20


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    idx = load_bars(LONG_HISTORY, "069500")
    rows, n_ipo = [], 0
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 60 or b.index[0] < LIST_FROM:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        n_ipo += 1
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, p0 = len(c), c[0]
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(50, min_periods=20).mean().to_numpy()
        io = idx["open"].reindex(b.index).to_numpy(float)
        ic = idx["close"].reindex(b.index).to_numpy(float)
        t = next((k for k in range(WAIT, n - 2) if c[k - 1] <= p0 < c[k]), None)
        if t is None or np.isnan(atr[t]) or np.isnan(ma[t]):
            continue
        e, stop = t + 1, c[t] - atr[t]
        if not o[e] > stop:
            continue
        ret, _ = simulate(o, h, l, c, ma, atr, e, stop, EXITS["E2 50일선"])
        row = {"code": code, "listed": b.index[0], "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan),
               "depth": 1 - l[:t].min() / p0, "R": (ret - COST) / max(1 - stop / o[e], 0.01), "days_to": t}
        for k in (20, 60):
            j = e + k - 1
            row[f"x{k}"] = ((c[j] / o[e] - 1) - (ic[j] / io[e] - 1)) * 100 if j < n and np.isfinite(ic[j]) else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "listing_rebreak_events.csv", index=False)
    d["recent"] = d.listed >= RECENT_LIST

    def desc(x: pd.DataFrame) -> dict:
        ci = level_ci(x, rng) if len(x) >= 10 else (np.nan,) * 3
        return {"건수": len(x), "R [CI]": [round(q, 2) for q in ci], "승률": round(float((x.R > 0).mean()), 3) if len(x) else None,
                "수익 배수": pf(x.R) if len(x) else None, "20 · 60일 지수 대비 %": [round(float(x.x20.mean()), 1), round(float(x.x60.mean()), 1)],
                "재돌파까지 거래일(중앙)": float(x.days_to.median()) if len(x) else None}

    a, o_ = d[d.recent], d[~d.recent]
    res = {"신규 상장 종목": n_ipo, "재돌파 사건": len(d), "최근 상장(2023-07–)": desc(a), "이전 상장(2016-02–2023-06)": desc(o_)}
    diff = vr.diff_ci(a, o_, rng) if len(a) >= 10 and len(o_) >= 10 else (np.nan,) * 3
    res["최근 − 이전 R [CI]"] = [round(q, 2) for q in diff]
    ra = res["최근 상장(2023-07–)"]["R [CI]"]
    if len(a) < 30:
        res["판정"] = "표본 부족(방향만: " + ("최근이 더 강함" if diff[0] > 0 else "최근이 더 약함") + ")"
    else:
        res["판정"] = "가설 지지(잠정)" if ra[0] >= 0.20 and ra[1] > 0 and diff[0] >= 0.20 else "아님"
    d["dbin"] = pd.cut(d.depth, [-1, 0.10, 0.20, 9], labels=["<10%", "10–20%", "20%↑"])
    res["깊이별(서술)"] = {str(k): {"최근": desc(g[g.recent]), "이전": desc(g[~g.recent])} for k, g in d.groupby("dbin")}
    res["장세별(서술)"] = {rg: {"최근": desc(g[g.recent]), "이전": desc(g[~g.recent])} for rg, g in d.groupby("reg")}
    (results_dir() / "listing_rebreak.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
