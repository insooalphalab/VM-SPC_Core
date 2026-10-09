"""9.180 횡보·전환 R ≥ 1.5 탐색 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_sideways_15.py   → results/sideways_15.json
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
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_break_buy import MASS, sim
from validate_compression_regime import regime
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

STOPS = ("저가", "저가×0.98", "저가−ATR")
HOLDS = (10, 20, 40)
FILTS = (("전체", 9.0), ("≤6%", 0.06), ("≤4%", 0.04))
START = pd.Timestamp("2016-01-01")


def collect_x():
    rows = []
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
            if idx[t] < START or not np.isfinite(atr[t]) or not np.isfinite(L[t]):
                continue
            if c[t] < L[t] and c[t - 1] >= L[t - 1]:
                row = {"code": code, "date": idx[t], "entry_date": idx[t + 1]}
                for sn, s in zip(STOPS, (lo[t], lo[t] * 0.98, lo[t] - atr[t])):
                    e = o[t + 1]
                    row[f"{sn}|sp"] = max(1 - s / e, 0.01) if e > 0 and s > 0 else np.nan
                    for H in HOLDS:
                        row[f"{sn}|{H}"] = sim(o, h, lo, c, t, s, H)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime().shift(1)
    x = collect_x()
    nb = x.groupby("date").size()
    x = x[x.date.map(nb) >= MASS].copy()
    x["reg"] = reg.reindex(pd.DatetimeIndex(x.entry_date), method="pad").to_numpy()
    x = x[x.reg == "횡보·전환"]
    ev = load_events()
    mm = ev[(ev.ns >= 20) & (ev.reg == "횡보·전환")][["code", "entry_date", "R", "sp", "net"]]
    res, cells = {"X 사건(횡보·전환 대량 이탈일)": len(x), "M 사건(횡보·전환 대량 복귀일)": len(mm)}, {}
    for fn, lim in FILTS:
        d = mm[mm.sp <= lim]
        cells[f"M|{fn}"] = judge(d[["code", "entry_date", "R", "sp"]], rng) | {"순수익 평균% 최근": round(float(d[d.entry_date >= m.SPLIT].net.mean() * 100), 2) if len(d) else None}
        for sn in STOPS:
            for H in HOLDS:
                d = x[x[f"{sn}|sp"] <= lim].assign(R=x[f"{sn}|{H}"], sp=x[f"{sn}|sp"]).dropna(subset=["R"])
                j = judge(d[["code", "entry_date", "R", "sp"]], rng)
                r = d[d.entry_date >= m.SPLIT]
                j["순수익 평균% 최근"] = round(float((r.R * r.sp).mean() * 100), 2) if len(r) else None
                cells[f"X|{sn}|{H}일|{fn}"] = j
    res["칸"] = cells
    (results_dir() / "sideways_15.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
