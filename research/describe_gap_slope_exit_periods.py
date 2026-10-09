"""9.187 보충 — 청산 효과(X1–X3 − X0)의 최근1 · 최근2 부호, 보유일당 bp, 같은 청산 대조 대비. 사건은 validate_gap_slope_exit와 같은 시드.

  python research/describe_gap_slope_exit_periods.py   → results/gap_slope_exit_periods.json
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

from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_fail_doe_market import clean
from validate_gap_slope_exit import EXITS, events_for
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        events_for(code, clean(b), rng, rows)
    ev = pd.DataFrame(rows, columns=["strat", "exit", "code", "entry_date", "hold", "net", "sp"])
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    res = {}
    for (nm, ex), x in ev.groupby(["strat", "exit"], sort=False):
        d = {}
        for per, (lo, hi) in PERIODS.items():
            if per == "전체":
                continue
            m = pd.Series(True, index=x.index)
            if lo is not None:
                m &= x.entry_date >= lo
            if hi is not None:
                m &= x.entry_date < hi
            s = x[m]
            d[per] = {"n": int(len(s)), "평균%": round(float(s.net.mean() * 100), 2), "bp": round(float(s.net.sum() / s.hold.sum() * 1e4), 1)}
        res[f"{nm} | {ex}"] = d
    out = {"전략": res, "비교": {}}
    names = sorted({k.split(" | ")[0] for k in res} - {"대조"})
    for nm in names:
        for ex in EXITS[1:]:
            a, bb = res[f"{nm} | {ex}"], res[f"{nm} | {EXITS[0]}"]
            out["비교"][f"{nm} | {ex}"] = {p: {"평균 차이%p": round(a[p]["평균%"] - bb[p]["평균%"], 2), "bp 차이": round(a[p]["bp"] - bb[p]["bp"], 1),
                                            "대조 대비%p": round(a[p]["평균%"] - res[f"대조 | {ex}"][p]["평균%"], 2)} for p in ("앞", "최근", "최근1", "최근2")}
    (results_dir() / "gap_slope_exit_periods.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
