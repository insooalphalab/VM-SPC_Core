"""9.179 대량 복귀일 칸 배율 f — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_combined_sizing.py   → results/combined_sizing.json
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

import validate_position_sizing as vps
from rejudge_top_rules import read
from validate_combined_account import PERIODS, cut
from validate_fail_doe_market import K
from validate_net_account import breakout_stops
from validate_recover_sector import load_events
from v2_config import results_dir

FS = (1, 2, 3, 4)
KEYS = ("총수익", "연수익", "낙폭", "연수익÷낙폭", "평균 노출", "한 종목 최대 손실")


def events():
    ev = load_events()
    B = ev[ev.ns >= 20][["code", "entry_date", "R", "sp", "net", "hold"]].copy()
    B["isB"] = True
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    sp = read("spring_breakout_events")
    ex = ex.merge(sp[["code", "entry_date", "depth"]], on=["code", "entry_date"])
    A = breakout_stops(ex.dropna(subset=["R"]))[["code", "entry_date", "R", "sp", "net", "hold"]].copy()
    A["isB"] = False
    return pd.concat([A, B], ignore_index=True).sort_values("entry_date").reset_index(drop=True)


def run(x, f, cap=3):
    cal, pth = vps.paths(x)
    d = x.entry_date.to_numpy().astype("int64")
    order = np.lexsort((x.sp.to_numpy(), d))
    base = K / x.sp.to_numpy()
    mult = np.where(x.isB.to_numpy(), np.minimum(cap, f * base), np.minimum(1, base))
    a = vps.account(cal, pth, mult, order, detail=True)
    return {k: round(float(a[k]), 4) for k in KEYS}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    both = events()
    res = {}
    for per, (lo, hi) in PERIODS.items():
        x = cut(both, lo, hi)
        res[per] = {"9.178 C(B 상한 1)": run(x, 1, 1), **{f"f={f}": run(x, f) for f in FS}}
        print(per, {k: (v["총수익"], v["낙폭"], v["연수익÷낙폭"]) for k, v in res[per].items()}, flush=True)
    x = cut(both, *PERIODS["최근"])
    wk = x[x.isB].assign(w=lambda d: d.entry_date.dt.to_period("W")).groupby("w").net.sum()
    top = wk.idxmax()
    x2 = x[~(x.isB & (x.entry_date.dt.to_period("W") == top))].reset_index(drop=True)
    res["최근 · B 상위 1주 뺀"] = {"뺀 주": str(top), "뺀 B 건수": int(len(x) - len(x2)), **{f"f={f}": run(x2, f) for f in FS}}
    print(res["최근 · B 상위 1주 뺀"], flush=True)
    (results_dir() / "combined_sizing.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
