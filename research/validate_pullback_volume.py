"""9.232 상승 중 눌림목 거래량 급감 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_pullback_volume.py   → results/pullback_volume.json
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

from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_box import COST
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from validate_volume_climax import REGS, atr, sel
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

MAXH = 120
DRY, HEAVY = 0.6, 1.0


def trade(o, l, c, ma50, e: int, stop: float, fixed: int | None):
    """e일 시가 매수, 장중 손절 · (fixed 없으면) 50일선 아래 종가 다음날 시가 또는 MAXH일, fixed면 fixed일째 종가."""
    entry, n = o[e], len(c)
    if not stop < entry:
        return None
    end = min(e + (fixed or MAXH) - 1, n - 1)
    for k in range(e, end + 1):
        if l[k] <= stop:
            px = o[k] if (k > e and o[k] <= stop) else stop
            return px / entry - 1 - COST, 1 - stop / entry
        if fixed is None and c[k] < ma50[k] and k + 1 < n:
            return o[k + 1] / entry - 1 - COST, 1 - stop / entry
    return c[end] / entry - 1 - COST, 1 - stop / entry


def collect(reg) -> pd.DataFrame:
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        idx, n = b.index, len(c)
        cs = b["close"]
        a = atr(b).to_numpy()
        ma20, ma50, ma60 = (cs.rolling(w).mean().to_numpy() for w in (20, 50, 60))
        used = set()
        for t in range(max(int(idx.searchsorted(START)), 130), n - 25):
            if not (c[t] <= ma20[t] * 1.02 and c[t] > ma60[t] and ma20[t] > ma20[t - 10]):
                continue
            P = t - 20 + int(np.argmax(c[t - 20:t]))
            if P in used or P < 80 or c[t] / c[P] - 1 > -0.05 or c[P] / c[P - 60:P].min() - 1 < 0.20:
                continue
            if any(c[k] <= ma20[k] * 1.02 and c[k] / c[P] - 1 <= -0.05 for k in range(P + 1, t)):
                used.add(P)                                       # 이 P의 첫 눌림은 이미 지나감
                continue
            used.add(P)
            V = v[P + 1:t + 1].mean() / v[P - 19:P + 1].mean()
            stop = l[P:t + 1].min() - 0.5 * a[t]
            r1 = trade(o, l, c, ma50, t + 1, stop, None)
            r2 = trade(o, l, c, ma50, t + 1, stop, 20)
            if r1 is None or r2 is None:
                continue
            rows.append({"code": code, "entry_date": idx[t + 1], "reg": reg.get(idx[t]), "V": V,
                         "grp": "말라붙음" if V <= DRY else "늘어남" if V >= HEAVY else "보통", "sp": r1[1],
                         "net": r1[0], "R": r1[0] / r1[1], "R20": r2[0] / r2[1], "net20": r2[0]})
    return pd.DataFrame(rows)


def fr(x: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": x.sp, "R": x[col]})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    print("눌림", len(ev), ev.grp.value_counts().to_dict(), flush=True)
    res = {"사건": int(len(ev)), "칸": {}}
    for rg in REGS:
        x = sel(ev, rg)
        cell = {}
        for col, nm in (("R", "50일선 청산"), ("R20", "20일 고정")):
            cell[nm] = {g: judge(fr(x[x.grp == g], col), rng) for g in ("말라붙음", "보통", "늘어남")}
            cell[nm]["말라붙음 − 나머지"] = judge_diff(fr(x[x.grp == "말라붙음"], col), fr(x[x.grp != "말라붙음"], col), rng)
            cell[nm]["말라붙음 − 늘어남"] = judge_diff(fr(x[x.grp == "말라붙음"], col), fr(x[x.grp == "늘어남"], col), rng)
            cell[nm]["V 사분위 R 최근"] = {str(k): round(float(g[col].mean()), 3) for k, g in
                                       x[x.entry_date >= pd.Timestamp("2021-06-01")].groupby(pd.qcut(x.V, 4, duplicates="drop"))} if len(x) > 40 else None
        res["칸"][rg] = cell
        for nm in ("50일선 청산", "20일 고정"):
            print(rg, nm, {g: (cell[nm][g].get("n 앞/최근"), cell[nm][g].get("R 앞"), cell[nm][g].get("R 최근"), cell[nm][g].get("승률(R>0)"),
                               cell[nm][g].get("수익 배수"), cell[nm][g].get("판정")) for g in ("말라붙음", "보통", "늘어남")},
                  "| 말라−나머지", cell[nm]["말라붙음 − 나머지"]["앞"], cell[nm]["말라붙음 − 나머지"]["최근"], cell[nm]["말라붙음 − 나머지"]["판정"], flush=True)
    (results_dir() / "pullback_volume.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
