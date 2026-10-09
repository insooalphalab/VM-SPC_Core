"""돌파 보유 상한 60 · 120 · 180 · 250 · 500거래일 비교 — docs/검증/04_돌파.md 9.133 사전 등록 그대로.

  python research/validate_breakout_cap.py   → results/breakout_cap.json  (먼저 validate_sideways_breakout.py)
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

from build_winrate_table import pf
from reclassify_recent import level_ci
from validate_breakout_exits import simulate
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
CAPS = (60, 120, 180, 250, 500)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6)).reset_index(drop=True)
    rows = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(50).mean().to_numpy()
        for x in g.entry_date:
            e = int(b.index.searchsorted(x))
            t = e - 1
            stop = c[t] - atr[t]
            if e >= len(c) or not o[e] > stop:
                continue
            sp = max(1 - stop / o[e], 0.01)
            row = {"code": code, "entry_date": x}
            for cap in CAPS:
                ret, hold = simulate(o, h, l, c, ma, atr, e, stop, (50, None, False, None, False, cap))
                row[f"R{cap}"], row[f"H{cap}"] = (ret - COST) / sp, hold
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "breakout_cap_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    cut = d.R120.quantile(0.99)
    base_rpm = d.R120.sum() / (d.H120.sum() / 21)
    res = {"사건": len(d)}
    for cap in CAPS:
        R, H = d[f"R{cap}"], d[f"H{cap}"]
        pair = d.assign(R=R - d.R120)
        oc = level_ci(per(pair, OLD, SPLIT), rng)
        rc = level_ci(per(pair, SPLIT, END), rng)
        h1, h2 = float(per(pair, SPLIT, HALF).R.mean()), float(per(pair, HALF, END).R.mean())
        t_ = pair[d.R120 <= cut]
        tr = [float(per(t_, OLD, SPLIT).R.mean()), float(per(t_, SPLIT, END).R.mean())]
        rpm = R.sum() / (H.sum() / 21)
        excl = lambda q: q[1] > 0 or q[2] < 0
        if cap == 120:
            v = "현행"
        elif oc[0] >= 0.10 and rc[0] >= 0.10 and excl(oc) and excl(rc) and min(tr) > 0:
            v = "상한 변경"
        else:
            v = "현행 유지"
        res[f"상한 {cap}일"] = {
            "R 앞 / 최근": [round(float(per(d, OLD, SPLIT)[f'R{cap}'].mean()), 3), round(float(per(d, SPLIT, END)[f'R{cap}'].mean()), 3)],
            "현행 대비 앞 [CI]": [round(q, 3) for q in oc], "최근 [CI]": [round(q, 3) for q in rc], "반쪽": [round(h1, 3), round(h2, 3)],
            "상위 1% 뺀 차이 앞 / 최근": [round(q, 3) for q in tr], "승률": round(float((R > 0).mean()), 3), "수익 배수": pf(R),
            "평균 보유일": round(float(H.mean()), 1), "상한에 닿은 비율": round(float((H >= cap).mean()), 4),
            "보유 한 달당 R": round(float(rpm), 3), "한 달당 R 현행 대비": f"{rpm / base_rpm - 1:+.0%}", "판정": v}
    (results_dir() / "breakout_cap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
