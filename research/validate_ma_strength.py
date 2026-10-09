"""9.173 정배열 첫 성립의 세기 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_ma_strength.py   → results/ma_strength.json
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

import validate_fail_doe_market as m
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_break_buy import sim
from validate_compression_regime import regime

HOLDS = (20, 40)
START = pd.Timestamp("2016-01-01")
MEAS = {"M1 직전 이평 간격": "m1", "M2 역배열 깊이": "m2", "M3 발산 속도": "m3", "M4 돌파 폭": "m4"}
REGS = ("상승장", "횡보·전환", "하락장")


def collect():
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        cs = b["close"]
        c, o, h, lo = (b[k].to_numpy(float) for k in ("close", "open", "high", "low"))
        ma = np.column_stack([cs.rolling(w).mean().to_numpy() for w in (5, 20, 60, 120)])
        mx, lo4 = ma.max(1), ma.min(1)
        spread = (mx - lo4) / c
        align = (ma[:, 0] > ma[:, 1]) & (ma[:, 1] > ma[:, 2])
        inv = (ma[:, 2] - ma[:, 0]) / c
        idx, n = b.index, len(c)
        for t in range(130, n - max(HOLDS) - 1):
            if idx[t] < START or not np.isfinite(lo4[t]):
                continue
            if not (c[t] > mx[t] and align[t] and not align[t - 1]):
                continue
            row = {"code": code, "date": idx[t], "entry_date": idx[t + 1],
                   "m1": spread[t - 5], "m2": np.nanmax(inv[t - 20:t]), "m3": spread[t] - spread[t - 5], "m4": (c[t] - mx[t]) / c[t]}
            for H in HOLDS:
                row[f"R{H}"] = sim(o, h, lo, c, t, lo4[t], H)
            rows.append(row)
    return pd.DataFrame(rows)


def stats(x):
    r = x.R
    loss = -r[r < 0].sum()
    return {"n": len(r), "R": round(float(r.mean()), 2) if len(r) else None,
            "승률": round(float((r > 0).mean()), 2) if len(r) else None,
            "PF": round(float(r[r > 0].sum() / loss), 2) if loss > 0 else None}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = collect()
    reg = regime().shift(1)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    res = {"사건": len(d)}
    for rg in REGS:
        g = d[d.reg == rg]
        early = g[g.entry_date < m.SPLIT]
        for mn, col in MEAS.items():
            q1, q2 = early[col].quantile([1 / 3, 2 / 3])
            bins = pd.Series(np.where(g[col] <= q1, "하", np.where(g[col] <= q2, "중", "상")), index=g.index)
            out = {"경계(33/67)": [round(float(q1), 4), round(float(q2), 4)]}
            for H in HOLDS:
                x = g.assign(R=g[f"R{H}"], bin=bins).dropna(subset=["R"])
                cell = {}
                for bn in ("하", "중", "상"):
                    s = x[x.bin == bn]
                    cell[bn] = {"앞": stats(s[s.entry_date < m.SPLIT]), "최근": stats(s[s.entry_date >= m.SPLIT])}
                cell["단조"] = all(cell["하"][p]["R"] is not None and cell["하"][p]["R"] < cell["중"][p]["R"] < cell["상"][p]["R"] for p in ("앞", "최근"))
                top = x[x.bin == "상"][["code", "entry_date", "R"]]
                rest = x[x.bin != "상"][["code", "entry_date", "R"]]
                if len(top[top.entry_date >= m.SPLIT]) >= 30:
                    cell["상 판정"] = judge(top, rng)
                    cell["상 − 나머지"] = judge_diff(top, rest, rng)
                out[f"{H}일"] = cell
            res.setdefault(rg, {})[mn] = out
    (results_dir() / "ma_strength.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(res["사건"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
