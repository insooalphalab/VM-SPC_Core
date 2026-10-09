"""9.172 이동평균선 수렴 뒤 위쪽 발산 매수 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_ma_squeeze.py   → results/ma_squeeze.json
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
from rejudge_top_rules import judge, judge_diff, read
from universe_all import validation_codes
from v2_compression import _trailing_pct
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_break_buy import sim
from validate_compression_regime import regime

HOLDS = (20, 40)
CTRL_FRAC = 0.03
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")


def collect(rng):
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        cs = b["close"]
        c, o, h, lo = (b[k].to_numpy(float) for k in ("close", "open", "high", "low"))
        ma = np.column_stack([cs.rolling(w).mean().to_numpy() for w in (5, 20, 60, 120)])
        lo4 = ma.min(1)
        spread = (ma.max(1) - lo4) / c
        sq = _trailing_pct(pd.Series(spread, index=b.index)).to_numpy() <= 0.20
        sq = np.nan_to_num(sq.astype(float)).astype(bool) & np.isfinite(spread)
        align = (ma[:, 0] > ma[:, 1]) & (ma[:, 1] > ma[:, 2])
        above = c > ma.max(1)
        idx, n = b.index, len(c)
        for t in range(130, n - max(HOLDS) - 1):
            if idx[t] < START or not np.isfinite(lo4[t]):
                continue
            rec5 = sq[t - 5:t].any()
            base = above[t] and align[t] and not align[t - 1] and spread[t] > spread[t - 1]
            if base:
                kind = "sq" if rec5 else "c1"
            elif rng.random() < CTRL_FRAC:
                kind = "c2"
            else:
                continue
            row = {"code": code, "date": idx[t], "entry_date": idx[t + 1], "kind": kind}
            for H in HOLDS:
                row[f"R{H}"] = sim(o, h, lo, c, t, lo4[t], H)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = collect(rng)
    reg = regime().shift(1)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    ex = read("breakout_exits_events").merge(read("spring_breakout_events")[["code", "entry_date"]], on=["code", "entry_date"])
    rs70 = set(zip(ex.code, ex.entry_date))
    d["rs70"] = [(a, b) in rs70 for a, b in zip(d.code, d.entry_date)]
    res = {"전체 건수": {k: int((d.kind == k).sum()) for k in ("sq", "c1", "c2")}}
    for rg in REGS:
        out = {}
        g = d[d.reg == rg]
        for H in HOLDS:
            col = f"R{H}"
            pick = lambda k, x=g: x[x.kind == k].assign(R=x[col]).dropna(subset=["R"])[["code", "entry_date", "R"]]
            a, c1, c2 = pick("sq"), pick("c1"), pick("c2")
            if len(a) < 30:
                out[f"{H}일"] = {"판정": "표본 부족", "n": len(a)}
                continue
            j = judge(a, rng)
            j["대조① R(앞/최근)"] = [round(float(c1[c1.entry_date < m.SPLIT].R.mean()), 2), round(float(c1[c1.entry_date >= m.SPLIT].R.mean()), 2), len(c1)]
            j["대조② R(앞/최근)"] = [round(float(c2[c2.entry_date < m.SPLIT].R.mean()), 2), round(float(c2[c2.entry_date >= m.SPLIT].R.mean()), 2), len(c2)]
            j["수렴 − 대조①"] = judge_diff(a, c1, rng)
            j["수렴 − 대조②"] = judge_diff(a, c2, rng)
            s = g[g.kind == "sq"].assign(R=g[col]).dropna(subset=["R"])
            j["RS70 겹침"] = judge(s[s.rs70][["code", "entry_date", "R"]], rng) if s.rs70.sum() >= 30 else {"n": int(s.rs70.sum())}
            j["RS70 비겹침"] = judge(s[~s.rs70][["code", "entry_date", "R"]], rng)
            out[f"{H}일"] = j
        res[rg] = out
    (results_dir() / "ma_squeeze.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(res["전체 건수"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
