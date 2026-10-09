"""9.175 평시 횡보장 후보 3종 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_calm_sideways.py   → results/calm_sideways.json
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
from box_rules import BOX
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_break_buy import sim
from validate_compression_regime import regime
from validate_rs_accel import rs_panel

HOLDS = (20, 40)
START = pd.Timestamp("2016-01-01")
MASS = 88
PICK = 10


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    RS = rs_panel()
    bars, brk = {}, {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        c = b["close"]
        L = b["low"].rolling(BOX).min().shift(1)
        brk[code] = ((c < L) & (c.shift(1) >= L.shift(1)))
        bars[code] = {"pos": {d: i for i, d in enumerate(b.index)}, "idx": list(b.index), "o": b["open"].to_numpy(float),
                      "h": b["high"].to_numpy(float), "l": b["low"].to_numpy(float), "c": c.to_numpy(float),
                      "l20": b["low"].rolling(20).min().to_numpy(float)}
    codes = [c for c in RS.columns if c in bars]
    C = pd.DataFrame({c: pd.Series(bars[c]["c"], index=bars[c]["idx"]) for c in codes}).sort_index()
    nbrk = pd.DataFrame(brk).sum(axis=1).reindex(C.index).fillna(0)
    alarm = (nbrk >= MASS).astype(int).rolling(6, min_periods=1).max() > 0
    ret = C.pct_change(fill_method=None)
    vol60 = ret.rolling(60, min_periods=40).std()
    hi252 = C.rolling(252, min_periods=200).max()
    r5 = C / C.shift(5) - 1
    rsr = RS.reindex(C.index)
    reg = regime()
    dates = [d for d in C.index[::2] if d >= START and reg.get(d) == "횡보·전환" and not alarm[d]]

    def trade(code, t):
        bb = bars[code]
        i = bb["pos"].get(t)
        if i is None or i + 1 + max(HOLDS) >= len(bb["c"]) or not np.isfinite(bb["l20"][i]):
            return None
        return {f"R{H}": sim(bb["o"], bb["h"], bb["l"], bb["c"], i, bb["l20"][i], H) for H in HOLDS} | {"entry_date": bb["idx"][i + 1]}

    rows = []
    def add(kind, picks, t):
        for c in picks:
            r = trade(c, t)
            if r:
                rows.append({"kind": kind, "code": c, "date": t, **r})

    for t in dates:
        v = vol60.loc[t].dropna()
        v = v[[c for c in v.index if c in bars]]
        rs = rsr.loc[t]
        if len(v) < 100:
            continue
        a = list(v.index[v <= v.quantile(0.10)])
        ratio = (C.loc[t] / hi252.loc[t]).dropna()
        bset = list(ratio.index[(ratio >= 0.95) & (ratio < 1.0)])
        rs70 = [c for c in rs.dropna().index if rs[c] >= 70 and c in bars]
        cset = [c for c in rs70 if r5.loc[t, c] <= -0.05]
        allc = list(v.index)
        for kind, pool in (("A", a), ("B", bset), ("C", cset), ("ⓐ", allc), ("ⓑ", rs70)):
            if len(pool) >= PICK:
                add(kind, rng.choice(pool, PICK, replace=False), t)
    d = pd.DataFrame(rows)
    res = {"날 수": len(dates), "건수": d.groupby("kind").size().to_dict()}
    for cand, ctrls in (("A", ("ⓐ",)), ("B", ("ⓐ",)), ("C", ("ⓑ", "ⓐ"))):
        out = {}
        for H in HOLDS:
            col = f"R{H}"
            pk = lambda k: d[d.kind == k].assign(R=d[col]).dropna(subset=["R"])[["code", "entry_date", "R"]]
            a = pk(cand)
            if len(a) < 30:
                out[f"{H}"] = {"판정": "표본 부족", "n": len(a)}
                continue
            j = judge(a, rng)
            for k in ctrls:
                c = pk(k)
                j[f"대조{k} R(앞/최근/n)"] = [round(float(c[c.entry_date < m.SPLIT].R.mean()), 2), round(float(c[c.entry_date >= m.SPLIT].R.mean()), 2), len(c)]
                j[f"{cand} − {k}"] = judge_diff(a, c, rng)
            out[f"{H}"] = j
        res[cand] = out
    (results_dir() / "calm_sideways.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(res["날 수"], res["건수"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
