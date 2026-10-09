"""9.174 강한 섹터 선택 + 섹터 안 RS 상위 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_sector_rs.py   → results/sector_rs.json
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

import sector_map
import validate_fail_doe_market as m
from rejudge_top_rules import judge, judge_diff, read
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_break_buy import sim
from validate_compression_regime import regime
from validate_rs_accel import rs_panel

HOLDS = (20, 40)
LS = (20, 60, 120)
STEP = 5
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
NSEC, NPER, RS_CUT = 3, 3, 70


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    smap = sector_map.load()
    RS = rs_panel()
    bars = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400 or code not in smap:
            continue
        b = m.clean(b)
        bars[code] = {"pos": {d: i for i, d in enumerate(b.index)}, "o": b["open"].to_numpy(float), "h": b["high"].to_numpy(float),
                      "l": b["low"].to_numpy(float), "c": b["close"].to_numpy(float),
                      "l20": b["low"].rolling(20).min().to_numpy(float)}
    codes = [c for c in RS.columns if c in bars]
    C = pd.DataFrame({c: pd.Series(bars[c]["c"], index=list(bars[c]["pos"])) for c in codes}).sort_index()
    groups = {}
    for c in codes:
        groups.setdefault(smap[c]["key"], []).append(c)
    groups = {k: v for k, v in groups.items() if len(v) >= 5}
    secret = {L: pd.DataFrame({k: (C[v] / C[v].shift(L) - 1).mean(axis=1).where((C[v] / C[v].shift(L) - 1).notna().sum(axis=1) >= 5) for k, v in groups.items()}) for L in LS}
    dates = [d for d in C.index[::STEP] if d >= START]
    rsr = RS.reindex(C.index)

    def trade(code, t):
        bb = bars[code]
        i = bb["pos"].get(t)
        if i is None or i + 1 + max(HOLDS) >= len(bb["c"]) or not np.isfinite(bb["l20"][i]):
            return None
        return {f"R{H}": sim(bb["o"], bb["h"], bb["l"], bb["c"], i, bb["l20"][i], H) for H in HOLDS} | {"entry_date": list(bb["pos"])[i + 1]}

    rows = []
    def add(kind, L, code, t):
        r = trade(code, t)
        if r:
            rows.append({"kind": kind, "L": L, "code": code, "date": t, **r})

    for t in dates:
        rs = rsr.loc[t].dropna()
        pool = [c for c in rs.index if rs[c] >= RS_CUT and c in bars]
        if len(pool) < 9:
            continue
        for c in rng.choice(pool, 9, replace=False):
            add("①a", 0, c, t)
        for c in rs.sort_values(ascending=False).index[:9]:
            if c in bars:
                add("①b", 0, c, t)
        for L in LS:
            s = secret[L].loc[t].dropna()
            for k in s.sort_values(ascending=False).index[:NSEC]:
                cand = [c for c in groups[k] if c in rs.index and rs[c] >= RS_CUT]
                if not cand:
                    continue
                for c in sorted(cand, key=lambda x: -rs[x])[:NPER]:
                    add("선택", L, c, t)
                for c in rng.permutation(cand)[:NPER]:
                    add("②", L, c, t)
    d = pd.DataFrame(rows)
    reg = regime().shift(1)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    ex = read("breakout_exits_events").merge(read("spring_breakout_events")[["code", "entry_date"]], on=["code", "entry_date"])
    rs70 = set(zip(ex.code, ex.entry_date))
    sel = d[(d.kind == "선택") & (d.L == 60)]
    res = {"선택 건수(L=60)": int(len(sel)), "RS70 돌파와 겹침(L=60)": round(float(np.mean([(a, b) in rs70 for a, b in zip(sel.code, sel.entry_date)])), 3),
           "날 수": len(dates)}
    for rg in REGS:
        g = d[d.reg == rg]
        out = {}
        for L in LS:
            for H in HOLDS:
                col = f"R{H}"
                pick = lambda k, ll=L: g[(g.kind == k) & (g.L == ll)].assign(R=g[col]).dropna(subset=["R"])[["code", "entry_date", "R"]]
                pk = lambda k: g[g.kind == k].assign(R=g[col]).dropna(subset=["R"])[["code", "entry_date", "R"]]
                a, c2 = pick("선택"), pick("②")
                c1a, c1b = pk("①a"), pk("①b")
                if len(a) < 30:
                    out[f"L{L}|{H}"] = {"판정": "표본 부족", "n": len(a)}
                    continue
                j = judge(a, rng)
                for nm, c in (("①a", c1a), ("①b", c1b), ("②", c2)):
                    j[f"대조{nm} R(앞/최근)"] = [round(float(c[c.entry_date < m.SPLIT].R.mean()), 2), round(float(c[c.entry_date >= m.SPLIT].R.mean()), 2), len(c)]
                    j[f"선택 − {nm}"] = judge_diff(a, c, rng)
                out[f"L{L}|{H}"] = j
        res[rg] = out
    (results_dir() / "sector_rs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print({k: v for k, v in res.items() if k not in REGS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
