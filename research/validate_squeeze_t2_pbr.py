"""9.207 평소 응축 + T² · 9.208 평소 응축 + PBR 밴드 하단(장세 통합) — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_squeeze_t2_pbr.py   → results/squeeze_t2_pbr.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from box_rules import t2_flags
from build_winrate_table import pf
from client import dart_dir
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, clean
from validate_fail_squeeze import collect
from validate_recover_sector import load_events
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def attach(ev: pd.DataFrame) -> pd.DataFrame:
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    out = []
    for code, g in ev.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        t2 = t2_flags(b)
        f = funda.get(code, {})
        pbr = None
        if "eq" in f:
            eq = _asof(f["eq"], "equity", b.index)
            pbr = b["close"] / eq.where(eq > 0)
        for i, x in g.iterrows():
            bb = int(b.index.searchsorted(x.bb_date))
            row = {"i": i, "t2": float(bool(t2[bb])), "pbr_pct": np.nan}
            if pbr is not None and pd.notna(pbr.iloc[bb]):
                w = pbr.iloc[max(0, bb - 1250):bb + 1].dropna()
                if len(w) >= 250:
                    row["pbr_pct"] = float((w <= pbr.iloc[bb]).mean())
            out.append(row)
    return ev.join(pd.DataFrame(out).set_index("i"))


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        out[pn] = {"n": int(len(d)), "R": round(float(d.R.mean()), 2), "순수익%": round(float(d.net.mean() * 100), 2), "승률": round(float((d.R > 0).mean()), 3),
                   "PF": pf(d.R), "손절률": round(float(d.exit.str.contains("손절").mean()), 3)}
    return out


def compare(x: pd.DataFrame, flag: pd.Series, rng) -> dict:
    keys = ["code", "entry_date", "sp", "R"]
    yes, no = x[flag == 1], x[flag == 0]
    pct = lambda d: d[keys[:3]].assign(R=d.net * 100)
    return {"해당": {"통계": stat(yes), "판정": judge(yes[keys], rng), "판정 순수익%": judge(pct(yes), rng)},
            "나머지": {"통계": stat(no), "판정": judge(no[keys], rng)},
            "해당 − 나머지 R": judge_diff(yes[keys], no[keys], rng), "해당 − 나머지 순수익%": judge_diff(pct(yes), pct(no), rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    sec = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(sec, on=["code", "rec_date"], how="inner")
    ev = ev[(ev.ns < 20) & ev.B.notna()].reset_index(drop=True)
    ev["R"] = ev.net / ev.sp
    ev = attach(ev)
    sq, nsq = ev[ev.B == True], ev[ev.B == False]
    tests = {"9.207 T²": lambda d: d.t2,
             "9.208 PBR 하위 10%": lambda d: (d.pbr_pct <= 0.10).astype(float).where(d.pbr_pct.notna()),
             "9.208 민감도 PBR 하위 20%": lambda d: (d.pbr_pct <= 0.20).astype(float).where(d.pbr_pct.notna())}
    res = {"비대량 사건": int(len(ev)), "응축": int(len(sq)), "비응축": int(len(nsq)), "검정": {}}
    for tn, fx in tests.items():
        d = {"주: 응축 · 장세 통합": compare(sq, fx(sq), rng)}
        for rg in ("횡보·전환", "하락장"):
            s = sq[sq.reg == rg]
            d[f"장세별: 응축 · {rg}"] = compare(s, fx(s), rng)
        d["상호작용 참고: 비응축 · 장세 통합"] = compare(nsq, fx(nsq), rng)
        res["검정"][tn] = d
        m = d["주: 응축 · 장세 통합"]
        print(tn, m["해당"]["통계"]["앞"].get("n"), m["해당"]["통계"]["최근"].get("n"), m["해당"]["판정"].get("판정"), m["해당 − 나머지 R"].get("판정"), flush=True)
    (results_dir() / "squeeze_t2_pbr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
