"""9.191 그물망 상단 돌파 DOE — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_mesh_breakout_doe.py   → results/mesh_breakout_doe.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd

from describe_gap_band_period import diff_ci
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_combined_account import PERIODS
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_gap_strategy import COST, START, cut
from validate_hts_screen import READS
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

WS, LS, BS, TS, VS, HS = (0.05, 0.10, 0.15), ("L1", "L10"), ("B0", "B2"), ("T0", "T1"), ("V0", "V15"), (10, 20, 40)
CELLS = list(itertools.product(WS, LS, BS, TS, VS, HS))
CTRLS = list(itertools.product(WS, LS, TS, HS))
BASE = (0.10, "L1", "B0", "T0", "V0", 20)
MIN_N = 300
PS = ("앞", "최근", "최근1", "최근2")


def name(k):
    if len(k) == 6:
        w, l, b, t, v, h = k
        return f"W{int(w * 100)} {l} {b} {t} {v} H{h}"
    w, l, t, h = k
    return f"K1 W{int(w * 100)} {l} {t} H{h}"


def take(sg, o, H, rows, key, code, idx, sp):
    busy = -1
    for p in np.flatnonzero(sg):
        p = int(p)
        if p + 1 <= busy or not (o[p + 1] > 0):
            continue
        e = o[p + 1]
        busy = p + H + 1
        rows.append((key, code, idx[p + 1], o[p + H + 1] / e - 1 - COST, sp[p]))


def events_for(code, b, rows):
    n = len(b)
    o, c, v = (b[k].to_numpy(float) for k in ("open", "close", "volume"))
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    m120 = cs.rolling(120).mean().to_numpy()
    idx = b.index
    valid = np.isfinite(m60) & (idx >= START)
    valid[max(n - max(HS) - 3, 0):] = False
    with np.errstate(invalid="ignore", divide="ignore"):
        sp = np.maximum(1 - m60 / np.r_[o[1:], np.nan], 0.01)
    m = np.column_stack([cs.rolling(w).mean().to_numpy() for w in READS["M20"]])
    fin = np.isfinite(m).all(1)
    top = m.max(1)
    width = top / m.min(1) - 1
    gp = np.r_[False, (c[:-1] <= top[:-1]) & fin[:-1]]
    brk = {"B0": c > top, "B2": c >= top * 1.02}
    tr = {"T0": np.ones(n, bool), "T1": m120 > np.r_[np.full(20, np.nan), m120[:-20]]}
    v20 = pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    vol = {"V0": np.ones(n, bool), "V15": v >= 1.5 * v20}
    for w in WS:
        conv = fin & (width <= w)
        cv = {"L1": conv, "L10": conv & (pd.Series(conv.astype(float)).rolling(20).sum().to_numpy() >= 10)}
        for l, t in itertools.product(LS, TS):
            base = cv[l] & tr[t] & valid
            for h in HS:
                take(base & (c <= top), o, h, rows, (w, l, t, h), code, idx, sp)
            for bb, vv in itertools.product(BS, VS):
                sg = base & brk[bb] & gp & vol[vv]
                for h in HS:
                    take(sg, o, h, rows, (w, l, bb, t, vv, h), code, idx, sp)


def st(x, h):
    if not len(x):
        return {"n": 0}
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "보유일당bp": round(float(n.mean() * 1e4 / h), 1)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        events_for(code, clean(b), rows)
    ev = pd.DataFrame(rows, columns=["key", "code", "entry_date", "net", "sp"])
    del rows
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["R"] = ev.net / ev.sp
    print("사건", len(ev), flush=True)
    grp = {k: g.sort_values("entry_date").reset_index(drop=True) for k, g in ev.groupby("key", sort=False)}
    del ev
    empty = pd.DataFrame(columns=["key", "code", "entry_date", "net", "sp", "R"])
    res = {"대조": {}, "칸": {}}
    for k in CTRLS:
        x = grp.get(k, empty)
        res["대조"][name(k)] = {p: st(cut(x, *PERIODS[p]), k[3]) for p in PS}
    for k in CELLS:
        w, l, bb, t, vv, h = k
        x, c = grp.get(k, empty), grp.get((w, l, t, h), empty)
        d = {p: st(cut(x, *PERIODS[p]), h) for p in PS}
        d["대조 평균%"] = {p: res["대조"][name((w, l, t, h))][p].get("평균%") for p in ("앞", "최근")}
        if min(d["앞"]["n"], d["최근"]["n"]) >= 30:
            d["차이CI"] = {p: diff_ci(cut(x, *PERIODS[p]), cut(c, *PERIODS[p]), rng) for p in ("앞", "최근")}
            d["차이%p"] = {p: round(d[p]["평균%"] - d["대조 평균%"][p], 2) for p in ("앞", "최근")}
        res["칸"][name(k)] = d
    print("칸 계산 끝", flush=True)

    ok = [name(k) for k in CELLS if "차이CI" in res["칸"][name(k)] and min(res["칸"][name(k)]["앞"]["n"], res["칸"][name(k)]["최근"]["n"]) >= MIN_N]
    rank = sorted(ok, key=lambda s: -res["칸"][s]["차이CI"]["앞"][0])
    res["앞 순위(상위 10)"] = [(s, res["칸"][s]["차이CI"]["앞"], res["칸"][s]["차이CI"]["최근"]) for s in rank[:10]]
    res["선정"] = {}
    for s in rank[:3] + [name(BASE)]:
        k = next(kk for kk in CELLS if name(kk) == s)
        d = res["칸"][s]
        res["선정"][s] = {"선정 여부": s in rank[:3], "최근 확인": bool(d["차이CI"]["최근"][0] > 0),
                         "판정": judge(grp[k][["code", "entry_date", "R", "sp"]], rng),
                         "장세 건수(최근)": None}
        x = grp[k]
        reg = regime().shift(1).reindex(pd.DatetimeIndex(x.entry_date), method="pad")
        res["선정"][s]["장세 건수(최근)"] = pd.Series(reg.to_numpy())[x.entry_date.to_numpy() >= np.datetime64(SPLIT)].value_counts().to_dict()
        print("선정", s, d["앞"], d["최근"], d["차이CI"], res["선정"][s]["최근 확인"], res["선정"][s]["판정"].get("판정") if isinstance(res["선정"][s]["판정"], dict) else res["선정"][s]["판정"], flush=True)

    df = pd.DataFrame([{"W": k[0], "L": k[1], "B": k[2], "T": k[3], "V": k[4], "H": k[5],
                        "앞": res["칸"][name(k)].get("차이%p", {}).get("앞"), "최근": res["칸"][name(k)].get("차이%p", {}).get("최근"),
                        "앞bp": res["칸"][name(k)]["앞"].get("보유일당bp"), "최근bp": res["칸"][name(k)]["최근"].get("보유일당bp")} for k in CELLS])
    res["스피어만(칸 차이, 앞-최근)"] = round(float(df["앞"].rank().corr(df["최근"].rank())), 3)
    res["주효과(칸 차이 평균 %p)"] = {f: {str(lv): {p: round(float(g[p].mean()), 2) for p in ("앞", "최근")} for lv, g in df.groupby(f)} for f in ("W", "L", "B", "T", "V", "H")}
    res["주효과(보유일당 bp 평균)"] = {f: {str(lv): {p: round(float(g[p + "bp"].mean()), 1) for p in ("앞", "최근")} for lv, g in df.groupby(f)} for f in ("W", "L", "B", "T", "V", "H")}
    print("스피어만", res["스피어만(칸 차이, 앞-최근)"], flush=True)
    print("주효과", json.dumps(res["주효과(칸 차이 평균 %p)"], ensure_ascii=False), flush=True)
    (results_dir() / "mesh_breakout_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
