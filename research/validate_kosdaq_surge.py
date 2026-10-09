"""9.192 코스닥 급등 + 거래대금 폭증 마감 종목의 다음날 이후 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_kosdaq_surge.py   → results/kosdaq_surge.json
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
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

PS = ("앞", "최근", "최근1", "최근2")
GS, VRS, ES, HS = (0.10, 0.15, 0.20), (3, 5, 10), ("E0", "E20"), (1, 5, 20)
GMAX = 0.29
MAIN = (0.10, 5, "E0", 5)


def kosdaq_codes():
    ks = {ln[:9].strip() for ln in (_ROOT / "state" / "kosdaq_code_master.txt").read_text(encoding="utf-8").splitlines()}
    return [c for c in validation_codes() if c in ks]


def events_for(code, b, rows):
    n = len(b)
    o, c, v = (b[k].to_numpy(float) for k in ("open", "close", "volume"))
    cs = b["close"]
    m60 = cs.rolling(60).mean().to_numpy()
    idx = b.index
    val = c * v
    v20 = pd.Series(val).shift(1).rolling(20).mean().to_numpy()
    prev = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = c / prev - 1
        vr = val / v20
        run20 = prev / pd.Series(c).shift(21).to_numpy() - 1
    valid = np.isfinite(m60) & (idx >= START) & np.isfinite(vr) & (c >= 100) & (c <= 100000)
    valid[max(n - max(HS) - 3, 0):] = False
    early = np.isfinite(run20) & (run20 <= 0.20)
    gate = {"E0": np.ones(n, bool), "E20": early}
    for gl, vl, el, h in itertools.product(GS, VRS, ES, HS):
        sg = valid & (g >= gl) & (g < GMAX) & (vr >= vl) & gate[el]
        take(sg, o, c, m60, h, rows, ("S", gl, vl, el, h), code, idx, g, run20)
    for h in HS:
        sg = valid & (g >= 0.10) & (g < GMAX) & (vr < 3)
        take(sg, o, c, m60, h, rows, ("K", h), code, idx, g, run20)
        take(valid, o, c, m60, h, rows, ("U", h), code, idx, g, run20)


def take(sg, o, c, m60, H, rows, key, code, idx, g, run20):
    busy = -1
    for p in np.flatnonzero(sg):
        p = int(p)
        if p + 1 <= busy or not (o[p + 1] > 0):
            continue
        e = o[p + 1]
        busy = p + 1 + H
        rows.append((key, code, idx[p + 1], o[p + 1 + H] / e - 1 - COST, o[p + 1 + H] / c[p] - 1 - COST, e / c[p] - 1,
                     max(1 - m60[p] / e, 0.01), run20[p]))


def st(x, h):
    if not len(x):
        return {"n": 0}
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "종목 수": int(x.code.nunique())}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    codes = kosdaq_codes()
    rows = []
    for code in codes:
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        events_for(code, clean(b), rows)
    ev = pd.DataFrame(rows, columns=["key", "code", "entry_date", "net", "net0", "gap", "sp", "run20"])
    del rows
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["R"] = ev.net / ev.sp
    print("종목", len(codes), "사건", len(ev), flush=True)
    grp = {k: g.sort_values("entry_date").reset_index(drop=True) for k, g in ev.groupby("key", sort=False)}
    empty = ev.iloc[0:0]
    res = {"종목 수": len(codes), "대조": {}, "칸": {}}
    for h in HS:
        res["대조"][f"K H{h}"] = {p: st(cut(grp.get(("K", h), empty), *PERIODS[p]), h) for p in PS}
        res["대조"][f"U H{h}"] = {p: st(cut(grp.get(("U", h), empty), *PERIODS[p]), h) for p in PS}
    for k in itertools.product(GS, VRS, ES, HS):
        x, kk = grp.get(("S",) + k, empty), grp.get(("K", k[3]), empty)
        d = {p: st(cut(x, *PERIODS[p]), k[3]) for p in PS}
        if min(d["앞"]["n"], d["최근"]["n"]) >= 30:
            d["차이CI"] = {p: diff_ci(cut(x, *PERIODS[p]), cut(kk, *PERIODS[p]), rng) for p in ("앞", "최근")}
            d["차이%p"] = {p: round(d[p]["평균%"] - res["대조"][f"K H{k[3]}"][p]["평균%"], 2) for p in ("앞", "최근")}
        res["칸"][f"g{int(k[0] * 100)} VR{k[1]} {k[2]} H{k[3]}"] = d
    ok = [s for s, d in res["칸"].items() if "차이CI" in d and min(d["앞"]["n"], d["최근"]["n"]) >= 100]
    rank = sorted(ok, key=lambda s: -res["칸"][s]["차이CI"]["앞"][0])
    res["앞 순위(상위 10)"] = [(s, res["칸"][s]["차이CI"]["앞"], res["칸"][s]["차이CI"]["최근"]) for s in rank[:10]]
    mn = f"g{int(MAIN[0] * 100)} VR{MAIN[1]} {MAIN[2]} H{MAIN[3]}"
    res["선정"] = {}
    for s in rank[:3] + [mn]:
        d = res["칸"][s]
        gk = s.split()
        k = (int(gk[0][1:]) / 100, int(gk[1][2:]), gk[2], int(gk[3][1:]))
        x = grp[("S",) + k]
        reg = regime().shift(1).reindex(pd.DatetimeIndex(x.entry_date), method="pad")
        res["선정"][s] = {"선정 여부": s in rank[:3], "최근 확인": bool("차이CI" in d and d["차이CI"]["최근"][0] > 0),
                         "판정": judge(x[["code", "entry_date", "R", "sp"]], rng) if len(x) >= 60 else "표본 부족",
                         "장세 건수(최근)": pd.Series(reg.to_numpy())[x.entry_date.to_numpy() >= np.datetime64(SPLIT)].value_counts().to_dict()}
    x = grp.get(("S",) + MAIN, empty)
    desc = {}
    for p in PS:
        sx = cut(x, *PERIODS[p])
        if len(sx):
            desc[p] = {"갭 평균%": round(float(sx.gap.mean() * 100), 2), "갭 중앙%": round(float(sx.gap.median() * 100), 2), "갭 +5%↑ 비율": round(float((sx.gap >= 0.05).mean()), 3),
                       "신호일 종가 매수 평균%": round(float(sx.net0.mean() * 100), 2),
                       "초기(직전 20일 ≤ +20%)": st(sx[sx.run20 <= 0.20], MAIN[3]), "초과": st(sx[sx.run20 > 0.20], MAIN[3])}
    res["서술(주 정의)"] = desc
    for s in res["선정"]:
        d = res["칸"][s]
        print(s, res["선정"][s]["선정 여부"], d["앞"], d["최근"], d.get("차이CI"), res["선정"][s]["최근 확인"], flush=True)
    (results_dir() / "kosdaq_surge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
