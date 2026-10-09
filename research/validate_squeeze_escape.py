"""9.212 응축 뒤 첫 위쪽 탈출(길이 · 탈출 봉 상승폭) · 9.213 × T² — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_squeeze_escape.py   → results/squeeze_escape.json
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
from box_rules import BOX, t2_flags
from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, HOLD, SPLIT, START, clean
from validate_fail_stop_hold import sim_hold
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SHRINK, LAG = 0.7, 20
LEN_BINS = [("1–4일", 1, 4), ("5–9일", 5, 9), ("10–19일", 10, 19), ("20–39일", 20, 39), ("40일+", 40, 10 ** 6)]
UP_BINS = [("<3%", -1, 0.03), ("3–6%", 0.03, 0.06), ("6–10%", 0.06, 0.10), ("10–20%", 0.10, 0.20), ("≥20%", 0.20, 10.0)]


def collect(reg):
    rows, esc = [], {"위": 0, "아래": 0}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        Hs, Ls = b["high"].rolling(BOX).max().shift(1), b["low"].rolling(BOX).min().shift(1)
        H, L = Hs.to_numpy(), Ls.to_numpy()
        W = (Hs / Ls - 1).to_numpy()
        sq = np.zeros(n, bool)
        sq[LAG:] = W[LAG:] <= SHRINK * W[:-LAG]
        sq &= np.isfinite(W) & np.isfinite(np.roll(W, LAG))
        t2 = t2_flags(b)
        start = max(int(idx.searchsorted(START)), BOX + LAG + 1)
        streak, done, busy, run_t2 = 0, False, -1, False
        nsq_done, nsq_streak = False, 0
        for t in range(1, n - 1):
            if sq[t - 1]:
                if streak == 0:
                    done, run_t2 = False, False
                streak += 1
                run_t2 |= bool(t2[t - 1])
            else:
                streak, done = 0, True
            if t < start or not np.isfinite(H[t]):
                continue
            up, dn = c[t] > H[t], c[t] < L[t]
            kind = None
            if streak > 0 and not done and (up or dn):
                done = True
                esc["위" if up else "아래"] += 1
                kind = "응축" if up else None
            elif streak == 0 and up and c[t - 1] <= H[t - 1]:
                kind = "비응축"
            if kind is None or t <= busy:
                continue
            e, stop = t + 1, L[t]
            if not stop < o[e]:
                continue
            res = sim_hold(o, h, l, c, e, stop, np.inf, None)
            busy = e + HOLD
            rows.append({"code": code, "date": idx[t], "entry_date": idx[e], "kind": kind, "reg": reg.get(idx[t]), "len": streak,
                         "up": c[t] / c[t - 1] - 1, "sp": max(1 - stop / o[e], 0.01), "net": res[0] - vb.COST, "exit": res[2],
                         "t1": float(bool(t2[t])), "t2": float(run_t2), "W": W[t]})
    d = pd.DataFrame(rows)
    d["R"] = d.net / d.sp
    return d, esc


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        out[pn] = {"n": int(len(d)), "승률": round(float((d.net > 0).mean()), 3), "R": round(float(d.R.mean()), 2), "순수익%": round(float(d.net.mean() * 100), 2),
                   "PF": pf(d.R), "손절률": round(float(d.exit.str.contains("손절").mean()), 3), "평균 손절 거리%": round(float(d.sp.mean() * 100), 2)}
    return out


def binned(x, col, bins, rng, keys):
    out = {}
    for nm, lo, hi in bins:
        y = x[(x[col] >= lo) & (x[col] <= hi)] if col == "len" else x[(x[col] >= lo) & (x[col] < hi)]
        rest = x.drop(y.index)
        out[nm] = {"통계": stat(y), "판정": judge(y[keys], rng), "− 나머지": judge_diff(y[keys], rest[keys], rng) if len(y) >= 30 else {"n": len(y)}}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d, esc = collect(regime())
    keys = ["code", "entry_date", "sp", "R"]
    s, ns = d[d.kind == "응축"].copy(), d[d.kind == "비응축"]
    s["lb"] = np.searchsorted([4, 9, 19, 39], s["len"], side="left")
    s["ub"] = np.searchsorted([0.03, 0.06, 0.10, 0.20], s["up"], side="right")
    print("응축 탈출", esc, "사건", len(s), "비응축 돌파", len(ns), flush=True)
    res = {"첫 탈출 방향": esc, "응축 위쪽 탈출 사건": int(len(s)), "비응축 첫 돌파(참고)": {"통계": stat(ns), "판정": judge(ns[keys], rng)},
           "응축 전체": {"통계": stat(s), "판정": judge(s[keys], rng), "− 비응축": judge_diff(s[keys], ns[keys], rng)}}
    res["9.212"] = {"길이": binned(s, "len", LEN_BINS, rng, keys), "상승폭": binned(s, "up", UP_BINS, rng, keys),
                    "스피어만 길이": {pn: spearman_ci(z, "lb", "R", rng) for pn, z in (("앞", s[s.entry_date < SPLIT]), ("최근", s[s.entry_date >= SPLIT]))},
                    "스피어만 상승폭": {pn: spearman_ci(z, "ub", "R", rng) for pn, z in (("앞", s[s.entry_date < SPLIT]), ("최근", s[s.entry_date >= SPLIT]))},
                    "길이 × 상승폭": {f"{ln} × {un}": stat(s[(s.lb == i) & (s.ub == j)]) for i, (ln, _, _) in enumerate(LEN_BINS) for j, (un, _, _) in enumerate(UP_BINS)},
                    "장세별": {rg: {"통계": stat(s[s.reg == rg]), "판정": judge(s[s.reg == rg][keys], rng),
                                 "상승폭": {un: stat(s[(s.reg == rg) & (s.ub == j)]) for j, (un, _, _) in enumerate(UP_BINS)}} for rg in ("상승장", "횡보·전환", "하락장")}}
    for nm, lb in (("길이", "lb"), ("상승폭", "ub")):
        print(nm, {k: (v["통계"]["앞"].get("n"), v["통계"]["최근"].get("n"), v["통계"]["최근"].get("승률"), v["판정"].get("판정"), v["− 나머지"].get("판정")) for k, v in res["9.212"][nm].items()}, flush=True)
    r13 = {}
    for tn in ("t1", "t2"):
        z = {"해당 비율": round(float(s[tn].mean()), 3), "전체": {"해당": {"통계": stat(s[s[tn] == 1]), "판정": judge(s[s[tn] == 1][keys], rng)},
                                                              "나머지": {"통계": stat(s[s[tn] == 0])}, "해당 − 나머지": judge_diff(s[s[tn] == 1][keys], s[s[tn] == 0][keys], rng)}}
        for rg in ("상승장", "횡보·전환", "하락장"):
            q = s[s.reg == rg]
            z[rg] = {"해당": stat(q[q[tn] == 1]), "나머지": stat(q[q[tn] == 0]), "해당 − 나머지": judge_diff(q[q[tn] == 1][keys], q[q[tn] == 0][keys], rng)}
        if tn == "t1":
            z["상승폭 구간 안"] = {un: {"해당": stat(s[(s.ub == j) & (s.t1 == 1)]), "나머지": stat(s[(s.ub == j) & (s.t1 == 0)]),
                                     "R 차이 앞 / 최근": [round(float(s[(s.ub == j) & (s.t1 == 1) & (s.entry_date < SPLIT)].R.mean() - s[(s.ub == j) & (s.t1 == 0) & (s.entry_date < SPLIT)].R.mean()), 2),
                                                       round(float(s[(s.ub == j) & (s.t1 == 1) & (s.entry_date >= SPLIT)].R.mean() - s[(s.ub == j) & (s.t1 == 0) & (s.entry_date >= SPLIT)].R.mean()), 2)]}
                                for j, (un, _, _) in enumerate(UP_BINS)}
        r13[tn] = z
        print(tn, z["해당 비율"], z["전체"]["해당"]["판정"].get("판정"), z["전체"]["해당 − 나머지"].get("판정"), flush=True)
    res["9.213"] = r13
    (results_dir() / "squeeze_escape.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    d.to_csv(results_dir() / "squeeze_escape_events.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
