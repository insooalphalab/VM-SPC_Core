"""9.199 가짜 이탈 차트 모양 최근접 이웃 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_shape_knn.py   → results/fail_shape_knn.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from rejudge_top_rules import judge, judge_diff, pf
from validate_fail_doe_market import SPLIT, clean
from validate_recover_sector import load_events
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

W, GAP_DAYS, MIN_POOL = 34, 45, 300
KS = (20, 50, 100)


def shapes(ev: pd.DataFrame):
    P, V, ok = np.full((len(ev), W), np.nan), np.full((len(ev), W), np.nan), np.zeros(len(ev), bool)
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = clean(b)
        c, v, idx = b["close"].to_numpy(float), np.log1p(b["volume"].to_numpy(float)), b.index
        for i, d in zip(g.index, g.rec_date):
            r = int(idx.searchsorted(d))
            if r >= len(idx) or idx[r] != d or r < W - 1:
                continue
            P[i] = np.log(c[r - W + 1:r + 1] / c[r])
            vv = v[r - W + 1:r + 1]
            V[i] = vv - vv.mean()
            ok[i] = True
    return P, V, ok


def scores(X, ev, k):
    rec = ev.rec_date.to_numpy()
    known = ev.entry_date.to_numpy()
    R = ev.R.to_numpy()
    sq = (X ** 2).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * X @ X.T
    out = np.full(len(ev), np.nan)
    for i in range(len(ev)):
        pool = np.flatnonzero(known <= rec[i] - np.timedelta64(GAP_DAYS, "D"))
        if len(pool) < MIN_POOL:
            continue
        nn = pool[np.argpartition(D[i, pool], k)[:k]]
        out[i] = R[nn].mean()
    return out


def evaluate(x: pd.DataFrame, rng) -> dict:
    x = x.dropna(subset=["score"])
    keys = ["code", "entry_date", "sp", "R"]
    sel, rest = x[x.score > 0], x[x.score <= 0]
    st = lambda d: {pn: {"n": int(len(s)), "R": round(float(s.R.mean()), 2), "승률": round(float((s.R > 0).mean()), 3), "PF": pf(s.R)}
                    for pn, s in (("앞", d[d.entry_date < SPLIT]), ("최근", d[d.entry_date >= SPLIT]))}
    return {"n": int(len(x)), "선택 비율": round(float((x.score > 0).mean()), 3),
            "스피어만": {pn: spearman_ci(s, "score", "R", rng) for pn, s in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]))},
            "선택(점수>0)": {"통계": st(sel), "판정": judge(sel[keys], rng)}, "비선택": {"통계": st(rest), "판정": judge(rest[keys], rng)},
            "선택 − 비선택": judge_diff(sel[keys], rest[keys], rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events().sort_values("rec_date").reset_index(drop=True)
    P, V, ok = shapes(ev)
    ev, P, V = ev[ok].reset_index(drop=True), P[ok], V[ok]
    early = (ev.entry_date < SPLIT).to_numpy()
    PV = np.hstack([P / P[early].std(), V / V[early].std()])
    print("사건", len(ev), flush=True)
    res = {"사건": int(len(ev)), "칸": {}}
    for nm, X in (("P", P), ("PV", PV)):
        for k in KS:
            e = ev.assign(score=scores(X, ev, k))
            cell = {"주: 횡보·전환 비대량": evaluate(e[(e.reg == "횡보·전환") & (e.ns < 20)], rng), "참고: 전체": evaluate(e, rng)}
            res["칸"][f"{nm} · k{k}"] = cell
            m = cell["주: 횡보·전환 비대량"]
            print(nm, k, m["n"], m["선택 비율"], m["스피어만"]["최근"], m["선택(점수>0)"]["판정"]["판정"], m["선택 − 비선택"]["판정"], flush=True)
    (results_dir() / "fail_shape_knn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
