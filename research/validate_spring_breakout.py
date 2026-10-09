"""스프링(가짜 이탈) 뒤 돌파 — 와이코프 매집 — docs/검증/04_돌파.md 9.117 사전 등록 그대로.

  python research/validate_spring_breakout.py   → results/spring_breakout.json  (먼저 validate_sideways_breakout.py)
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

import validate_rebreakout as vr
from box_rules import BOX, FAIL_RECOVER, t2_flags
from build_winrate_table import pf
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
WINS, T = (30, 60, 120), 0.15


def springs(c: np.ndarray, l: np.ndarray, L: np.ndarray) -> list[tuple[int, int, float]]:
    """(이탈일 b, 복귀일 r, 깊이) — 종가 < 직전 30일 하단 → 3일 안 종가 복귀."""
    out, b = [], BOX
    n = len(c)
    while b < n - 1:
        if np.isfinite(L[b]) and c[b] < L[b]:
            r = next((k for k in range(b + 1, min(b + 1 + FAIL_RECOVER, n)) if c[k] > L[b]), None)
            if r is not None:
                out.append((b, r, 1 - l[b:r + 1].min() / L[b]))
                b = r + 1
                continue
        b += 1
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6), R=lambda z: z.R2).reset_index(drop=True)
    info = {}
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
        c, l = b["close"].to_numpy(float), b["low"].to_numpy(float)
        L = b["low"].rolling(BOX).min().shift(1).to_numpy()
        try:
            t2 = np.asarray(t2_flags(b), bool)
        except Exception:
            t2 = np.zeros(len(b), bool)
        sp = springs(c, l, L)
        rs_ = np.array([r for _, r, _ in sp]) if sp else np.array([], int)
        pos = b.index.searchsorted(g.entry_date) - 1
        for i, t in zip(g.index, pos):
            row = {}
            for W in WINS:
                m = [(bb, r, dep) for (bb, r, dep) in sp if t - W <= r < t]
                row[f"s{W}"] = bool(m)
                if W == 60 and m:
                    bb, r, dep = m[-1]
                    row.update(depth=dep, sp_t2=bool(t2[bb]) if bb < len(t2) else False, gap=t - r)
            info[i] = row
    f = pd.DataFrame.from_dict(info, orient="index")
    d = d.join(f)
    d.to_csv(results_dir() / "spring_breakout_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    cut = d.R.quantile(0.99)

    def eff(x, col, ci=True):
        a, b_ = x[x[col] == True], x[x[col] == False]
        if ci:
            o = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng)
            r = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng)
        else:
            o = (float(per(a, OLD, SPLIT).R.mean() - per(b_, OLD, SPLIT).R.mean()),)
            r = (float(per(a, SPLIT, END).R.mean() - per(b_, SPLIT, END).R.mean()),)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        return a, b_, o, r, h1, h2

    res = {"사건": len(d)}
    a, b_, o, r, h1, h2 = eff(d, "s60")
    excl = lambda q: q[1] > 0 or q[2] < 0
    if abs(r[0]) >= T and abs(o[0]) >= T and np.sign(o[0]) == np.sign(r[0]) and excl(o) and excl(r):
        v = "검증됨"
    elif abs(r[0]) >= T and excl(r) and np.sign(h1) == np.sign(h2) == np.sign(r[0]):
        v = "최근경향"
    else:
        v = "아님"
    res["주(W = 60): 스프링 있음 − 없음"] = {
        "건수 있음 / 없음": [len(a), len(b_)], "R 있음 / 없음": [round(float(a.R.mean()), 2), round(float(b_.R.mean()), 2)],
        "승률 · 수익 배수 있음": [round(float((a.R > 0).mean()), 3), pf(a.R)], "승률 · 수익 배수 없음": [round(float((b_.R > 0).mean()), 3), pf(b_.R)],
        "차이 앞 [CI]": [round(q, 2) for q in o], "차이 최근 [CI]": [round(q, 2) for q in r], "반쪽": [round(h1, 2), round(h2, 2)], "판정": v}
    sign, robust = np.sign(r[0]), {}
    for W in WINS:
        _, _, oo, rr_, *_ = eff(d, f"s{W}", ci=False)
        _, _, ot, rt, *_ = eff(d[d.R <= cut], f"s{W}", ci=False)
        robust[f"W = {W}"] = {"앞 / 최근": [round(oo[0], 2), round(rr_[0], 2)], "상위 1% 뺀 앞 / 최근": [round(ot[0], 2), round(rt[0], 2)],
                              "같은 부호": bool(np.sign(oo[0]) == np.sign(rr_[0]) == np.sign(ot[0]) == np.sign(rt[0]) == sign)}
    res["DOE 확인"] = robust
    res["칩 후보"] = v != "아님" and all(x["같은 부호"] for x in robust.values())
    s60 = d[d.s60 == True].copy()
    s60["dbin"] = pd.cut(s60.depth, [-1, 0.035, 0.06, 9], labels=["< 3.5%", "3.5–6%", "≥ 6%"])
    s60["gbin"] = pd.cut(s60.gap, [0, 10, 30, 60], labels=["1–10일", "11–30일", "31–60일"])
    desc = lambda g: {"건수": len(g), "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3), "수익 배수": pf(g.R)}
    res["서술: 스프링 깊이"] = {str(k): desc(g) for k, g in s60.groupby("dbin")}
    res["서술: 스프링 T²"] = {("T² 동반" if k else "T² 없음"): desc(g) for k, g in s60.groupby("sp_t2")}
    res["서술: 스프링 → 돌파 거리"] = {str(k): desc(g) for k, g in s60.groupby("gbin")}
    (results_dir() / "spring_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
