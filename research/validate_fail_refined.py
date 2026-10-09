"""가짜 이탈 정교화 룰 — 깊이 3.5–6% · 1–3일 체류 · 5일 안 복귀 · RS ≥ 70 · 복귀 거래량(DOE) — docs/검증/03_가짜이탈.md 9.119 사전 등록 그대로.

  python research/validate_fail_refined.py   → results/fail_refined.json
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
import validate_rebreakout as vr
from box_rules import BOX
from build_winrate_table import pf
from universe_all import validation_codes
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

START, SPLIT, HALF, END, OLD = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
RECOVER, HOLD, T = 5, 20, 0.15
REGS = ("횡보·전환", "상승장", "하락장")


def sim(o, h, l, c, e, stop, tgt):
    entry = o[e]
    for j in range(e, min(e + HOLD, len(c))):
        if j > e and o[j] <= stop:
            return o[j] / entry - 1
        if j > e and o[j] >= tgt:
            return o[j] / entry - 1
        if l[j] <= stop:
            return stop / entry - 1
        if h[j] >= tgt:
            return tgt / entry - 1
    return c[min(e + HOLD, len(c)) - 1] / entry - 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    bars = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= 400:
            bars[code] = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    rows = []
    for code, b in bars.items():
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        n = len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        L = b["low"].rolling(BOX).min().shift(1).to_numpy()
        va = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
        rs = RS[code].reindex(b.index).to_numpy()
        bb = max(int(b.index.searchsorted(START)), BOX + 1)
        busy = -1
        while bb < n - 2:
            if bb <= busy or not np.isfinite(L[bb]) or not (c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
                bb += 1
                continue
            Lb, Hb = L[bb], H[bb]
            r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > Lb), None)
            if r is None:
                bb += 1
                continue
            e = r + 1
            stop, tgt = l[bb:r + 1].min(), Hb
            if not stop < o[e] < tgt:
                bb = r + 1
                continue
            ret = sim(o, h, l, c, e, stop, tgt)
            rows.append({"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[bb], np.nan), "depth": 1 - stop / Lb, "stay": r - bb,
                         "rs": rs[bb], "vx": v[r] / va[r] if va[r] > 0 else np.nan, "R": (ret - vb.COST) / max(1 - stop / o[e], 0.01)})
            busy = e + HOLD
            bb = r + 1
    d = pd.DataFrame(rows).dropna(subset=["rs", "vx"])
    d.to_csv(results_dir() / "fail_refined_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    excl = lambda q: q[1] > 0 or q[2] < 0

    def comp(a, b_):
        o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng) if len(per(a, OLD, SPLIT)) >= 30 else (np.nan,) * 3
        r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng) if len(per(a, SPLIT, END)) >= 30 else (np.nan,) * 3
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        if not np.isfinite(o_[0]) or not np.isfinite(r2[0]):
            v_ = "표본 부족"
        elif abs(r2[0]) >= T and abs(o_[0]) >= T and np.sign(o_[0]) == np.sign(r2[0]) and excl(o_) and excl(r2):
            v_ = "검증됨"
        elif abs(r2[0]) >= T and excl(r2) and np.sign(h1) == np.sign(h2) == np.sign(r2[0]):
            v_ = "최근경향"
        else:
            v_ = "아님"
        return {"차이 앞 [CI]": [round(q, 2) for q in o_], "차이 최근 [CI]": [round(q, 2) for q in r2], "반쪽": [round(h1, 2), round(h2, 2)], "판정": v_}

    desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                      "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None}
    conds = {"깊이 3.5–6%": lambda z: (z.depth >= 0.035) & (z.depth < 0.06), "체류 ≤ 3일": lambda z: z.stay <= 3,
             "RS ≥ 70": lambda z: z.rs >= 0.70, "복귀 거래량 ≥ 1.5배": lambda z: z.vx >= 1.5}
    U = lambda z: conds["깊이 3.5–6%"](z) & conds["체류 ≤ 3일"](z) & conds["RS ≥ 70"](z) & conds["복귀 거래량 ≥ 1.5배"](z)
    B = lambda z: (z.depth >= 0.035) & (z.stay <= 3)
    res = {"사건": len(d)}
    for rg in REGS:
        x = d[d.reg == rg]
        u, bse = x[U(x)], x[B(x)]
        out = {"U 사용자 룰": desc(u), "B 현행": desc(bse), "U − B": comp(u, bse)}
        abl = {}
        for k in conds:
            keep = [f for kk, f in conds.items() if kk != k]
            mask = np.logical_and.reduce([f(x) for f in keep])
            abl[f"{k} 뺌"] = {**desc(x[mask]), "− B": comp(x[mask], bse)["차이 최근 [CI]"]}
        out["조건 하나씩 뺀 룰"] = abl
        fac = {}
        for nm, col, edges, labs in (("깊이", "depth", [-1, 0.035, 0.06, 0.12, 9], ["< 3.5%", "3.5–6%", "6–12%", "≥ 12%"]),
                                     ("체류", "stay", [0, 1, 2, 3, 5], ["1일", "2일", "3일", "4–5일"]),
                                     ("RS", "rs", [-1, 0.5, 0.7, 2], ["< 50", "50–70", "≥ 70"]),
                                     ("복귀 거래량", "vx", [-1, 1, 1.5, 999], ["< 1배", "1–1.5배", "≥ 1.5배"])):
            g = x.assign(lv=pd.cut(x[col], edges, labels=labs))
            fac[nm] = {str(k): desc(gg) for k, gg in g.groupby("lv")}
        g = x.assign(lv=pd.cut(x.depth, [-1, 0.035, 0.06, 0.12, 9], labels=["a", "b", "c", "d"]))
        fac["깊이 6–12% − 3.5–6%"] = comp(g[g.lv == "c"], g[g.lv == "b"])
        g = x.assign(lv=pd.cut(x.rs, [-1, 0.5, 0.7, 2], labels=["a", "b", "c"]))
        fac["RS ≥ 70 − < 50"] = comp(g[g.lv == "c"], g[g.lv == "a"])
        fac["체류 4–5일 − 1–3일"] = comp(x[x.stay >= 4], x[x.stay <= 3])
        out["요인"] = fac
        res[rg] = out
    (results_dir() / "fail_refined.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
