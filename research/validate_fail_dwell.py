"""가짜 이탈 체류 일수 — 당일 꼬리 · 1–3 · 4–5 · 6–10 · 11–15일 — docs/검증/03_가짜이탈.md 9.141 사전 등록 그대로.

  python research/validate_fail_dwell.py   → results/fail_dwell.json · results/fail_dwell_events.csv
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
from validate_fail_refined import sim, HOLD
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

START, SPLIT, HALF, END, OLD = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
RECOVER = 15
BINS = [(-1, 0, "0일 꼬리"), (0, 1, "1일"), (1, 2, "2일"), (2, 3, "3일"), (3, 5, "4–5일"), (5, 10, "6–10일"), (10, 15, "11–15일")]


def lab(s):
    return next(n for lo, hi, n in BINS if lo < s <= hi)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        L = b["low"].rolling(BOX).min().shift(1).to_numpy()
        s0 = max(int(b.index.searchsorted(START)), BOX + 1)
        for wick in (False, True):
            bb, busy = s0, -1
            while bb < n - 2:
                ok = np.isfinite(L[bb]) and c[bb - 1] >= L[bb - 1] and bb > busy
                if wick:
                    ok = ok and l[bb] < L[bb] <= c[bb]
                    r = bb
                else:
                    ok = ok and c[bb] < L[bb]
                    r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > L[bb]), None) if ok else None
                if not ok or r is None or r + 1 >= n:
                    bb += 1
                    continue
                e = r + 1
                stop, tgt = l[bb:r + 1].min(), H[bb]
                if not stop < o[e] < tgt:
                    bb = r + 1
                    continue
                ret = sim(o, h, l, c, e, stop, tgt)
                rows.append({"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[bb], np.nan), "depth": 1 - stop / L[bb],
                             "stay": r - bb, "R": (ret - vb.COST) / max(1 - stop / o[e], 0.01)})
                busy = e + HOLD
                bb = r + 1
    d = pd.DataFrame(rows).dropna(subset=["reg"])
    d["bin"] = d.stay.map(lab)
    d.to_csv(results_dir() / "fail_dwell_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                      "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None}

    def comp(a, b_):
        o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng)
        r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        cut = pd.concat([a, b_]).R.quantile(0.99)
        a2, b2 = a[a.R <= cut], b_[b_.R <= cut]
        tr = [float(per(a2, lo, hi).R.mean() - per(b2, lo, hi).R.mean()) for lo, hi in ((OLD, SPLIT), (SPLIT, END))]
        vals = [o_[0], r2[0], h1, h2, *tr]
        same = all(v > 0 for v in vals) or all(v < 0 for v in vals)
        excl = r2[1] > 0 or r2[2] < 0
        v_ = "검증됨" if same and excl else "약함" if same else "아님"
        return {"차이 앞 [CI]": [round(q, 2) for q in o_], "최근 [CI]": [round(q, 2) for q in r2], "반쪽": [round(h1, 2), round(h2, 2)],
                "상위 1% 뺀 앞 / 최근": [round(q, 2) for q in tr], "판정": v_}

    names = [n for _, _, n in BINS]
    res = {"사건": len(d)}
    for scope, x in (("깊이 ≥ 3.5% (현행)", d[d.depth >= 0.035]), ("깊이 제한 없음", d)):
        base = x[x.stay.between(1, 3)]
        out = {"구간": {nm: desc(x[x.bin == nm]) for nm in names}, "1–3일": desc(base)}
        if scope.startswith("깊이 ≥"):
            out["구간 − 1–3일"] = {nm: comp(x[x.bin == nm], base) for nm in ("0일 꼬리", "4–5일", "6–10일", "11–15일")}
            out["장세별"] = {rg: {nm: desc(x[(x.reg == rg) & (x.bin == nm)]) for nm in names} for rg in ("횡보·전환", "상승장", "하락장")}
        res[scope] = out
    (results_dir() / "fail_dwell.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
