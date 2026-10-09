"""9.194 증권사 목표가 갭 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_target_gap.py   → results/target_gap.json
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

from rejudge_top_rules import pf
from sector import load_reports
from universe_all import validation_codes
from validate_fail_doe_market import clean
from validate_gap_strategy import COST
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HALF = pd.Timestamp("2026-02-01")
HS = (20, 60)
BANDS = [(-9, 0.10, "<10%"), (0.10, 0.25, "10–25%"), (0.25, 0.50, "25–50%"), (0.50, 9, "≥50%")]
N_BOOT, BLOCK = 2000, 60


def blocks(d):
    return np.busday_count(np.datetime64("2000-01-03"), d.to_numpy().astype("datetime64[D]")) // BLOCK


def spearman_ci(x, a, b, rng):
    if len(x) < 30:
        return {"n": int(len(x))}
    ra, rb = x[a].rank().to_numpy(), x[b].rank().to_numpy()
    keys, inv = np.unique(blocks(x.entry_date), return_inverse=True)
    S = np.stack([np.bincount(inv, weights=v, minlength=len(keys)) for v in (np.ones(len(x)), ra, rb, ra * ra, rb * rb, ra * rb)], 1)

    def f(n, sa, sb, saa, sbb, sab):
        return (n * sab - sa * sb) / np.sqrt((n * saa - sa * sa) * (n * sbb - sb * sb))
    pt = f(*S.sum(0))
    cs = f(*S[rng.integers(0, len(keys), (N_BOOT, len(keys)))].sum(1).T)
    lo, hi = np.nanpercentile(cs, [2.5, 97.5])
    return {"n": int(len(x)), "ρ": round(float(pt), 3), "CI": [round(float(lo), 3), round(float(hi), 3)]}


def diff_ci(hi, lo, col, rng):
    if len(hi) < 30 or len(lo) < 30:
        return {"n": [len(hi), len(lo)]}
    both = pd.concat([hi.assign(h=1.0), lo.assign(h=0.0)])
    keys, inv = np.unique(blocks(both.entry_date), return_inverse=True)
    y, h = both[col].to_numpy(), both.h.to_numpy()
    S = np.stack([np.bincount(inv, weights=v, minlength=len(keys)) for v in (y * h, h, y * (1 - h), 1 - h)], 1)
    pt = S[:, 0].sum() / S[:, 1].sum() - S[:, 2].sum() / S[:, 3].sum()
    bs = S[rng.integers(0, len(keys), (N_BOOT, len(keys)))].sum(1)
    d = bs[:, 0] / bs[:, 1] - bs[:, 2] / bs[:, 3]
    lo_, hi_ = np.nanpercentile(d, [2.5, 97.5])
    return {"n": [len(hi), len(lo)], "상위": round(float(hi[col].mean() * 100), 2), "하위": round(float(lo[col].mean() * 100), 2),
            "차이%p": round(float(pt * 100), 2), "CI": [round(float(lo_ * 100), 2), round(float(hi_ * 100), 2)]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rep = load_reports()
    rep = rep[(rep.tp > 0) & rep.broker.notna()]
    rep = rep[rep.code.isin(set(validation_codes()))]
    d = rep.groupby(["code", "date"], as_index=False).agg(tp=("tp", "median"), nb=("broker", "nunique"))
    io = load_bars(LONG_HISTORY, "069500")["open"]
    rows, nraw = [], len(d)
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 100:
            continue
        b = clean(b)
        o, c, hi = b["open"].to_numpy(float), b["close"].to_numpy(float), b["high"].to_numpy(float)
        ix = b.index
        mo = io.reindex(ix).to_numpy(float)
        last = -999
        for _, x in g.sort_values("date").iterrows():
            e = int(ix.searchsorted(x.date + pd.Timedelta(days=1)))
            p = int(ix.searchsorted(x.date, side="right")) - 1
            if e >= len(ix) or p < 20 or e - last < 20:
                continue
            gap = x.tp / c[p] - 1
            if not (-0.9 < gap < 3.0):
                continue
            row = {"code": code, "entry_date": ix[e], "gap": gap, "run20": c[p] / c[p - 20] - 1, "nb": x.nb}
            for h in HS:
                if e + h >= len(ix) or not (mo[e] > 0 and mo[e + h] > 0):
                    row[f"x{h}"] = np.nan
                    continue
                row[f"x{h}"] = (o[e + h] / o[e] - 1 - COST) - (mo[e + h] / mo[e] - 1)
            row["hit60"] = float(hi[e:e + 60].max() >= x.tp) if e + 60 <= len(ix) else np.nan
            last = e
            rows.append(row)
    ev = pd.DataFrame(rows)
    print("리포트(종목·일) 원", nraw, "사건", len(ev), flush=True)
    res = {"건수": {"원(종목·일)": nraw, "사건": int(len(ev))}, "갭 분포(10·25·50·75·90%)": [round(float(v), 3) for v in ev.gap.quantile([0.1, 0.25, 0.5, 0.75, 0.9])]}
    per = {"전체": ev, "전반": ev[ev.entry_date < HALF], "후반": ev[ev.entry_date >= HALF]}
    for h in HS:
        col = f"x{h}"
        res[f"H{h}"] = {}
        for pn, x in per.items():
            x = x.dropna(subset=[col])
            q1, q2 = x.gap.quantile([1 / 3, 2 / 3])
            bands = {}
            for lo, hi_, nm in BANDS:
                s = x[(x.gap >= lo) & (x.gap < hi_)]
                bands[nm] = {"n": int(len(s))} if len(s) < 30 else {"n": int(len(s)), "평균초과%": round(float(s[col].mean() * 100), 2), "중앙초과%": round(float(s[col].median() * 100), 2),
                                                              "승률": round(float((s[col] > 0).mean()), 3), "PF": pf(s[col])}
            res[f"H{h}"][pn] = {"스피어만": spearman_ci(x, "gap", col, rng), "구간": bands, "3분위 경계": [round(float(q1), 3), round(float(q2), 3)],
                                "상위−하위 1/3": diff_ci(x[x.gap >= q2], x[x.gap <= q1], col, rng), "전체 평균초과%": round(float(x[col].mean() * 100), 2)}
    res["서술"] = {}
    for pn, x in per.items():
        y = x.dropna(subset=["hit60"])
        res["서술"][pn] = {"갭−직전20일수익": round(float(x.gap.corr(x.run20, method="spearman")), 3), "60일 도달률": {}, "도달 n": {}}
        for lo, hi_, nm in BANDS:
            s = y[(y.gap >= lo) & (y.gap < hi_)]
            res["서술"][pn]["도달 n"][nm] = int(len(s))
            res["서술"][pn]["60일 도달률"][nm] = round(float(s.hit60.mean()), 3) if len(s) >= 30 else None
    sp = {p: res["H20"][p]["스피어만"] for p in ("전반", "후반")}
    ok = all(v.get("n", 0) >= 100 and "CI" in v for v in sp.values())
    sig = [("CI" in v and v["CI"][0] > 0) for v in sp.values()]
    res["판정"] = "표본 부족" if not ok else "정보 있음" if all(sig) else "한 기간만" if any(sig) else "관계 없음"
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (results_dir() / "target_gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
