"""9.182 60일선 위치 상위 50% 분할 익절 격자 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_scale_out.py   → results/scale_out.json  (holding_factors_panel.csv 필요)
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

from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT = pd.Timestamp("2021-06-01")
COST, HMAX, BLOCK, NB = 0.003, 60, 12, 2000
LV = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
GROUPS = {"상위 0–5%": (0, 0.05), "5–10%": (0.05, 0.10), "10–20%": (0.10, 0.20), "20–50%": (0.20, 0.50), "합친 전체(상위 50%)": (0, 0.50)}


def collect() -> pd.DataFrame:
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl["top"] = 1 - pnl.groupby("date").ma60.rank(pct=True)
    pnl = pnl[pnl.top <= 0.5]
    rows, tps = [], []
    for code, g in pnl.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(axis=1)]
        o, h, c = (b[k].to_numpy(float) for k in ("open", "high", "close"))
        ma = b["close"].rolling(60).mean().to_numpy()
        n = len(c)
        for i, p in zip(g.index, b.index.searchsorted(g.date)):
            if p + HMAX + 1 >= n or not np.isfinite(ma[p]) or c[p] <= ma[p]:
                continue
            e = o[p + 1]
            cc, mm = c[p + 1:p + HMAX + 1], ma[p + 1:p + HMAX + 1]
            br = np.flatnonzero(cc[:HMAX - 1] < mm[:HMAX - 1])
            if len(br):
                k = int(br[0]) + 1
                xd, xpx, lastk = k + 1, o[p + k + 1], k
            else:
                xd, xpx, lastk = HMAX, c[p + HMAX], HMAX
            hh = h[p + 1:p + 1 + lastk]
            tp = np.full(len(LV), np.nan)
            for j, L in enumerate(LV):
                hit = np.flatnonzero(hh >= e * (1 + L))
                if len(hit):
                    tp[j] = max(e * (1 + L), o[p + 1 + hit[0]]) / e - 1
            rows.append((i, xpx / e - 1, xd))
            tps.append(tp)
    ev = pd.DataFrame(rows, columns=["i", "ex", "xd"]).set_index("i")
    ev[[f"tp{j}" for j in range(len(LV))]] = np.array(tps)
    d = pnl.join(ev, how="inner")
    d["reg"] = regime().reindex(d.date).to_numpy()
    return d


def rules():
    out = [("무익절", {})]
    for j in range(len(LV)):
        for w in (0.25, 1 / 3, 0.5, 2 / 3, 1.0):
            out.append((f"1단 +{LV[j]:.0%} {w:.0%}", {j: w}))
    for a, b in itertools.combinations(range(len(LV)), 2):
        for w1, w2 in ((1 / 3, 1 / 3), (0.25, 0.25), (0.5, 0.25), (0.25, 0.5)):
            out.append((f"2단 +{LV[a]:.0%} {w1:.0%} · +{LV[b]:.0%} {w2:.0%}", {a: w1, b: w2}))
    for a, b, c in itertools.combinations(range(len(LV)), 3):
        out.append((f"3단 +{LV[a]:.0%} · +{LV[b]:.0%} · +{LV[c]:.0%} 각 25%", {a: 0.25, b: 0.25, c: 0.25}))
    return out


def ret(d: pd.DataFrame, ws: dict) -> np.ndarray:
    ex = d.ex.to_numpy()
    r = ex * (1 - sum(ws.values()))
    for j, w in ws.items():
        tp = d[f"tp{j}"].to_numpy()
        r = r + w * np.where(np.isnan(tp), ex, tp)
    return r - COST


def stat(r: np.ndarray) -> dict:
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(len(r)), "평균%": round(float(r.mean() * 100), 2), "승률": round(float((r > 0).mean()), 3), "수익 배수": round(float(pos / neg), 2) if neg > 0 else None}


def boot(dates, diff, rng):
    s = pd.DataFrame({"d": dates, "x": diff}).groupby("d").x.agg(["sum", "count"]).sort_index()
    sm, ct = s["sum"].to_numpy(), s["count"].to_numpy()
    nb = int(np.ceil(len(sm) / BLOCK))
    starts = np.arange(len(sm))
    est = []
    for _ in range(NB):
        st = rng.choice(starts, nb)
        idx = (st[:, None] + np.arange(BLOCK)[None, :]).ravel() % len(sm)
        est.append(sm[idx].sum() / ct[idx].sum())
    return [round(float(np.percentile(est, q) * 100), 2) for q in (2.5, 97.5)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = collect()
    RL = rules()
    res = {"규칙 수": len(RL), "사건": int(len(d))}
    for gname, (lo, hi) in GROUPS.items():
        g = d[(d.top > lo) & (d.top <= hi)] if lo > 0 else d[d.top <= hi]
        a, r_ = g[g.date < SPLIT], g[g.date >= SPLIT]
        R_a = {nm: ret(a, ws) for nm, ws in RL}
        mean_a = {nm: v.mean() for nm, v in R_a.items()}
        order = sorted(mean_a, key=mean_a.get, reverse=True)
        best = order[0]
        ws = dict(RL)[best]
        base_a, base_r = ret(a, {}), ret(r_, {})
        rb_a, rb_r = ret(a, ws), ret(r_, ws)
        ci = boot(r_.date.to_numpy(), rb_r - base_r, rng)
        top5 = []
        for nm in order[1:5]:
            wsx = dict(RL)[nm]
            top5.append({"규칙": nm, "앞": stat(R_a[nm]), "최근": stat(ret(r_, wsx))})
        res[gname] = {"기준 앞": stat(base_a), "기준 최근": stat(base_r), "앞 최선": best, "최선 앞": stat(rb_a), "최선 최근": stat(rb_r),
                      "최근 차이 평균%": round(float((rb_r - base_r).mean() * 100), 2), "최근 차이 CI": ci,
                      "앞 차이 평균%": round(float((rb_a - base_a).mean() * 100), 2), "다음 후보": top5,
                      "익절 도달률 앞/최근": {f"+{LV[j]:.0%}": [round(float(a[f'tp{j}'].notna().mean()), 3), round(float(r_[f'tp{j}'].notna().mean()), 3)] for j in range(len(LV))}}
        if gname.startswith("합친"):
            tab = {}
            for nm, wsx in RL:
                if nm.startswith("1단"):
                    tab[nm] = {"앞": stat(ret(a, wsx)), "최근": stat(ret(r_, wsx))}
            res["1단 격자(합친 전체)"] = tab
        print(gname, json.dumps({k: res[gname][k] for k in ("기준 앞", "기준 최근", "앞 최선", "최선 앞", "최선 최근", "최근 차이 평균%", "최근 차이 CI", "앞 차이 평균%")}, ensure_ascii=False))
    (results_dir() / "scale_out.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
