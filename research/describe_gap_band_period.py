"""9.185 이격 8–15% 밴드 진입(60일선 이탈) 최근1 약세 분해 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/describe_gap_band_period.py   → results/gap_band_period.json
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

from universe_all import validation_codes
from validate_combined_account import HALF
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_gap_strategy import events_for
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

TARGET, CTRL = "E3 밴드 8–15%", "대조 무작위"
BLOCK, NB = 12, 2000


def st(x):
    n = x.net
    pos, neg = n[n > 0].sum(), -n[n < 0].sum()
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "평균%": round(float(n.mean() * 100), 2), "승률": round(float((n > 0).mean()), 3), "수익 배수": round(float(pos / neg), 2) if neg > 0 else None}


def diff_ci(a, c, rng):
    def wk(x):
        w = (x.entry_date.dt.to_period("W")).astype(str)
        return x.groupby(w).net.agg(["sum", "count"])
    s = wk(a).join(wk(c), how="outer", lsuffix="_a", rsuffix="_c").fillna(0).sort_index()
    A = s.to_numpy()
    nb = int(np.ceil(len(A) / BLOCK))
    est = []
    for _ in range(NB):
        st_ = rng.integers(0, len(A), nb)
        idx = ((st_[:, None] + np.arange(BLOCK)[None, :]) % len(A)).ravel()
        t = A[idx].sum(0)
        if t[1] == 0 or t[3] == 0:
            continue
        est.append(t[0] / t[1] - t[2] / t[3])
    return [round(float(np.percentile(est, q) * 100), 2) for q in (2.5, 97.5)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        events_for(code, clean(b), rng, rows)
    ev = pd.DataFrame(rows, columns=["strat", "exit", "code", "entry_date", "hold", "net", "sp", "g"])
    ev = ev[(ev.exit == 60) & ev.strat.isin([TARGET, CTRL])].copy()
    ev["entry_date"] = pd.to_datetime(ev.entry_date)
    ev["reg"] = regime().shift(1).reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    ev["per"] = np.where(ev.entry_date < SPLIT, "앞", np.where(ev.entry_date < HALF, "최근1", "최근2"))
    ev["yr"] = ev.entry_date.dt.year
    t, c = ev[ev.strat == TARGET], ev[ev.strat == CTRL]
    res = {"건수": {"대상": len(t), "대조": len(c)}, "연도": {}, "시기×장세": {}, "장세 비중": {}, "동시 신호 3분위": {}}
    for y in sorted(ev.yr.unique()):
        a, b = t[t.yr == y], c[c.yr == y]
        res["연도"][int(y)] = {"대상": st(a), "대조": st(b), "차이%": round(float(a.net.mean() - b.net.mean()) * 100, 2) if len(a) and len(b) else None}
    for per in ("앞", "최근1", "최근2"):
        res["장세 비중"][per] = (t[t.per == per].reg.value_counts(normalize=True).round(3)).to_dict()
        for rg in ("상승장", "횡보·전환", "하락장"):
            a, b = t[(t.per == per) & (t.reg == rg)], c[(c.per == per) & (c.reg == rg)]
            cell = {"대상": st(a), "대조": st(b)}
            if len(a) >= 30 and len(b) >= 30:
                cell["차이%"] = round(float(a.net.mean() - b.net.mean()) * 100, 2)
                cell["차이 CI"] = diff_ci(a, b, rng)
            else:
                cell["판정"] = "표본 부족"
            res["시기×장세"][f"{per}|{rg}"] = cell
    cnt = t.groupby("entry_date").size()
    t = t.assign(k=t.entry_date.map(cnt))
    q = t[t.per == "앞"].k.quantile([1 / 3, 2 / 3]).to_numpy()
    res["동시 신호 3분위 경계(앞 기준)"] = [float(v) for v in q]
    t["tier"] = np.where(t.k <= q[0], "하", np.where(t.k <= q[1], "중", "상"))
    for per in ("앞", "최근1", "최근2"):
        for tier in ("하", "중", "상"):
            res["동시 신호 3분위"][f"{per}|{tier}"] = st(t[(t.per == per) & (t.tier == tier)])
    (results_dir() / "gap_band_period.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res["시기×장세"], ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
