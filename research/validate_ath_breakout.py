"""사상(상장 이후) 최고가 첫 돌파 — 전 종목 · 장세별 — docs/검증/04_돌파.md 9.112 사전 등록 그대로.

  python research/validate_ath_breakout.py   → results/ath_breakout.json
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

from build_winrate_table import pf
from reclassify_recent import level_ci
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
START, SPLIT, HALF, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
LIST_FROM, MIN_HIST, REST = pd.Timestamp("2016-02-01"), 250, 20
REGS = ("횡보·전환", "상승장", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    idx = load_bars(LONG_HISTORY, "069500")
    bars = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= MIN_HIST + 50:
            bars[code] = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    rows = []
    for code, b in bars.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(c)
        ipo = b.index[0] >= LIST_FROM
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(50).mean().to_numpy()
        rs = RS[code].reindex(b.index).to_numpy()
        io = idx["open"].reindex(b.index).to_numpy(float)
        ic = idx["close"].reindex(b.index).to_numpy(float)
        run = np.maximum.accumulate(h)
        prev = np.r_[np.nan, run[:-1]]                           # 전날까지 최고가
        last_new = np.zeros(n, int)                              # 최고가가 생긴 날
        for i in range(1, n):
            last_new[i] = i if h[i] >= run[i - 1] else last_new[i - 1]
        t = max(MIN_HIST, int(b.index.searchsorted(START)))
        while t < n - 2:
            if not (c[t] > prev[t] and c[t - 1] <= prev[t - 1]) or np.isnan(atr[t]) or np.isnan(ma[t]):
                t += 1
                continue
            rest = t - last_new[t - 1]
            if rest < REST:
                t += 1
                continue
            e, stop = t + 1, c[t] - atr[t]
            if not o[e] > stop:
                t += 1
                continue
            ret, days = simulate(o, h, l, c, ma, atr, e, stop, EXITS["E2 50일선"])
            row = {"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan), "ipo": ipo, "rs": rs[t], "rest": rest,
                   "R": (ret - COST) / max(1 - stop / o[e], 0.01)}
            for k in (20, 60):
                j = e + k - 1
                row[f"x{k}"] = ((c[j] / o[e] - 1) - (ic[j] / io[e] - 1)) * 100 if j < n and np.isfinite(ic[j]) else np.nan
            rows.append(row)
            t = e + days
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "ath_breakout_events.csv", index=False)

    def level(x: pd.DataFrame) -> dict:
        per = lambda lo, hi: x[(x.entry_date >= lo) & (x.entry_date < hi)]
        o_, r2 = per(START, SPLIT), per(SPLIT, END)
        oc = level_ci(o_, rng) if len(o_) >= 30 else (np.nan,) * 3
        rc = level_ci(r2, rng) if len(r2) >= 30 else (np.nan,) * 3
        h1, h2 = float(per(SPLIT, HALF).R.mean()), float(per(HALF, END).R.mean())
        if len(o_) < 30 or len(r2) < 30:
            v_ = "표본 부족"
        elif rc[0] >= 0.20 and rc[1] > 0:
            v_ = "검증됨" if oc[0] >= 0.20 and oc[1] > 0 else ("최근경향" if min(h1, h2) >= 0.10 else "아님")
        else:
            v_ = "아님"
        return {"건수 앞/최근": [len(o_), len(r2)], "앞 R [CI]": [round(q, 2) for q in oc], "최근 R [CI]": [round(q, 2) for q in rc],
                "반쪽": [round(h1, 2), round(h2, 2)], "승률": round(float((x.R > 0).mean()), 3), "R": round(float(x.R.mean()), 2),
                "수익 배수": pf(x.R), "20 · 60일 지수 대비 %": [round(float(x.x20.mean()), 1), round(float(x.x60.mean()), 1)], "판정": v_}

    res = {"신호": len(d), "종목": int(d.code.nunique())}
    for rg in REGS:
        x = d[d.reg == rg]
        res[rg] = {"전 종목": level(x), "2016 이후 상장": level(x[x.ipo]), "그 전 상장": level(x[~x.ipo]), "RS ≥ 70": level(x[x.rs >= 0.70]),
                   "쉰 기간 20–60일": level(x[x.rest < 60]), "쉰 기간 60일 이상": level(x[x.rest >= 60])}
    (results_dir() / "ath_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for rg in REGS:
        for k, v in res[rg].items():
            print(rg, k, json.dumps(v, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
