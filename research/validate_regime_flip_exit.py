"""돌파 보유 중 장세가 상승장에서 바뀌면 청산선을 당기는가 — docs/검증/04_돌파.md 9.140 사전 등록 그대로.

  python research/validate_regime_flip_exit.py   → results/regime_flip_exit.json  (먼저 validate_sideways_breakout.py)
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
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
CAP = 120
VARS = ("V0", "V1", "V2", "V3")
NAME = {"V0": "현행 50일선", "V1": "20일선", "V2": "스윙 저점(10일 최저)", "V3": "즉시 청산"}


def run(o, h, l, c, ma50, ma20, up, e, stop0, v):
    """(수익, 보유일, 전환일 오프셋 or -1, 전환일 평가 수익). 하루 순서: 갭 손절 → 장중 손절 → 종가 청산."""
    s, flip, fret = stop0, -1, np.nan
    last = min(e + CAP, len(c)) - 1
    for j in range(e, last + 1):
        if j > e and o[j] <= s:
            return o[j] / o[e] - 1, j - e + 1, flip, fret
        if l[j] <= s:
            return s / o[e] - 1, j - e + 1, flip, fret
        if c[j] < ma50[j]:
            return c[j] / o[e] - 1, j - e + 1, flip, fret
        if flip < 0 and not up[j]:
            flip, fret = j - e, c[j] / o[e] - 1
            if v == "V3":
                return c[j] / o[e] - 1, j - e + 1, flip, fret
            if v == "V2":
                s = max(s, l[max(j - 9, 0): j + 1].min())
        if flip >= 0 and v == "V1" and c[j] < ma20[j]:
            return c[j] / o[e] - 1, j - e + 1, flip, fret
    return c[last] / o[e] - 1, last - e + 1, flip, fret


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6)).reset_index(drop=True)
    rows = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma50 = pd.Series(c).rolling(50).mean().to_numpy()
        ma20 = pd.Series(c).rolling(20).mean().to_numpy()
        rg = reg.reindex(b.index).ffill()
        up = (rg == "상승장").to_numpy()
        for x in g.entry_date:
            e = int(b.index.searchsorted(x))
            t = e - 1
            stop = c[t] - atr[t]
            if e >= len(c) or not o[e] > stop:
                continue
            sp = max(1 - stop / o[e], 0.01)
            row = {"code": code, "entry_date": x}
            for v in VARS:
                ret, hold, flip, fret = run(o, h, l, c, ma50, ma20, up, e, stop, v)
                row[f"R_{v}"], row[f"H_{v}"] = (ret - COST) / sp, hold
                if v == "V0":
                    row["flip"], row["fR"] = flip, (fret / sp if flip >= 0 else np.nan)
                    row["flip_reg"] = rg.iloc[e + flip] if flip >= 0 else ""
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "regime_flip_exit_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    f = d[d.flip >= 0].copy()
    cut = f.R_V0.quantile(0.99)
    res = {"사건": len(d), "전환 생긴 거래": len(f), "전환 비율": round(len(f) / len(d), 3),
           "전환일까지 보유일 중앙": float(f.flip.median()), "전환일 평가 R 중앙": round(float(f.fR.median()), 2),
           "전환 장세": f.flip_reg.value_counts().to_dict()}
    for v in VARS:
        R, H = d[f"R_{v}"], d[f"H_{v}"]
        row = {"전체 R 앞 / 최근": [round(float(per(d, OLD, SPLIT)[f'R_{v}'].mean()), 3), round(float(per(d, SPLIT, END)[f'R_{v}'].mean()), 3)],
               "전체 승률": round(float((R > 0).mean()), 3), "전체 배수": pf(R), "전체 평균 보유일": round(float(H.mean()), 1),
               "전환 거래 R 앞 / 최근": [round(float(per(f, OLD, SPLIT)[f'R_{v}'].mean()), 3), round(float(per(f, SPLIT, END)[f'R_{v}'].mean()), 3)],
               "전환 거래 승률": round(float((f[f'R_{v}'] > 0).mean()), 3), "전환 거래 배수": pf(f[f"R_{v}"])}
        if v != "V0":
            pair = f.assign(R=f[f"R_{v}"] - f.R_V0)
            oc, rc = level_ci(per(pair, OLD, SPLIT), rng), level_ci(per(pair, SPLIT, END), rng)
            h1, h2 = float(per(pair, SPLIT, HALF).R.mean()), float(per(pair, HALF, END).R.mean())
            t_ = pair[f.R_V0 <= cut]
            tr = [float(per(t_, OLD, SPLIT).R.mean()), float(per(t_, SPLIT, END).R.mean())]
            pos = min(oc[0], rc[0], h1, h2, *tr) > 0
            verdict = "검증됨" if pos and rc[1] > 0 else "약함" if pos else "아님"
            bins = {}
            for lab, lo, hi in (("< 0R", -99, 0), ("0–1R", 0, 1), ("≥ 1R", 1, 999)):
                q = pair[(pair.fR >= lo) & (pair.fR < hi)]
                bins[lab] = [len(q), round(float(per(q, OLD, SPLIT).R.mean()), 3), round(float(per(q, SPLIT, END).R.mean()), 3)]
            regs = {k: [len(q), round(float(q.R.mean()), 3)] for k, q in pair.groupby("flip_reg")}
            row.update({"V0 대비 앞 [CI]": [round(q, 3) for q in oc], "최근 [CI]": [round(q, 3) for q in rc],
                        "반쪽": [round(h1, 3), round(h2, 3)], "상위 1% 뺀 앞 / 최근": [round(q, 3) for q in tr],
                        "전환일 평가 R별 [건수, 앞, 최근]": bins, "전환 장세별 [건수, 차이]": regs, "판정": verdict})
        res[f"{v} {NAME[v]}"] = row
    (results_dir() / "regime_flip_exit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
