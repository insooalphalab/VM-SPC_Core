"""상장 후 원형 바닥 → 상장 이후 고점 장악(IPO 베이스 돌파) — docs/검증/04_돌파.md 9.111 사전 등록 그대로.

  python research/validate_ipo_base.py   → results/ipo_base.json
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
LIST_FROM, SPLIT, HALF, END = pd.Timestamp("2016-02-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
DROP, BASE_MIN, TOUCH, BRK_WIN, VOLX = 0.65, 120, 0.95, 60, 1.5
REGS = ("상승장", "횡보·전환", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    idx = load_bars(LONG_HISTORY, "069500")
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 200 or b.index[0] < LIST_FROM:
            continue
        b = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma50 = pd.Series(c).rolling(50).mean().to_numpy()
        ma100 = pd.Series(c).rolling(100, min_periods=60).mean().to_numpy()
        ma20 = pd.Series(c).rolling(20).mean().to_numpy()
        va50 = pd.Series(v).rolling(50, min_periods=20).mean().shift(1).to_numpy()
        io = idx["open"].reindex(b.index).to_numpy(float)
        ic = idx["close"].reindex(b.index).to_numpy(float)
        # 비교: ⓐ(그날까지 최고가) 첫 종가 돌파 전체 — 처음 20일(상장 직후)은 제외
        run_hi = np.maximum.accumulate(h)
        prev_hi = np.r_[np.nan, run_hi[:-1]]
        for t in range(20, n - 2):
            if c[t] > prev_hi[t] and c[t - 1] <= prev_hi[t - 1] and not np.isnan(atr[t]):
                pass
        t = 20
        while t < n - 2:
            a_hi = prev_hi[t]
            if not (c[t] > a_hi and c[t - 1] <= prev_hi[t - 1]) or np.isnan(atr[t]) or np.isnan(ma50[t]):
                t += 1
                continue
            # 이 돌파가 IPO 베이스 조건을 갖췄는지
            ia = int(np.argmax(h[:t]))                       # ⓐ가 생긴 날
            low_after = l[ia:t].min() if t > ia else np.inf
            base = low_after <= DROP * a_hi
            touch = None
            if base:
                bottom = ia + int(np.argmin(l[ia:t]))
                for x in range(bottom + 1, t):
                    if h[x] >= TOUCH * a_hi:
                        touch = x
                        break
            ok = False
            if touch is not None and touch - ia >= BASE_MIN and t - touch <= BRK_WIN and t - touch >= 2:
                pull = slice(touch + 1, t)
                sup = bool((c[pull] > ma100[pull]).all()) if np.isfinite(ma100[pull]).all() else False
                vol_down = v[pull].mean() < v[max(0, touch - 20):touch].mean()
                vol_up = v[t] >= VOLX * va50[t]
                ok = sup and vol_down and vol_up
                sup20 = bool((c[pull] > ma20[pull]).all())
            else:
                sup20 = False
            e = t + 1
            stop = c[t] - atr[t]
            if o[e] > stop:
                ret, days = simulate(o, h, l, c, ma50, atr, e, stop, EXITS["E2 50일선"])
                row = {"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan), "ipo_base": ok, "sup20": ok and sup20,
                       "R": (ret - COST) / max(1 - stop / o[e], 0.01)}
                for k in (20, 60):
                    j = e + k - 1
                    row[f"x{k}"] = ((c[j] / o[e] - 1) - (ic[j] / io[e] - 1)) * 100 if j < n and np.isfinite(ic[j]) else np.nan
                rows.append(row)
                t = e + days
            else:
                t += 1
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "ipo_base_events.csv", index=False)

    def level(x: pd.DataFrame) -> dict:
        per = lambda lo, hi: x[(x.entry_date >= lo) & (x.entry_date < hi)]
        o_, r_ = per(pd.Timestamp("2000-01-01"), SPLIT), per(SPLIT, END)
        oc = level_ci(o_, rng) if len(o_) >= 30 else (np.nan,) * 3
        rc = level_ci(r_, rng) if len(r_) >= 30 else (np.nan,) * 3
        h1, h2 = float(per(SPLIT, HALF).R.mean()), float(per(HALF, END).R.mean())
        if len(o_) < 30 or len(r_) < 30:
            v_ = "표본 부족"
        elif rc[0] >= 0.20 and rc[1] > 0:
            v_ = "검증됨" if oc[0] >= 0.20 and oc[1] > 0 else ("최근경향" if min(h1, h2) >= 0.10 else "아님")
        else:
            v_ = "아님"
        return {"건수 앞/최근": [len(o_), len(r_)], "앞 R [CI]": [round(q, 2) for q in oc], "최근 R [CI]": [round(q, 2) for q in rc],
                "반쪽": [round(h1, 2), round(h2, 2)], "승률": round(float((x.R > 0).mean()), 3), "R": round(float(x.R.mean()), 2),
                "수익 배수": pf(x.R), "20 · 60일 지수 대비 %": [round(float(x.x20.mean()), 1), round(float(x.x60.mean()), 1)], "판정": v_}

    res = {"종목": int(d.code.nunique()), "주: IPO 베이스 돌파(①–⑦)": level(d[d.ipo_base]),
           "서술: 20일선 지지까지": level(d[d.sup20]), "비교: 상장 이후 고점 첫 돌파 전체": level(d),
           "비교: 조건 없는 나머지": level(d[~d.ipo_base])}
    res["장세별(서술)"] = {rg: {"IPO 베이스": level(d[d.ipo_base & (d.reg == rg)]), "고점 돌파 전체": level(d[d.reg == rg])} for rg in REGS}
    (results_dir() / "ipo_base.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
