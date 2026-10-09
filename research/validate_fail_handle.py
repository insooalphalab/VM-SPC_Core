"""가짜 이탈 뒤 손잡이 — 더 얕은 두 번째 눌림 뒤 고점 돌파(2차 진입) — docs/검증/03_가짜이탈.md 9.120 사전 등록 그대로.

  python research/validate_fail_handle.py   → results/fail_handle.json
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
from reclassify_recent import level_ci
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from validate_fail_refined import sim as sim20
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

START, SPLIT, HALF, END, OLD = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
REGS = ("횡보·전환", "하락장", "상승장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    idx = load_bars(LONG_HISTORY, "069500")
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
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma50 = pd.Series(c).rolling(50).mean().to_numpy()
        io = idx["open"].reindex(b.index).to_numpy(float)
        ic = idx["close"].reindex(b.index).to_numpy(float)
        bb = max(int(b.index.searchsorted(START)), BOX + 1)
        while bb < n - 30:
            if not np.isfinite(L[bb]) or not (c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
                bb += 1
                continue
            Lb, Hb = L[bb], H[bb]
            r = next((k for k in range(bb + 1, min(bb + 4, n - 1)) if c[k] > Lb), None)
            if r is None:
                bb += 1
                continue
            stop1 = l[bb:r + 1].min()
            d1 = 1 - stop1 / Lb
            e1 = r + 1
            if d1 < 0.035 or not stop1 < o[e1] < Hb:
                bb = r + 1
                continue
            R1 = (sim20(o, h, l, c, e1, stop1, Hb) - vb.COST) / max(1 - stop1 / o[e1], 0.01)
            row = {"code": code, "entry_date": b.index[e1], "reg": reg.get(b.index[bb], np.nan), "d1": d1, "R1": R1, "handle": False}
            # 손잡이 찾기: r 뒤 5–25일
            P, pi, L2, s = h[r], r, np.inf, None
            for k in range(r + 1, min(r + 26, n - 2)):
                if h[k] > P and L2 == np.inf:
                    P, pi = h[k], k
                    continue
                if L2 == np.inf or l[k] < L2:
                    if h[k] <= P:
                        L2 = min(L2, l[k])
                if L2 < np.inf and c[k] > P and k - r >= 5:
                    d2 = 1 - L2 / P
                    if L2 > stop1 and 0.02 <= d2 <= d1 / 2:
                        s = k
                    break
                if L2 < np.inf and (L2 <= stop1 or 1 - L2 / P > d1 / 2):
                    break
            if s is not None and o[s + 1] > L2 and np.isfinite(atr[s]) and np.isfinite(ma50[s]):
                e2 = s + 1
                ret2, _ = simulate(o, h, l, c, ma50, atr, e2, L2, EXITS["E2 50일선"])
                row.update(handle=True, R2=(ret2 - vb.COST) / max(1 - L2 / o[e2], 0.01), stop2=1 - L2 / o[e2], d2=1 - L2 / P)
                for kk in (20, 60):
                    j = e2 + kk - 1
                    row[f"x{kk}"] = ((c[j] / o[e2] - 1) - (ic[j] / io[e2] - 1)) * 100 if j < n and np.isfinite(ic[j]) else np.nan
            rows.append(row)
            bb = r + 1
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "fail_handle_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]

    def level(x: pd.DataFrame) -> dict:
        o_, r2 = per(x, OLD, SPLIT), per(x, SPLIT, END)
        oc = level_ci(o_, rng) if len(o_) >= 30 else (np.nan,) * 3
        rc = level_ci(r2, rng) if len(r2) >= 30 else (np.nan,) * 3
        h1, h2 = float(per(x, SPLIT, HALF).R.mean()), float(per(x, HALF, END).R.mean())
        if len(o_) < 30 or len(r2) < 30:
            v_ = "표본 부족"
        elif rc[0] >= 0.20 and rc[1] > 0:
            v_ = "검증됨" if oc[0] >= 0.20 and oc[1] > 0 else ("최근경향" if min(h1, h2) >= 0.10 else "아님")
        else:
            v_ = "아님"
        return {"건수 앞/최근": [len(o_), len(r2)], "앞 R [CI]": [round(q, 2) for q in oc], "최근 R [CI]": [round(q, 2) for q in rc],
                "반쪽": [round(h1, 2), round(h2, 2)], "승률": round(float((x.R > 0).mean()), 3) if len(x) else None,
                "R": round(float(x.R.mean()), 2) if len(x) else None, "수익 배수": pf(x.R) if len(x) else None, "판정": v_}

    res = {"가짜 이탈 사건": len(d), "손잡이 생긴 비율": round(float(d.handle.mean()), 3)}
    for rg in REGS:
        x = d[d.reg == rg]
        hx = x[x.handle].assign(R=lambda z: z.R2)
        pair = x[x.handle].assign(R=lambda z: z.R2 - z.R1)
        po, pr = level_ci(per(pair, OLD, SPLIT), rng) if len(per(pair, OLD, SPLIT)) >= 30 else (np.nan,) * 3, \
            level_ci(per(pair, SPLIT, END), rng) if len(per(pair, SPLIT, END)) >= 30 else (np.nan,) * 3
        lv = level(hx)
        res[rg] = {"2차 진입(손잡이 돌파)": lv, "현행 1차 진입 전체": level(x.assign(R=x.R1)),
                   "같은 사건 1차 진입": level(x[x.handle].assign(R=lambda z: z.R1)),
                   "짝 차이(2차 − 1차) 앞 / 최근 [CI]": [[round(q, 2) for q in po], [round(q, 2) for q in pr]],
                   "2차 진입 후보": bool(lv["판정"] != "아님" and po[0] >= 0.15 and pr[0] >= 0.15),
                   "서술: 손잡이 안 생긴 사건의 1차 R": level(x[~x.handle].assign(R=lambda z: z.R1)),
                   "서술: 손절 폭 중앙 · 20 · 60일 지수 대비 %": [f"{hx.stop2.median():.1%}" if len(hx) else None,
                                                     round(float(hx.x20.mean()), 1) if len(hx) else None, round(float(hx.x60.mean()), 1) if len(hx) else None],
                   "서술: 첫 이탈 깊이 3.5–6% / ≥ 6%": [level(hx[hx.d1 < 0.06]), level(hx[hx.d1 >= 0.06])]}
    (results_dir() / "fail_handle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
