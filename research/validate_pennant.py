"""바람개비(페넌트 · 삼각수렴) — 깃대 +30% 뒤 수렴 · 거래량 마름 · 상단 돌파 — docs/검증/02_패턴_레벨.md 9.110 사전 등록 그대로.

  python research/validate_pennant.py   → results/pennant.json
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
POLE_WIN, POLE_UP, K_MIN, K_MAX, TRIG_WIN, HOLD = 15, 0.30, 5, 15, 10, 20
REGS = ("상승장", "횡보·전환", "하락장")


def slope(y: np.ndarray) -> float:
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def swing(o, h, l, c, e, stop, tgt):
    """e일 시가 진입, 손절(장중) · 목표 · 최대 HOLD일."""
    entry = o[e]
    last = min(e + HOLD, len(c)) - 1
    for j in range(e, last + 1):
        if j > e and o[j] <= stop:
            return o[j] / entry - 1
        if j > e and o[j] >= tgt:
            return o[j] / entry - 1
        if l[j] <= stop:
            return stop / entry - 1
        if h[j] >= tgt:
            return tgt / entry - 1
    return c[last] / entry - 1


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
    rows, n_setup, n_fail = [], 0, 0
    for code, b in bars.items():
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(50).mean().to_numpy()
        rs = RS[code].reindex(b.index).to_numpy()
        lo15 = pd.Series(l).rolling(POLE_WIN).min().shift(1).to_numpy()
        first = max(int(b.index.searchsorted(START)), POLE_WIN + 2)
        busy = -1
        for p in range(first, n - K_MIN - 2):
            if p <= busy or not np.isfinite(lo15[p]) or h[p] / lo15[p] - 1 < POLE_UP:
                continue
            a = p - POLE_WIN + int(np.argmin(l[p - POLE_WIN:p]))
            L0, H = l[a], h[p]
            if h[p + 1:p + 1 + K_MIN].max(initial=0) > H:              # 고점 뒤 바로 더 오르면 아직 깃대 진행 중
                continue
            pole = slice(a, p + 1)
            tr_pole, vmax = np.nanmean(tr[pole]), v[pole].max()
            setup = None
            for t in range(p + K_MIN, min(p + K_MAX, n - 2) + 1):
                w = slice(p + 1, t + 1)
                if h[w].max() > H:
                    break
                kw = slice(max(p + 1, t - 9), t + 1)
                if (np.nanmean(tr[t - 4:t + 1]) <= 0.5 * tr_pole and slope(h[kw]) < 0 and slope(l[kw]) > 0
                        and l[w].min() >= L0 + 0.5 * (H - L0) and v[t - 4:t + 1].mean() <= 0.3 * vmax):
                    setup = t
                    break
            if setup is None:
                continue
            n_setup += 1
            w = slice(p + 1, setup + 1)
            top, bot = h[w].max(), l[w].min()
            trig = None
            for s in range(setup + 1, min(setup + TRIG_WIN, n - 2) + 1):
                if c[s] < bot:
                    break
                if c[s] > top:
                    trig = s
                    break
            if trig is None:
                n_fail += 1
                busy = setup + TRIG_WIN
                continue
            e = trig + 1
            if not o[e] > bot:
                continue
            sp = 1 - bot / o[e]
            ret = swing(o, h, l, c, e, bot, o[e] + (H - L0))
            stop2 = c[trig] - atr[trig]
            ret2, _ = simulate(o, h, l, c, ma, atr, e, stop2, EXITS["E2 50일선"]) if o[e] > stop2 else (np.nan, 0)
            rows.append({"code": code, "entry_date": b.index[e], "reg": reg.get(b.index[trig], np.nan), "rs": rs[trig],
                         "R": (ret - COST) / max(sp, 0.01), "R50": (ret2 - COST) / max(1 - stop2 / o[e], 0.01) if np.isfinite(ret2) else np.nan,
                         "stop_pct": sp, "pole": H / L0 - 1})
            busy = e + HOLD
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "pennant_events.csv", index=False)

    def level(x: pd.DataFrame) -> dict:
        x = x.dropna(subset=["R"])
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
                "수익 배수": pf(x.R), "판정": v_}

    res = {"셋업 완성": n_setup, "패턴 실패(아래 이탈 · 10일 안 미돌파)": n_fail, "매수": len(d),
           "손절 폭 중앙값": f"{d.stop_pct.median():.1%}", "깃대 중앙값": f"{d.pole.median():.0%}"}
    for rg in REGS:
        x = d[d.reg == rg]
        res[rg] = {"주: 깃대 높이 목표 · 20일": level(x), "서술: RS ≥ 70": level(x[x.rs >= 0.70]),
                   "서술: 현행 돌파 청산(50일선)": level(x.assign(R=x.R50))}
    (results_dir() / "pennant.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
