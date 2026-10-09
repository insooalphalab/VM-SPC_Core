"""흔들기 3종 — VCP · 언더컷 앤 랠리 · 20일선 흔들기 후 재탈환(확장 DOE) — docs/검증/04_돌파.md 9.118 사전 등록 그대로.

  python research/validate_shakeout3.py   → results/shakeout3.json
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

import validate_rebreakout as vr
from build_winrate_table import pf
from reclassify_recent import level_ci
from universe_all import validation_codes
from validate_breakout_exits import EXITS, simulate
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
START, SPLIT, HALF, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
PIV = 3
VCP_VAR = list(itertools.product((40, 60, 80), (0.06, 0.08, 0.10)))
UR_VAR = list(itertools.product(((0.005, 0.02), (0.01, 0.03), (0.01, 0.05)), ((5, 20), (5, 30), (10, 40))))
MA_VAR = list(itertools.product((20, 50), (0.01, 0.02, 0.03)))
BASE = {"VCP": (60, 0.08), "U&R": ((0.01, 0.03), (5, 30)), "MA": (20, 0.02)}


def run_trade(o, h, l, c, ma50, atr, t, stop):
    e = t + 1
    if e >= len(c) or not o[e] > stop:
        return None
    ret, days = simulate(o, h, l, c, ma50, atr, e, stop, EXITS["E2 50일선"])
    return (ret - COST) / max(1 - stop / o[e], 0.01), days, 1 - stop / o[e]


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
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma50 = pd.Series(c).rolling(50).mean().to_numpy()
        mas = {20: pd.Series(c).rolling(20).mean().to_numpy(), 50: ma50}
        ma50_up = ma50 > np.r_[[np.nan] * 10, ma50[:-10]]
        rs = RS[code].reindex(b.index).to_numpy()
        first = max(int(b.index.searchsorted(START)), 130)
        # 스윙 고점/저점(앞뒤 3일) — 확정은 3일 뒤라 t 시점엔 i ≤ t − 3만 사용
        sh = np.array([i for i in range(PIV, n - PIV) if h[i] == h[i - PIV:i + PIV + 1].max()])
        sl = np.array([i for i in range(PIV, n - PIV) if l[i] == l[i - PIV:i + PIV + 1].min()])

        def add(pat, var, t, stop):
            tr_ = run_trade(o, h, l, c, ma50, atr, t, stop)
            if tr_ is None:
                return None
            R, days, sp = tr_
            rows.append({"code": code, "pattern": pat, "var": str(var), "entry_date": b.index[t + 1], "reg": reg.get(b.index[t], np.nan),
                         "rs": rs[t], "R": R, "stop_pct": sp})
            return t + 1 + days

        # ① VCP
        for var in VCP_VAR:
            W, X = var
            busy = -1
            for t in range(first, n - 2):
                if t <= busy or np.isnan(atr[t]) or np.isnan(ma50[t]):
                    continue
                hs = sh[(sh >= t - W) & (sh <= t - PIV)]
                if len(hs) < 2:
                    continue
                depths, ok = [], True
                for k, i in enumerate(hs):
                    j = hs[k + 1] if k + 1 < len(hs) else t
                    depths.append(1 - l[i:j].min() / h[i])
                ds = depths[-4:] if len(depths) >= 2 else depths
                if len(ds) < 2 or ds[0] < 0.10 or ds[-1] > X or not all(ds[k] > ds[k + 1] for k in range(len(ds) - 1)):
                    continue
                piv = h[hs[-1]]
                if not (c[t] > piv >= c[t - 1]):
                    continue
                nb = add("① VCP", var, t, c[t] - atr[t])
                if nb:
                    busy = nb
        # ② 언더컷 앤 랠리
        for var in UR_VAR:
            (u0, u1), (a0, a1) = var
            busy = -1
            for t in range(first, n - 2):
                if t <= busy or not (c[t] > ma50[t] and ma50_up[t]):
                    continue
                cand = sl[(sl >= t - a1) & (sl <= t - a0)]
                if not len(cand):
                    continue
                Lp_i = cand[-1]
                Lp = l[Lp_i]
                if not (c[t] > Lp and c[t - 1] <= Lp * 1.0 or l[t] < Lp):
                    pass
                # 언더컷 구간: 직전 1–3일(그날 포함) 안 저가가 Lp를 u0–u1 만큼 깸, 종가 재탈환은 오늘이 처음
                for k in (1, 2, 3):
                    w = slice(t - k + 1, t + 1)
                    low = l[w].min()
                    if not (Lp * (1 - u1) <= low <= Lp * (1 - u0)):
                        continue
                    if c[t] > Lp and (c[t - k + 1:t] <= Lp).all() and (k == 1 or c[t - k + 1] <= Lp) and Lp_i < t - k + 1:
                        nb = add("② 언더컷 앤 랠리", var, t, low)
                        if nb:
                            busy = nb
                        break
        # ③ 이평선 흔들기
        for var in MA_VAR:
            m, up = var
            ma = mas[m]
            busy = -1
            for t in range(first, n - 2):
                if t <= busy or reg.get(b.index[t]) != "상승장" or not (rs[t] >= 0.70) or not np.isfinite(ma[t]):
                    continue
                if not (c[t] > ma[t] and (o[t] > c[t - 1] or c[t] / c[t - 1] - 1 >= up)):
                    continue
                # 직전 1–3일 연속 종가 < 이평, 그 전날은 이평 위, 재탈환까지 3일 안
                below = 0
                k = t - 1
                while k >= 0 and c[k] < ma[k] and below < 4:
                    below += 1
                    k -= 1
                if not (1 <= below <= 3) or not (c[k] > ma[k]):
                    continue
                nb = add("③ 이평선 흔들기", var, t, l[t - below:t + 1].min())
                if nb:
                    busy = nb
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "shakeout3_events.csv", index=False)
    base = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"])
    base = base[(base.reg == "상승장") & (base.rs >= 0.70)].assign(R=lambda z: z.R2)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]

    def level(x: pd.DataFrame) -> dict:
        o_, r2 = per(x, START, SPLIT), per(x, SPLIT, END)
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
                "R": round(float(x.R.mean()), 2) if len(x) else None, "수익 배수": pf(x.R) if len(x) else None,
                "손절 폭 중앙": f"{x.stop_pct.median():.1%}" if len(x) else None, "판정": v_}

    res = {"사건": len(d), "현행 RS ≥ 70 박스 돌파 R": round(float(base.R.mean()), 2)}
    for pat, key, vars_ in (("① VCP", "VCP", VCP_VAR), ("② 언더컷 앤 랠리", "U&R", UR_VAR), ("③ 이평선 흔들기", "MA", MA_VAR)):
        x = d[d.pattern == pat]
        xb = x[x["var"] == str(BASE[key])]
        main = xb[xb.reg == "상승장"]
        out = {"주(상승장, 기본 정의)": level(main), "서술: 상승장 RS ≥ 70": level(main[main.rs >= 0.70]),
               "서술: 횡보·전환": level(xb[xb.reg == "횡보·전환"]), "서술: 하락장": level(xb[xb.reg == "하락장"])}
        both_pos = 0
        for v in vars_:
            xv = x[(x["var"] == str(v)) & (x.reg == "상승장")]
            both_pos += int(per(xv, START, SPLIT).R.mean() > 0 and per(xv, SPLIT, END).R.mean() > 0)
        cut = main.R.quantile(0.99)
        mt = main[main.R <= cut]
        cmp = {}
        for pn, lo, hi in (("앞", START, SPLIT), ("최근", SPLIT, END)):
            a, bb = per(main, lo, hi), per(base, lo, hi)
            cmp[pn] = [round(q, 2) for q in vr.diff_ci(a, bb, rng)] if len(a) >= 30 else None
        out["변형 중 두 기간 플러스"] = f"{both_pos}/{len(vars_)}"
        out["상위 1% 뺀 R 앞 / 최근"] = [round(float(per(mt, START, SPLIT).R.mean()), 2), round(float(per(mt, SPLIT, END).R.mean()), 2)]
        out["현행 돌파 대비 앞 / 최근 [CI]"] = cmp
        out["화면 반영 후보"] = bool(out["주(상승장, 기본 정의)"]["판정"] != "아님" and both_pos / len(vars_) >= 0.8
                                 and min(out["상위 1% 뺀 R 앞 / 최근"]) > 0 and cmp["앞"] and cmp["최근"] and cmp["앞"][0] >= 0 and cmp["최근"][0] >= 0)
        res[pat] = out
    (results_dir() / "shakeout3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
