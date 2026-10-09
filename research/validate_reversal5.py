"""반전 · 수렴 패턴 5종 — 역헤드앤숄더 · 상승 삼각 · 삼중 바닥 · 하락 쐐기 · V자 반등 — docs/검증/02_패턴_레벨.md 9.122 사전 등록 그대로.

  python research/validate_reversal5.py   → results/reversal5.json  (비교용: validate_sideways_breakout.py · validate_fail_handle.py 먼저)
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
REGS = ("상승장", "횡보·전환", "하락장")
NAMES = ["1 역헤드앤숄더", "2 상승 삼각", "3 삼중 바닥", "4 하락 쐐기", "5 V자 반등"]


def slope(y: np.ndarray) -> float:
    return float(np.polyfit(np.arange(len(y), dtype=float), y, 1)[0])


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
        rs = RS[code].reindex(b.index).to_numpy()
        sh = np.array([i for i in range(PIV, n - PIV) if h[i] == h[i - PIV:i + PIV + 1].max()])
        sl = np.array([i for i in range(PIV, n - PIV) if l[i] == l[i - PIV:i + PIV + 1].min()])
        first = max(int(b.index.searchsorted(START)), 250)
        busy = [-1] * 5

        def trade(k, t, stop):
            e = t + 1
            if e >= n or not o[e] > stop or np.isnan(atr[t]) or np.isnan(ma50[t]):
                return
            ret, days = simulate(o, h, l, c, ma50, atr, e, stop, EXITS["E2 50일선"])
            busy[k] = e + days - 1
            rows.append({"code": code, "pattern": NAMES[k], "entry_date": b.index[e], "reg": reg.get(b.index[t], np.nan), "rs": rs[t],
                         "R": (ret - COST) / max(1 - stop / o[e], 0.01), "stop_pct": 1 - stop / o[e]})

        for t in range(first, n - 2):
            lows = sl[(sl >= t - 120) & (sl <= t - PIV)]
            # 1 역헤드앤숄더
            if t > busy[0] and len(lows) >= 3:
                i1, i2, i3 = lows[-3:]
                if i2 - i1 >= 5 and i3 - i2 >= 5:
                    L1, L2, L3 = l[i1], l[i2], l[i3]
                    pre = h[max(0, i1 - 120):i1 + 1].max()
                    if L2 < min(L1, L3) and L3 >= 0.97 * L1 and 1 - L2 / pre >= 0.20:
                        neck = max(h[i1:i2 + 1].max(), h[i2:i3 + 1].max())
                        if c[t] > neck >= c[t - 1] and not (c[i3:t] > neck).any():
                            trade(0, t, L3)
            # 2 상승 삼각
            if t > busy[1]:
                for W in (30, 45, 60):
                    hs = sh[(sh >= t - W) & (sh <= t - PIV)]
                    ls = sl[(sl >= t - W) & (sl <= t - PIV)]
                    if len(hs) < 2 or len(ls) < 3:
                        continue
                    top = h[hs].max()
                    if (h[hs] >= top * 0.985).sum() < 2:
                        continue
                    a, bb_, cc = ls[-3:]
                    if not (l[a] < l[bb_] < l[cc]) or 1 - l[a] / top < 0.15 or h[t - W:t].max() > top:
                        continue
                    if c[t] > top >= c[t - 1]:
                        trade(1, t, l[cc])
                        break
            # 3 삼중 바닥
            if t > busy[2]:
                lw = sl[(sl >= t - 90) & (sl <= t - PIV)]
                if len(lw) >= 3:
                    i1, i2, i3 = lw[-3:]
                    v = l[[i1, i2, i3]]
                    if i3 - i1 >= 20 and v.max() / v.min() - 1 <= 0.02:
                        pre = h[max(0, i1 - 60):i1 + 1].max()
                        dep = 1 - v.min() / pre
                        neck = h[i1:i3 + 1].max()
                        if 0.15 <= dep <= 0.35 and c[t] > neck >= c[t - 1] and not (c[i3:t] > neck).any():
                            trade(2, t, v.min())
            # 4 하락 쐐기
            if t > busy[3] and c[t] > o[t] and np.isfinite(atr[t]) and c[t] - o[t] >= 0.5 * atr[t]:
                for N in range(25, 51, 5):
                    hh, ll = h[t - N:t], l[t - N:t]
                    base = c[t - N]
                    sH, sL = slope(hh) / base, slope(ll) / base
                    if not (sH < 0 and sL < 0 and abs(sH) > abs(sL)):
                        continue
                    xh = np.arange(N, dtype=float)
                    ch = np.polyfit(xh, hh, 1)
                    upper = ch[0] * N + ch[1]
                    if c[t] > upper and c[t - 1] <= ch[0] * (N - 1) + ch[1]:
                        lw = sl[(sl >= t - N) & (sl <= t - PIV)]
                        stop = l[lw[-1]] if len(lw) else ll.min()
                        trade(3, t, stop)
                        break
            # 5 V자 반등
            if t > busy[4]:
                ip = t - 25 + int(np.argmax(h[t - 25:t - 7]))
                P = h[ip]
                seg = l[ip:t]
                ib = ip + int(np.argmin(seg))
                B = l[ib]
                if ib - ip <= 20 and 1 - B / P >= 0.20 and 5 <= t - ib <= 10:
                    sup = l[max(0, ip - 20):ip].min()
                    ok = c[t] >= B + 0.8 * (P - B) and c[t] > sup
                    prev_ok = any(c[k] >= B + 0.8 * (P - B) and c[k] > sup for k in range(ib + 5, t))
                    if ok and not prev_ok and np.isfinite(atr[t]):
                        trade(4, t, c[t] - atr[t])
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "reversal5_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    base_bo = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"])
    base_bo = base_bo[(base_bo.reg == "상승장") & (base_bo.rs >= 0.70)].assign(R=lambda z: z.R2)
    fh = pd.read_csv(results_dir() / "fail_handle_events.csv", parse_dates=["entry_date"]).assign(R=lambda z: z.R1)
    cur = {"상승장": base_bo, "횡보·전환": fh[fh.reg == "횡보·전환"], "하락장": fh[fh.reg == "하락장"]}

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
        cut = x.R.quantile(0.99) if len(x) else 0
        t_ = x[x.R <= cut]
        return {"건수 앞/최근": [len(o_), len(r2)], "앞 R [CI]": [round(q, 2) for q in oc], "최근 R [CI]": [round(q, 2) for q in rc],
                "반쪽": [round(h1, 2), round(h2, 2)], "승률": round(float((x.R > 0).mean()), 3) if len(x) else None,
                "R": round(float(x.R.mean()), 2) if len(x) else None, "수익 배수": pf(x.R) if len(x) else None,
                "손절 폭 중앙": f"{x.stop_pct.median():.1%}" if len(x) else None,
                "상위 1% 뺀 앞 / 최근": [round(float(per(t_, START, SPLIT).R.mean()), 2), round(float(per(t_, SPLIT, END).R.mean()), 2)] if len(x) else None,
                "판정": v_}

    res = {"사건": len(d), "현행 R(앞 / 최근)": {rg: [round(float(per(z, START, SPLIT).R.mean()), 2), round(float(per(z, SPLIT, END).R.mean()), 2)] for rg, z in cur.items()}}
    for nm in NAMES:
        x = d[d.pattern == nm]
        out = {}
        for rg in REGS:
            xr = x[x.reg == rg]
            lv = level(xr)
            cmp = {}
            for pn, lo, hi in (("앞", START, SPLIT), ("최근", SPLIT, END)):
                a = per(xr, lo, hi)
                cmp[pn] = [round(q, 2) for q in vr.diff_ci(a, per(cur[rg], lo, hi), rng)] if len(a) >= 30 else None
            lv["현행 대비 앞 / 최근 [CI]"] = cmp
            lv["추가 의미"] = bool(lv["판정"] != "아님" and lv["판정"] != "표본 부족" and cmp["앞"] and cmp["최근"] and cmp["앞"][0] > 0 and cmp["최근"][0] > 0)
            out[rg] = lv
        out["서술: RS ≥ 70(장세 무관)"] = level(x[x.rs >= 0.70])
        res[nm] = out
    (results_dir() / "reversal5.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(res["현행 R(앞 / 최근)"])
    for nm in NAMES:
        r = res[nm]
        print(nm, "|", " · ".join(f"{rg} {r[rg]['건수 앞/최근']} {r[rg]['앞 R [CI]'][0]}/{r[rg]['최근 R [CI]'][0]} 승{r[rg]['승률']} ×{r[rg]['수익 배수']} 손절{r[rg]['손절 폭 중앙']} {r[rg]['판정']} 현행대비{r[rg]['현행 대비 앞 / 최근 [CI]']}" for rg in REGS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
