"""9.223 이격 최대 → 50일선까지 시간, 이격 기준 매도가 시간을 버는가(기회비용) — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_gap_time.py   → results/gap_time.json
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

from box_rules import BOX
from rejudge_top_rules import judge
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, MAXH = 20, 120
REGS = ("상승장", "횡보·전환", "하락장")
TRIG = [("50일선", x) for x in (0.15, 0.20, 0.25, 0.30, 0.40)] + [("20일선", x) for x in (0.08, 0.10, 0.15, 0.20)]
PEAK_BINS = ["<15%", "15–25%", "25–40%", "≥40%"]


def collect(reg):
    ev, tr = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c = (b[k].to_numpy(float) for k in ("open", "high", "close"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        ma20 = b["close"].rolling(20).mean().to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 122):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            last, e = t, t + 1
            jb = next((k for k in range(e, e + MAXH) if c[k] < ma50[k]), None)
            j = jb if jb is not None else e + MAXH - 1
            px = o[j + 1]
            g50 = c[e:j + 1] / ma50[e:j + 1] - 1
            p = e + int(np.argmax(g50))
            ev.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "ret": px / o[e] - 1, "days": j + 1 - e,
                       "peak_gap": float(g50.max()), "to_peak": p - e, "peak_to_ma50": (j - p) if jb is not None else np.nan, "censored": jb is None})
            for nm, x in TRIG:
                g = c[e:j] / (ma50 if nm == "50일선" else ma20)[e:j] - 1
                hit = np.flatnonzero(g >= x)
                if not len(hit):
                    continue
                k = e + int(hit[0])
                tr.append({"code": code, "entry_date": idx[k + 1], "reg": reg.get(idx[k]), "trig": f"{nm} {x:.0%}",
                           "rem_ret": px / o[k + 1] - 1, "rem_days": j - k, "k_day": k - e})
    return pd.DataFrame(ev), pd.DataFrame(tr)


def per(x: pd.DataFrame):
    return (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
            ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF]))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev, tr = collect(regime())
    ev["pb"] = np.searchsorted([0.15, 0.25, 0.40], ev.peak_gap, side="right")
    print("사건", len(ev), "트리거", len(tr), flush=True)
    rate = {rg: {pn: float(d.ret.mean() / d.days.mean()) for pn, d in per(ev[ev.reg == rg])} for rg in REGS}
    q = lambda s: [round(float(v), 1) for v in s.quantile([0.25, 0.5, 0.75])] if len(s.dropna()) else None
    res = {"사건": int(len(ev)), "기준 일일 수익률(%/일)": {rg: {k: round(v * 100, 3) for k, v in d.items()} for rg, d in rate.items()},
           "기준 보유 평균일": {rg: {pn: round(float(d.days.mean()), 1) for pn, d in per(ev[ev.reg == rg])} for rg in REGS}, "① 시간": {}, "② 트리거": {}}
    for rg in REGS:
        x = ev[ev.reg == rg]
        res["① 시간"][rg] = {nm: {pn: {"n": int(len(d)), "진입 → 최대 이격 일수(25 · 50 · 75)": q(d.to_peak),
                                        "최대 이격 → 50일선 이탈 일수(25 · 50 · 75)": q(d.peak_to_ma50), "120일 안 안 깨짐": round(float(d.censored.mean()), 3)}
                                   for pn, d in per(x[x.pb == i])[:2]} for i, nm in enumerate(PEAK_BINS)}
        res["① 시간"][rg]["전체"] = {pn: {"n": int(len(d)), "최대 이격 중앙%": round(float(d.peak_gap.median() * 100), 1),
                                         "진입 → 최대 이격 일수(25 · 50 · 75)": q(d.to_peak), "최대 이격 → 50일선 이탈 일수(25 · 50 · 75)": q(d.peak_to_ma50),
                                         "120일 안 안 깨짐": round(float(d.censored.mean()), 3)} for pn, d in per(x)[:2]}
        res["② 트리거"][rg] = {}
        for nm, xv in TRIG:
            tn = f"{nm} {xv:.0%}"
            y = tr[(tr.reg == rg) & (tr.trig == tn)].copy()
            y["rate"] = np.where(y.entry_date < SPLIT, rate[rg]["앞"], rate[rg]["최근"])
            y["opp"] = y.rem_days * y.rate - y.rem_ret
            st = {pn: ({"n": int(len(d)), "트리거일(진입 후) 중앙": float(d.k_day.median()), "남은 보유일 중앙": float(d.rem_days.median()),
                        "남은 수익 평균%": round(float(d.rem_ret.mean() * 100), 2), "남은 수익 중앙%": round(float(d.rem_ret.median() * 100), 2),
                        "남은 수익 ÷ 남은 일(%/일)": round(float(d.rem_ret.mean() / max(d.rem_days.mean(), 1e-9) * 100), 3),
                        "기회비용 차이 평균%": round(float(d.opp.mean() * 100), 2)} if len(d) else {"n": 0}) for pn, d in per(y)}
            f = lambda col: pd.DataFrame({"code": y.code, "entry_date": y.entry_date, "sp": 1.0, "R": col * 100})
            res["② 트리거"][rg][tn] = {"통계": st, "판 쪽 이득(기회비용 포함)": judge(f(y.opp), rng), "판 쪽 이득(수익만)": judge(f(-y.rem_ret), rng)}
            print(rg, tn, st["앞"].get("n"), st["최근"].get("n"), st["앞"].get("기회비용 차이 평균%"), st["최근"].get("기회비용 차이 평균%"),
                  res["② 트리거"][rg][tn]["판 쪽 이득(기회비용 포함)"].get("판정"), res["② 트리거"][rg][tn]["판 쪽 이득(수익만)"].get("판정"), flush=True)
    (results_dir() / "gap_time.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
