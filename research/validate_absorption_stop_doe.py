"""9.271 하락장 매물 흡수 — 손절 폭 × 만기 DOE — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_absorption_stop_doe.py   → results/absorption_stop_doe.json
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

from rejudge_top_rules import judge, judge_diff
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST, NEAR = 0.003, 10
STOPS = ("S1 저가", "S2 저가−1ATR", "S3 저가−2ATR", "S4 종가 손절", "S5 손절 없음")
HOLDS = (10, 20)


def run(o, h, l, c, e, hold, mode, low, atr):
    """(수익, 청산 인덱스, 사유, 분모용 손절가)"""
    entry, last = o[e], min(e + hold, len(c)) - 1
    stop = {"S1 저가": low, "S2 저가−1ATR": low - atr, "S3 저가−2ATR": low - 2 * atr}.get(mode)
    for j in range(e, last + 1):
        if stop is not None:
            if j > e and o[j] <= stop:
                return o[j] / entry - 1, j, "시가 갭 손절", stop
            if l[j] <= stop:
                return stop / entry - 1, j, "손절", stop
        elif mode == "S4 종가 손절" and c[j] < low:
            return c[j] / entry - 1, j, "종가 손절", low
    ref = stop if stop is not None else (low if mode == "S4 종가 손절" else entry - 2 * atr)
    return c[last] / entry - 1, last, "만기", ref


def pf(r: pd.Series):
    return round(float(r[r > 0].sum() / -r[r < 0].sum()), 2) if (r < 0).any() else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "flow_divergence_events.csv", dtype={"code": str}, parse_dates=["entry_date"])
    ev = ev[(ev.set == "A") & ev.reg.isin(["하락장", "횡보·전환"])].sort_values(["code", "entry_date"])
    mass = load_events()
    mass = mass[mass.ns >= 20]
    mass_by = {c: g.entry_date.sort_values().to_numpy() for c, g in mass.groupby("code")}
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = np.r_[np.nan, c[:-1]]
        atr = pd.Series(np.nanmax([h - l, np.abs(h - pc), np.abs(l - pc)], axis=0)).rolling(14).mean().to_numpy()
        idx = b.index
        busy = {}
        for _, r in g.iterrows():
            i = idx.get_loc(r.entry_date)
            e = i + 1
            if e >= len(c) - 1 or not o[e] > l[i] or not np.isfinite(atr[i]):
                continue
            md = mass_by.get(code, np.array([], dtype="datetime64[ns]"))
            near = bool(((md >= np.datetime64(idx[i])) & (md <= np.datetime64(idx[min(i + NEAR, len(idx) - 1)]))).any())
            for hold in HOLDS:
                for mode in STOPS:
                    key = (r.grp, hold, mode)
                    if e <= busy.get(key, -1):
                        continue
                    ret, j, why, ref = run(o, h, l, c, e, hold, mode, l[i], atr[i])
                    busy[key] = j
                    sp = max(1 - ref / o[e], 0.01)
                    rows.append({"code": code, "grp": r.grp, "reg": r.reg, "hold": hold, "stop": mode, "entry_date": idx[e],
                                 "sp": sp, "net": ret - COST, "R": (ret - COST) / sp, "exit": why, "near_mass": near})
    t = pd.DataFrame(rows)
    res = {}
    for g in ("하락장", "횡보·전환"):
        out = {}
        for hold in HOLDS:
            for mode in STOPS:
                x = t[(t.reg == g) & (t.hold == hold) & (t["stop"] == mode)]
                a, s = x[x.grp == "흡수"], x[x.grp == "순매도"]
                j = judge(a, rng)
                cell = {"n": int(len(a)), "승률": round(float((a.net > 0).mean()), 3), "평균 R": round(float(a.R.mean()), 2), "R 수익 배수": pf(a.R),
                        "순수익%": round(float(a.net.mean()) * 100, 2), "순수익 수익 배수": pf(a.net), "손절 거리%": round(float(a.sp.mean()) * 100, 1),
                        "손절 청산 비율": round(float(a.exit.str.contains("손절").mean()), 2), "최악 거래%": round(float(a.net.min()) * 100, 1),
                        "하위 5% 거래%": round(float(a.net.quantile(0.05)) * 100, 1),
                        "판정": j, "흡수 − 순매도": judge_diff(a, s, rng),
                        "순매도 순수익% · 수익 배수": [round(float(s.net.mean()) * 100, 2), pf(s.net)],
                        "겹침 뺀 흡수": judge(a[~a.near_mass], rng)}
                out[f"{hold}일 · {mode}"] = cell
                print(g, hold, mode, cell["n"], cell["승률"], cell["평균 R"], cell["R 수익 배수"], cell["순수익%"], cell["순수익 수익 배수"], cell["손절 거리%"],
                      cell["손절 청산 비율"], cell["최악 거래%"], cell["하위 5% 거래%"], "|", j.get("R 앞"), j.get("R 최근1"), j.get("R 최근2"), j.get("최근 CI"),
                      j.get("상위1주 뺀 최근"), j.get("최고 1주 R 합 비중"), j.get("판정"), "| 차이", cell["흡수 − 순매도"]["앞"], cell["흡수 − 순매도"]["최근"],
                      cell["흡수 − 순매도"]["판정"], "| 순매도", cell["순매도 순수익% · 수익 배수"], "| 겹침 뺀", cell["겹침 뺀 흡수"].get("R 최근"), cell["겹침 뺀 흡수"].get("판정"), flush=True)
        res[g] = out
    (results_dir() / "absorption_stop_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
