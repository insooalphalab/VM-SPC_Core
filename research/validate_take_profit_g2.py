"""9.276 익절 G2(+15% 절반 · +25% 나머지) — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_take_profit_g2.py   → results/take_profit_g2.json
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
from rejudge_top_rules import judge, judge_diff
from validate_position_sizing import account, paths
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST, SPLIT, HOLD, MA = 0.003, pd.Timestamp("2021-06-01"), 120, 30


def sim(o, h, l, c, ma, e, stop, g2: bool, hold: int = HOLD, use_stop: bool = True):
    """(수익, 보유일). 하루 순서: 갭 손절 → 장중 손절 → 익절(+15% 절반 · +25% 나머지) → 종가 30일선 이탈."""
    entry, sold, got = o[e], 0.0, 0.0
    last = min(e + hold, len(c)) - 1
    for j in range(e, last + 1):
        rest = 1 - sold
        if use_stop and j > e and o[j] <= stop:
            return got + rest * (o[j] / entry - 1), j - e + 1
        if use_stop and l[j] <= stop:
            return got + rest * (stop / entry - 1), j - e + 1
        if g2:
            for lv, part in ((0.15, 0.5), (0.25, 1.0)):
                px = entry * (1 + lv)
                if sold < part and h[j] >= px:
                    q = part - sold
                    got += q * (max(px, o[j]) / entry - 1)
                    sold = part
            if sold >= 1:
                return got, j - e + 1
        if ma is not None and c[j] < ma[j]:
            return got + (1 - sold) * (c[j] / entry - 1), j - e + 1
    return got + (1 - sold) * (c[last] / entry - 1), last - e + 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "entry_trigger_events_rs.csv", parse_dates=["entry_date"], dtype={"code": str})
    ev = ev[ev.trig == "A 박스 돌파"].copy()
    ev["code"] = ev.code.str.zfill(6)
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(MA).mean().to_numpy()
        for d in g.entry_date:
            e = int(b.index.searchsorted(d))
            if e >= len(c):
                continue
            stop = c[e - 1] - atr[e - 1]
            sp = max(1 - stop / o[e], 0.01)
            for nm, g2 in (("현행", False), ("G2", True)):
                ret, hold = sim(o, h, l, c, ma, e, stop, g2)
                rows.append({"code": code, "entry_date": d, "rule": nm, "net": ret - COST, "R": (ret - COST) / sp, "sp": sp, "hold": hold})
    d = pd.DataFrame(rows)
    res = {}
    base, g2 = d[d.rule == "현행"].reset_index(drop=True), d[d.rule == "G2"].reset_index(drop=True)
    for nm, x in (("현행", base), ("G2", g2)):
        cell = {"판정": judge(x[["code", "entry_date", "sp", "R"]], rng), "승률": round(float((x.net > 0).mean()), 3), "수익 배수": pf(x.R),
                "평균 보유일": round(float(x.hold.mean()), 1), "+15% 닿은 비율": None}
        for pn, y in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
            y = y.reset_index(drop=True)
            cal, pth = paths(y)
            a = account(cal, pth, np.ones(len(y)), rng.permutation(len(y)))
            cell[pn] = {"R": round(float(y.R.mean()), 3), "계좌 연수익": round(a["연수익"], 4), "계좌 낙폭": round(a["낙폭"], 4), "연수익÷낙폭": round(a["연수익÷낙폭"], 3)}
        res["A 돌파 " + nm] = cell
        print("A", nm, cell["앞"], cell["최근"], "승률", cell["승률"], "배수", cell["수익 배수"], "보유", cell["평균 보유일"], cell["판정"].get("판정"), flush=True)
    res["A 돌파 G2 − 현행"] = judge_diff(g2[["code", "entry_date", "sp", "R"]], base[["code", "entry_date", "sp", "R"]], rng)
    print("A G2 − 현행", res["A 돌파 G2 − 현행"], flush=True)

    # B 9.275 후보 — 식별일 종가 진입, 손절 없음, 60일
    tv = pd.read_csv(results_dir() / "tracker_signals_events.csv", dtype={"code": str}, parse_dates=["entry_date"])
    tv = tv[tv.grp == "cand"]
    rb = []
    for code, g in tv.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        for dd in g.entry_date:
            t = int(b.index.searchsorted(dd))
            if t + 60 >= len(c):
                continue
            o2 = o.copy()
            o2[t] = c[t]                                    # 기준가 = 식별일 종가: 진입 봉을 식별일로 두고 시가 대신 종가
            h2, l2 = h.copy(), l.copy()
            h2[t] = l2[t] = c[t]
            for nm, gg in (("60일 보유", False), ("G2", True)):
                ret, hold = sim(o2, h2, l2, c, None, t, 0.0, gg, hold=61, use_stop=False)
                rb.append({"code": code, "entry_date": dd, "rule": nm, "net": ret - COST, "hold": hold})
    rb = pd.DataFrame(rb)
    for nm in ("60일 보유", "G2"):
        x = rb[rb.rule == nm]
        res["B 9.275 후보 " + nm] = {"n": int(len(x)), "평균 순수익%": round(float(x.net.mean()) * 100, 2), "승률": round(float((x.net > 0).mean()), 3),
                                    "수익 배수": pf(x.net), "평균 보유일": round(float(x.hold.mean()), 1)}
        print("B", nm, res["B 9.275 후보 " + nm], flush=True)
    (results_dir() / "take_profit_g2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
