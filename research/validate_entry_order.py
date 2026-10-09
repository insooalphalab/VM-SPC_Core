"""9.164 대량 복귀일 후보가 칸보다 많을 때 매수 순서 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_entry_order.py   → results/entry_order.json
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

import sector_map
import validate_position_sizing as vps
from robust_eval import drop_top_weeks
from validate_fail_doe_market import K
from validate_group_rise import daily_ret, measures, sec_key, u_days
from validate_industry_action import sectors
from validate_new_swing import all_bars
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

N_SHUF = 30
KEEP = ("총수익", "연수익", "낙폭", "연수익÷낙폭", "진입", "슬롯 부족으로 못 산 사건")


def add_features(ev: pd.DataFrame) -> pd.DataFrame:
    cache, rr = {}, []
    for r in ev.itertuples():
        c = cache.setdefault(r.code, load_bars(LONG_HISTORY, r.code)["close"])
        i = c.index.get_loc(r.rec_date) if r.rec_date in c.index else None
        rr.append(c.iloc[i] / c.iloc[i - 1] - 1 if i else np.nan)
    ev = ev.assign(rec_ret=rr)
    ev["rec_per_depth"] = ev.rec_ret / ev.depth
    return ev


def run(ev: pd.DataFrame, rng) -> dict:
    ev = ev.reset_index(drop=True)
    cal, pth = vps.paths(ev)
    mult = np.minimum(1, K / ev.sp.to_numpy())
    d = ev.entry_date.to_numpy().astype("int64")
    keys = {"D 깊이 큰 순(현행)": -ev.depth, "S 깊이 작은 순": ev.depth, "X 복귀일 상승률 큰 순": -ev.rec_ret,
            "Q 상승률 ÷ 깊이 큰 순": -ev.rec_per_depth, "P 손절 거리 짧은 순": ev.sp}
    pick = lambda a: {k: round(float(a[k]), 4) if isinstance(a[k], (float, np.floating)) else int(a[k]) for k in KEEP}
    out = {"건수": len(ev), "순서": {n: pick(vps.account(cal, pth, mult, np.lexsort((k.fillna(0).to_numpy(), d)), detail=True)) for n, k in keys.items()}}
    sh = [vps.account(cal, pth, mult, np.lexsort((rng.random(len(ev)), d)), detail=True) for _ in range(N_SHUF)]
    tot, mdd = np.array([s["총수익"] for s in sh]), np.array([s["낙폭"] for s in sh])
    out["Z 무작위(30회)"] = {"총수익 중앙 [5, 95]": [round(float(np.median(tot)), 4), round(float(np.quantile(tot, .05)), 4), round(float(np.quantile(tot, .95)), 4)],
                          "낙폭 중앙 [5, 95]": [round(float(np.median(mdd)), 4), round(float(np.quantile(mdd, .05)), 4), round(float(np.quantile(mdd, .95)), 4)],
                          "못 산 사건 중앙": int(np.median([s["슬롯 부족으로 못 산 사건"] for s in sh]))}
    return out


def judge(res: dict) -> dict:
    j = {}
    for name in next(iter(res.values()))["순서"]:
        ok95, ok50, mdd_ok, small = True, True, True, True
        for per in ("앞", "최근"):
            r = res[per]
            z, o = r["Z 무작위(30회)"], r["순서"][name]
            ok95 &= o["총수익"] > z["총수익 중앙 [5, 95]"][2]
            ok50 &= o["총수익"] > z["총수익 중앙 [5, 95]"][0]
            mdd_ok &= o["낙폭"] >= z["낙폭 중앙 [5, 95]"][0]
            small &= r["순서"][name]["슬롯 부족으로 못 산 사건"] < 0.10 * r["건수"]
        j[name] = "순서 영향 작음(판정 안 함)" if small else ("검증됨" if ok95 and mdd_ok else ("약함" if ok50 else "아님"))
    return j


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = add_features(load_events())
    ev["mass"] = ev.ns >= 20
    bars = all_bars()
    m, ind = sector_map.load(), sectors()
    secs = pd.Series({c: sec_key(c, m, ind) for c in bars}).dropna()
    days_u1 = u_days(measures(daily_ret(bars), secs), "U1", 0.02, 0.05)
    ev["u1"] = ev.rec_date.isin(days_u1)
    res = {}
    for tag, sel in (("M 대량 복귀일(현행)", ev.mass), ("U1 단체 상승일(보조)", ev.u1)):
        x = ev[sel]
        early = x.period == "앞"
        sets = {"앞": x[early], "최근": x[~early], "최근 상위1주 제외": drop_top_weeks(x[~early], 1)}
        r = {k: run(v, rng) for k, v in sets.items()}
        r["판정(앞 · 최근)"] = judge(r)
        r["최근 상위1주 제외 총수익"] = {n: o["총수익"] for n, o in r["최근 상위1주 제외"]["순서"].items()}
        r["최근 상위1주 제외 무작위 총수익 중앙 [5, 95]"] = r["최근 상위1주 제외"]["Z 무작위(30회)"]["총수익 중앙 [5, 95]"]
        res[tag] = r
    (results_dir() / "entry_order.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
