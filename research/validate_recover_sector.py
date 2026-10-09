"""9.152 대량 복귀일을 섹터로 정의 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_recover_sector.py   → results/recover_sector.json · results/recover_sector_events.csv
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
from robust_eval import drop_top_weeks, week_equal_mean
from validate_fail_doe_market import HALF, SPLIT, acct, ci, diff, st
from validate_industry_action import sectors
from v2_config import results_dir

GRID = {"S1 섹터 수": [6, 10, 15, 20], "S2 몰린 섹터 수": [2, 4, 6, 8], "S3 자기 섹터 동반": [2, 3, 4, 5],
        "S4 몰림 비율": [0.5, 0.6, 0.7, 0.8], "N 종목 수": [10, 20, 30]}


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str}, parse_dates=["bb_date", "rec_date", "entry_date"])
    m, ind = sector_map.load(), sectors()

    def key(c):
        v = m.get(c)
        return f"E{v['key']}" if v and v["basis"] == "ETF" else ind.get(c)

    ev["sec"] = ev.code.map(key)
    ev = ev.dropna(subset=["sec"]).reset_index(drop=True)
    g = ev.groupby("rec_date")
    ev["n"] = g.code.transform("count")
    ev["ns"] = g.sec.transform("nunique")
    ev["own"] = ev.groupby(["rec_date", "sec"]).code.transform("count")
    multi = ev[ev.own >= 2].groupby("rec_date").sec.nunique()
    ev["ns2"] = ev.rec_date.map(multi).fillna(0).astype(int)
    ev["ratio"] = ev.ns / ev.n
    ev["period"] = np.where(ev.entry_date < SPLIT, "앞", np.where(ev.entry_date < HALF, "최근1", "최근2"))
    return ev


def flag(ev: pd.DataFrame, name: str, t) -> pd.Series:
    if name.startswith("S1"):
        return ev.ns >= t
    if name.startswith("S2"):
        return ev.ns2 >= t
    if name.startswith("S3"):
        return ev.own >= t
    if name.startswith("S4"):
        return (ev.n >= 10) & (ev.ratio <= t)
    return ev.n >= t


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events()
    early = ev.period == "앞"
    res = {"사건": len(ev), "전체": {p: st(ev[ev.period.str.startswith(p)]) for p in ("앞", "최근", "최근1", "최근2")}, "정의": {}}
    for name, ts in GRID.items():
        grid = []
        for t in ts:
            x = ev.assign(hi=flag(ev, name, t))
            xe, xr = x[early], x[~early]
            grid.append({"T": t, "앞 고른 n": int(xe.hi.sum()), "앞 고른 R": st(xe[xe.hi])["R"], "앞 차이": diff(xe),
                         "최근 고른 n": int(xr.hi.sum()), "최근 고른 R": st(xr[xr.hi])["R"], "최근 차이": diff(xr),
                         "_ok": xe.hi.sum() >= 150 and (~xe.hi).sum() >= 150})
        ok = [g for g in grid if g["_ok"]]
        out = {"임계값 표": [{k: v for k, v in g.items() if k != "_ok"} for g in grid]}
        if ok:
            best = max(ok, key=lambda g: g["앞 차이"])
            x = ev.assign(hi=flag(ev, name, best["T"]))
            xr = x[~early]
            j = {"T": best["T"], "앞": best["앞 차이"], "최근": diff(xr), "최근 CI": ci(xr, rng),
                 "최근1": diff(x[x.period == "최근1"]), "최근2": diff(x[x.period == "최근2"]),
                 "상위1% 뺀 최근": diff(xr, True),
                 "상위1주 뺀 최근": diff(drop_top_weeks(xr, 1)), "상위3주 뺀 최근": diff(drop_top_weeks(xr, 3)),
                 "주 균등 최근": round(float(week_equal_mean(xr[xr.hi]) - week_equal_mean(xr[~xr.hi])), 3)}
            allpos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
            j["판정"] = "검증됨" if allpos and j["최근 CI"][0] > 0 else ("약함" if allpos else "아님")
            j["고른 쪽"] = {p: st(x[x.hi & x.period.str.startswith(p)]) for p in ("앞", "최근", "최근1", "최근2")}
            j["나머지"] = {p: st(x[~x.hi & x.period.str.startswith(p)]) for p in ("앞", "최근", "최근1", "최근2")}
            j["고른 날 수"] = {p: int(x[x.hi & x.period.str.startswith(p)].rec_date.nunique()) for p in ("앞", "최근")}
            out["판정"] = j
        res["정의"][name] = out
    cand = {k: v for k, v in res["정의"].items() if k[0] == "S" and "판정" in v}
    main_def = max(cand, key=lambda k: cand[k]["판정"]["앞"])
    res["주 정의"] = main_def
    hi = flag(ev, main_def, cand[main_def]["판정"]["T"]).to_numpy()
    y22 = (ev.entry_date.dt.year == 2022).to_numpy()
    res["계좌(15칸 · S1)"] = {tag: {"앞": acct(ev[sel & early]), "최근": acct(ev[sel & ~early]), "2022": acct(ev[sel & y22]),
                                 "최근 상위1주 제외": acct(drop_top_weeks(ev[sel & ~early], 1)),
                                 "최근 상위3주 제외": acct(drop_top_weeks(ev[sel & ~early], 3))}
                             for tag, sel in (("전체", np.ones(len(ev), bool)), ("고른 쪽만", hi), ("나머지만", ~hi))}
    ev.to_csv(results_dir() / "recover_sector_events.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "recover_sector.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
