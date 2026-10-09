"""9.163 단체 상승일(사건과 무관하게 790종목 종가 등락으로 센 날)을 신호로 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_group_rise.py   → results/group_rise.json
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
from robust_eval import drop_top_weeks, robust_stats
from validate_compression_regime import regime
from validate_fail_doe_market import acct, ci, diff, st
from validate_industry_action import sectors
from validate_new_swing import all_bars
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

START = pd.Timestamp("2016-01-01")
MIN_SEC = 3
MAIN = {"U1": (0.02, 0.05), "U2": (0.01, 0.05)}
DOE = [("U1", 0.02, 0.03), ("U1", 0.02, 0.10), ("U1", 0.03, 0.05), ("U2", 0.01, 0.03), ("U2", 0.01, 0.10), ("U2", 0.015, 0.05)]


def sec_key(code: str, m: dict, ind: dict):
    v = m.get(code)
    return f"E{v['key']}" if v and v["basis"] == "ETF" else ind.get(code)


def daily_ret(bars: dict) -> pd.DataFrame:
    close = pd.DataFrame({c: b["close"] for c, b in bars.items()}).sort_index()
    r = close.pct_change(fill_method=None)
    return r.where(r.abs() < 0.31)


def measures(r: pd.DataFrame, secs: pd.Series) -> pd.DataFrame:
    valid = r.notna().sum(axis=1)
    out = pd.DataFrame(index=r.index)
    for c in (0.02, 0.03):
        out[f"U1_{c}"] = (r >= c).sum(axis=1) / valid
    keep = secs.groupby(secs).transform("size") >= MIN_SEC
    sec_cols = secs[keep].index.intersection(r.columns)
    med = r[sec_cols].T.groupby(secs[sec_cols]).median().T
    for c in (0.01, 0.015):
        out[f"U2_{c}"] = (med >= c).sum(axis=1)
    out["valid"] = valid
    return out[valid >= 300]


def u_days(meas: pd.DataFrame, kind: str, cut: float, top: float) -> set:
    x = meas[f"{kind}_{cut}"]
    x = x[x.index >= START]
    return set(x.index[x >= x.quantile(1 - top)])


def judge(ev: pd.DataFrame, rng) -> dict:
    early = ev.period == "앞"
    xe, xr = ev[early], ev[~early]
    j = {"앞": diff(xe), "최근": diff(xr), "최근 CI": ci(xr, rng), "최근1": diff(ev[ev.period == "최근1"]),
         "최근2": diff(ev[ev.period == "최근2"]), "상위1% 뺀 최근": diff(xr, True), "상위1주 뺀 최근": diff(drop_top_weeks(xr, 1))}
    allpos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
    j["판정"] = "검증됨" if allpos and j["최근 CI"][0] > 0 else ("약함" if allpos else "아님")
    return j


def block(ev: pd.DataFrame, sel: pd.Series) -> dict:
    return {p: {**st(ev[sel & ev.period.str.startswith(p)]), **robust_stats(ev[sel & ev.period.str.startswith(p)])} for p in ("앞", "최근")}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    bars = all_bars()
    m, ind = sector_map.load(), sectors()
    secs = pd.Series({c: sec_key(c, m, ind) for c in bars}).dropna()
    meas = measures(daily_ret(bars), secs)
    ev = load_events()
    ev["mass"] = ev.ns >= 20
    early = ev.period == "앞"
    res = {"사건": len(ev), "신호 일수(2016–)": int((meas.index >= START).sum()), "신호 분포": {k: meas.loc[meas.index >= START, k].quantile([.5, .9, .95, .97]).round(3).tolist() for k in meas.columns if k != "valid"}}

    kodex = load_bars(LONG_HISTORY, "069500")
    reg = regime()
    fwd = (kodex["close"].shift(-20) / kodex["open"].shift(-1) - 1).dropna()
    fwd = fwd[fwd.index >= START]
    rg = reg.reindex(fwd.index)
    weak = fwd[rg.isin(["횡보·전환", "하락장"])]

    def run(kind, cut, top, tag, full=False):
        days = u_days(meas, kind, cut, top)
        x = ev.assign(hi=ev.rec_date.isin(days))
        out = {"단체 상승일 수": len(days), "사건 앞/최근": [int((x.hi & early).sum()), int((x.hi & ~early).sum())],
               "주 판정 U − 나머지": judge(x, rng)}
        if full:
            mdays = set(ev.loc[ev.mass, "rec_date"])
            out["M 겹침"] = {"U ∩ M 일수": len(days & mdays), "M 일수": len(mdays), "U 일수(사건 있는 날)": int(x[x.hi].rec_date.nunique())}
            out["묶음별"] = {"U": block(x, x.hi), "나머지": block(x, ~x.hi), "M": block(x, x.mass), "U∖M": block(x, x.hi & ~x.mass),
                           "M∖U": block(x, x.mass & ~x.hi), "U∩M": block(x, x.hi & x.mass)}
            sub = x[x.mass]
            if sub.hi.nunique() == 2:
                out["M 안 U − 비U"] = judge(sub, rng)
            sub = x[~x.mass]
            out["M 밖 U − 비U"] = judge(sub, rng)
            out["계좌(15칸 · 깊이 순)"] = {name: {"앞": acct(x[sel & early]), "최근": acct(x[sel & ~early]),
                                             "최근 상위1주 제외": acct(drop_top_weeks(x[sel & ~early], 1)),
                                             "최근 상위3주 제외": acct(drop_top_weeks(x[sel & ~early], 3))}
                                      for name, sel in (("U", x.hi), ("M", x.mass), ("U ∩ M", x.hi & x.mass), ("U ∪ M", x.hi | x.mass))}
        wk = weak[weak.index.isin(days)]
        out["KODEX200 20일(횡보·하락장 단체 상승일 vs 같은 장세 아무 날)"] = {"일수": len(wk), "평균": round(float(wk.mean()), 4) if len(wk) else None,
                                                             "아무 날": round(float(weak.mean()), 4)}
        return out

    res["주 정의"] = {}
    for kind, (cut, top) in MAIN.items():
        res["주 정의"][f"{kind} 등락 {cut:g} · 상위 {top:.0%}"] = run(kind, cut, top, kind, full=True)
    res["DOE"] = {f"{k} 등락 {c:g} · 상위 {t:.0%}": run(k, c, t, k) for k, c, t in DOE}
    mdays = sorted(set(ev.loc[ev.mass, "rec_date"]))
    wk = weak[weak.index.isin(mdays)]
    res["참고 M: KODEX200 20일"] = {"일수": len(wk), "평균": round(float(wk.mean()), 4) if len(wk) else None}

    (results_dir() / "group_rise.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
