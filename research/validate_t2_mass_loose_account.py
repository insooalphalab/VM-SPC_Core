"""9.209 대량 복귀일 + T² · 9.210 9.207 완화 · 9.211 합친 계좌 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_t2_mass_loose_account.py   → results/t2_mass_loose_account.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from box_rules import t2_flags
from validate_combined_account import PERIODS, cut, run
from validate_compression_regime import regime
from validate_fail_doe_market import clean
from validate_fail_squeeze import collect
from validate_recover_sector import load_events
from validate_squeeze_t2_pbr import compare
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def attach(ev: pd.DataFrame) -> pd.DataFrame:
    t2, t2w = {}, {}
    for code, g in ev.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        f = t2_flags(b)
        for i, x in g.iterrows():
            bb, r = int(b.index.searchsorted(x.bb_date)), int(b.index.searchsorted(x.rec_date))
            t2[i], t2w[i] = float(bool(f[bb])), float(bool(f[max(bb - 2, 0):r + 1].any()))
    return ev.assign(t2=pd.Series(t2), t2w=pd.Series(t2w))


def per_year(x: pd.DataFrame, yrs: float) -> float:
    return round(len(x) / yrs, 1)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ref = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str}, parse_dates=["rec_date", "entry_date"])
    m = ev.merge(ref[["code", "rec_date", "net", "hold"]], on=["code", "rec_date"], suffixes=("", "_ref"))
    diff = float((m.net - m.net_ref).abs().max())
    print("사건", len(ev), "참조", len(ref), "일치", len(m), "최대 차이", round(diff, 6), flush=True)
    ev = m.drop(columns=["net_ref"])
    sec = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(sec, on=["code", "rec_date"], how="inner").reset_index(drop=True)
    ev["R"] = ev.net / ev.sp
    ev = attach(ev)
    yrs = (ev.entry_date.max() - ev.entry_date.min()).days / 365.25
    mass, calm = ev[ev.ns >= 20], ev[(ev.ns < 20) & ev.r20.notna()]
    res = {"참조 일치": [len(m), len(ref), round(diff, 6)], "기간 년": round(yrs, 2)}

    r9 = {"대량 복귀일 사건": int(len(mass)), "연평균": per_year(mass, yrs)}
    for nm, col in (("주: 이탈일 T²", "t2"), ("민감도: T² 창", "t2w")):
        d = {"해당 연평균": per_year(mass[mass[col] == 1], yrs), "주: 장세 통합": compare(mass, mass[col], rng)}
        for rg in ("횡보·전환", "하락장"):
            s = mass[mass.reg == rg]
            d[f"장세별: {rg}"] = compare(s, s[col], rng)
        for sq_nm, sq in (("응축", True), ("비응축", False)):
            s = mass[mass.B == sq]
            d[f"참고: {sq_nm}"] = compare(s, s[col], rng)
        r9[nm] = d
        print("9.209", nm, d["주: 장세 통합"]["해당"]["판정"].get("판정"), d["주: 장세 통합"]["해당 − 나머지 R"].get("판정"), flush=True)
    res["9.209"] = r9

    base = (calm.r20 <= 0.7) & (calm.t2 == 1)
    cells = {"가 응축 0.8 · 이탈일 T²": (0.8, "t2"), "나 응축 0.7 · T² 창": (0.7, "t2w"), "다 응축 0.8 · T² 창(주)": (0.8, "t2w")}
    r10 = {"9.207 연평균": per_year(calm[base], yrs)}
    for cn, (th, col) in cells.items():
        s = calm[calm.r20 <= th]
        sel = s[col] == 1
        added = s[sel & ~((s.r20 <= 0.7) & (s.t2 == 1))]
        d = {"연평균": per_year(s[sel], yrs), "주: 장세 통합": compare(s, s[col], rng),
             "새로 추가된 사건(9.207 제외)": compare(pd.concat([added, s[~sel]]), pd.Series(1.0, index=added.index).reindex(pd.concat([added, s[~sel]]).index).fillna(0.0), rng)}
        for rg in ("횡보·전환", "하락장"):
            q = s[s.reg == rg]
            d[f"장세별: {rg}"] = compare(q, q[col], rng)
        r10[cn] = d
        print("9.210", cn, d["연평균"], d["주: 장세 통합"]["해당"]["판정"].get("판정"), d["주: 장세 통합"]["해당 − 나머지 R"].get("판정"),
              d["새로 추가된 사건(9.207 제외)"]["해당"]["통계"]["앞"].get("R"), d["새로 추가된 사건(9.207 제외)"]["해당"]["통계"]["최근"].get("R"), flush=True)
    res["9.210"] = r10

    cols = ["code", "entry_date", "R", "sp", "net", "hold"]
    S = {"B1 대량 복귀일 전체": mass, "B2 대량 복귀일 + T²": mass[mass.t2 == 1],
         "S1 9.207": calm[base], "S2 9.210 다": calm[(calm.r20 <= 0.8) & (calm.t2w == 1)]}
    S = {k: v[cols].sort_values("entry_date").reset_index(drop=True) for k, v in S.items()}
    combos = {**S, "B1 + S1": pd.concat([S["B1 대량 복귀일 전체"], S["S1 9.207"]]), "B1 + S2": pd.concat([S["B1 대량 복귀일 전체"], S["S2 9.210 다"]]),
              "B2 + S1": pd.concat([S["B2 대량 복귀일 + T²"], S["S1 9.207"]]), "B2 + S2": pd.concat([S["B2 대량 복귀일 + T²"], S["S2 9.210 다"]])}
    combos = {k: v.sort_values("entry_date").reset_index(drop=True) for k, v in combos.items()}
    k = load_bars(LONG_HISTORY, "069500")["close"]
    r11 = {}
    for per, (lo, hi) in PERIODS.items():
        r11[per] = {nm: run(cut(x, lo, hi), rng, f"{per} {nm}") for nm, x in combos.items()}
        t0 = ev.entry_date.min()
        kk = k[(k.index >= (lo or t0)) & (k.index < (hi or k.index[-1] + pd.Timedelta(days=1)))]
        y = (kk.index[-1] - kk.index[0]).days / 365.25
        r11[per]["KODEX200 보유"] = {"총수익": round(float(kk.iloc[-1] / kk.iloc[0] - 1), 4), "낙폭": round(float((kk / kk.cummax() - 1).min()), 4),
                                     "연수익": round(float((kk.iloc[-1] / kk.iloc[0]) ** (1 / y) - 1), 4)}
    res["9.211"] = r11
    (results_dir() / "t2_mass_loose_account.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
