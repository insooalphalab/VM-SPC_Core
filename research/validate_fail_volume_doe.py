"""9.216 이탈 ~ 복귀 거래량 배수 DOE — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_volume_doe.py   → results/fail_volume_doe.json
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

from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, clean
from validate_fail_squeeze import collect
from validate_recover_sector import load_events
from validate_squeeze_t2_pbr import attach, stat
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

KEYS = ["code", "entry_date", "sp", "R"]
NUM = {"A1 누적": "sum", "A2 최대": "max"}
DEN = {"B1 응축 평균(20일)": "avg20", "B2 직전 30일 최대": "max30", "B3 직전 120일 최대": "max120"}
TOP = {"상위 50%": 0.50, "상위 33%": 0.67, "상위 20%": 0.80}


def volume(ev: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for code, g in ev.groupby("code"):
        v = clean(load_bars(LONG_HISTORY, code))["volume"]
        idx, v = v.index, v.to_numpy(float)
        for i, x in g.iterrows():
            bb, r = int(idx.searchsorted(x.bb_date)), int(idx.searchsorted(x.rec_date))
            if bb < 120:
                continue
            w = v[bb:r + 1]
            out[i] = {"sum": w.sum(), "max": w.max(), "avg20": v[bb - 20:bb].mean(), "max30": v[bb - 30:bb].max(), "max120": v[bb - 120:bb].max()}
    return ev.join(pd.DataFrame.from_dict(out, orient="index"))


def cells(x: pd.DataFrame, cuts: dict, rng) -> dict:
    out = {}
    for an, a in NUM.items():
        for bn, b in DEN.items():
            col = f"{a}/{b}"
            for tn in TOP:
                yes, no = x[x[col] >= cuts[col][tn]], x[x[col] < cuts[col][tn]]
                out[f"{an} × {bn} × {tn}"] = {"해당 비율": round(float(len(yes) / len(x)), 3), "통계": stat(yes), "판정": judge(yes[KEYS], rng),
                                               "해당 − 나머지": judge_diff(yes[KEYS], no[KEYS], rng)}
    return out


def main_effects(c: dict) -> dict:
    rows = []
    for k, v in c.items():
        a, b, t = k.split(" × ")
        rows.append({"A": a, "B": b, "C": t, "앞": v["해당 − 나머지"].get("앞"), "최근": v["해당 − 나머지"].get("최근")})
    d = pd.DataFrame(rows)
    return {f: {lv: [round(float(g["앞"].mean()), 3), round(float(g["최근"].mean()), 3)] for lv, g in d.groupby(f)} for f in ("A", "B", "C")}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    sec = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(sec, on=["code", "rec_date"], how="inner")
    ev = ev[ev.ns < 20].reset_index(drop=True)
    ev["R"] = ev.net / ev.sp
    ev = attach(ev)
    ev = volume(ev)
    ev = ev.dropna(subset=["sum", "avg20", "max30", "max120"])
    ev = ev[(ev.avg20 > 0) & (ev.max30 > 0) & (ev.max120 > 0)].reset_index(drop=True)
    for a in NUM.values():
        for b in DEN.values():
            ev[f"{a}/{b}"] = ev[a] / ev[b]
    early = ev[ev.entry_date < SPLIT]
    cuts = {f"{a}/{b}": {tn: float(early[f"{a}/{b}"].quantile(q)) for tn, q in TOP.items()} for a in NUM.values() for b in DEN.values()}
    res = {"사건": int(len(ev)), "경계값(앞 기간 분포)": {k: {t: round(v, 3) for t, v in d.items()} for k, d in cuts.items()},
           "배수 중앙값(전체)": {k: round(float(ev[k].median()), 3) for k in cuts}}
    res["순위 상관"] = {k: {pn: spearman_ci(z, k, "R", rng) for pn, z in (("앞", ev[ev.entry_date < SPLIT]), ("최근", ev[ev.entry_date >= SPLIT]))} for k in cuts}
    c = cells(ev, cuts, rng)
    res["주: 비대량 · 장세 통합"] = {"칸": c, "주효과(해당 − 나머지 R 평균, 앞 / 최근)": main_effects(c)}
    ref = ev[(ev.B == True) & (ev.pbr_pct <= 0.10)].reset_index(drop=True)
    cr = cells(ref, cuts, rng)
    res["참고: 응축 B ∧ 저평가"] = {"n": int(len(ref)), "칸": cr, "주효과(해당 − 나머지 R 평균, 앞 / 최근)": main_effects(cr)}
    for k, v in c.items():
        print(k, v["해당 비율"], v["판정"].get("판정"), v["해당 − 나머지"].get("앞"), v["해당 − 나머지"].get("최근"), v["해당 − 나머지"].get("판정"), flush=True)
    (results_dir() / "fail_volume_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
