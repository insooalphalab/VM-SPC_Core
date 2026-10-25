"""9.325 경고 후보 3개의 "피하기" 쓸모(9.322 ①과 같은 방식) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_avoid_flags.py   → results/avoid_flags.json

9.321 base(flow_scan2_parts/base.pkl) · 9.324 측정(validate_flow_scan3: h_values · f_values · measures) · 9.321 연기금 m6를 다시 쓴다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge
from v2_config import results_dir
from validate_flow_scan import SUBJ, boot_p, wait_hub_window
from validate_flow_scan2 import PARTS as PARTS2
from validate_flow_scan3 import f_values, h_values, keeps, measures
from validate_hub_themes2 import bh

vb.BLOCK = 63
COST = 0.25
RECENT3 = pd.Timestamp("2023-10-01")
START = pd.Timestamp("2016-01-01")


def top10(P, v: np.ndarray) -> np.ndarray:
    s = pd.Series(v, index=P.index)
    r = s.groupby(P.date).rank(pct=True)
    return np.where(s.isna(), np.nan, (r > 0.9).astype(float))


def stat(x: pd.Series, base: pd.Series) -> dict:
    net = x - COST
    eq = (1 + net / 100).cumprod()
    beq = (1 + (base - COST) / 100).cumprod()
    dd = (x - base).dropna()
    return {"달 수": len(x), "월 평균% (비용 뺀)": round(float(net.mean()), 3), "모집단 월 평균% (비용 뺀)": round(float((base - COST).mean()), 3),
            "이긴 달 비율(자체)": round(float((net > 0).mean()), 3), "최대 낙폭%": round(float(((eq / eq.cummax()) - 1).min() * 100), 1),
            "누적 배수": round(float(eq.iloc[-1]), 3), "모집단 누적 배수": round(float(beq.iloc[-1]), 3),
            "모집단 대비 월 평균%p": round(float(dd.mean()), 4), "모집단 대비 이긴 달": round(float((dd > 0).mean()), 3)}


def run(P, flags: dict, sel: pd.Series, ycol: str, rng, judge_it: bool) -> dict:
    d = pd.DataFrame({"date": P.date, "r": P[ycol], **flags})[sel].dropna(subset=["r"])
    out = {}
    for nm in flags:
        z = d.dropna(subset=[nm])
        allm = z.groupby("date").r.mean()
        avoid = z[z[nm] < 0.5].groupby("date").r.mean()
        cnt = z.groupby("date")[nm].agg(["sum", "size"])
        x = (avoid - allm).dropna()
        c = {"빠지는 종목 수 평균": round(float(cnt["sum"].mean()), 1), "빠지는 비율 평균": round(float((cnt["sum"] / cnt["size"]).mean()), 3),
             "전체": stat(avoid.reindex(x.index), allm.reindex(x.index)),
             "최근 3년": stat(avoid.reindex(x.index)[x.index >= RECENT3], allm.reindex(x.index)[x.index >= RECENT3])}
        if judge_it:
            j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), rng)
            c["판정 세부"] = {k: j.get(k) for k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근", "판정")}
            c["판정"], c["p"] = j["판정"], boot_p(x, rng)
        out[nm] = c
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = pd.read_pickle(PARTS2 / "base.pkl")
    wait_hub_window()
    ss = h_values(P)["h_ss20"]
    f3 = f_values(P, keeps())["f3"]
    c1 = measures(P, "기관합계")["c1"]
    pen = pickle.load(open(PARTS2 / f"subj_{SUBJ.index('연기금'):02d}.pkl", "rb"))["keep"]["m6"]
    F1, F2 = top10(P, ss), top10(P, f3)
    F3 = np.where(np.isnan(c1), np.nan, (c1 > 0.5).astype(float))
    F0 = np.where(np.isnan(pen), np.nan, (pen > 0.5).astype(float))
    parts = np.vstack([np.nan_to_num(F1, nan=0), F2, F3, F0])
    un = np.where(np.isnan(np.vstack([F2, F3, F0])).any(0), np.nan, (parts > 0.5).any(0).astype(float))
    flags = {"① 공매도 비중 상위 10% 빼기": F1, "② 양인 주체 수 상위 10% 빼기": F2, "③ 기관합계 꾸준함 빼기": F3, "④ 합집합(① – ③ + 연기금 연속 5일+) 빼기": un}
    mo = P.mo & (P.date >= START)
    qt = mo & P.date.dt.month.isin([3, 6, 9, 12])
    main_ = run(P, flags, mo, "ret20", rng, True)
    for (nm, c_), q in zip(main_.items(), bh([c_["p"] for c_ in main_.values()])):
        c_["q"] = q
    ss_months = int(pd.Series(F1).groupby(P.date.to_numpy()).apply(lambda z: z.notna().any()).reindex(P.date[mo].unique()).sum())
    res = {"주(월 20일)": main_, "① 남은 달 수(신호 있는 월)": ss_months, "전체 월 수": int(P.date[mo].nunique()),
           "보조 60일(분기, 초과수익 차이 — 모집단 평균을 빼도 차이는 같음)": run(P, flags, qt, "x60", np.random.default_rng(1), False),
           "보조 바스켓 안(월 20일)": run(P, flags, mo & P.basket, "ret20", np.random.default_rng(2), True)}
    out = results_dir() / "avoid_flags.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
