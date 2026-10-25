"""9.329 매물대 빼기 쓸모(9.325 방식) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_avoid_overhang.py   → results/avoid_overhang.json

매물대 비중 = 직전 250거래일(당일 제외) 거래량 중 종가가 (C, 1.2C]였던 날의 비중 — 9.328 measures.pkl의 overhang.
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
from rejudge_top_rules import judge, judge_diff
from v2_config import results_dir
from validate_avoid_flags import run
from validate_flow_path250 import add_long_returns
from validate_flow_scan import SUBJ, boot_p, wait_hub_window
from validate_flow_scan2 import PARTS as PARTS2
from validate_flow_scan3 import f_values, h_values, keeps, measures
from validate_hub_themes2 import bh
from validate_trendlines import diff_p
from validate_volume_scan import PARTS as VPARTS

START = pd.Timestamp("2016-01-01")
RECENT3 = pd.Timestamp("2023-10-01")


def topq(P, v, sel, q) -> np.ndarray:
    s = pd.Series(v, index=P.index).where(sel)
    r = s.groupby(P.date).rank(pct=True)
    return np.where(s.isna(), np.nan, (r > q).astype(float))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    vb.BLOCK = 63
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    oh = pd.read_pickle(VPARTS / "measures.pkl")["overhang"].to_numpy()
    wait_hub_window()
    ss = h_values(P)["h_ss20"]
    f3 = f_values(P, keeps())["f3"]
    c1 = measures(P, "기관합계")["c1"]
    pen = pickle.load(open(PARTS2 / f"subj_{SUBJ.index('연기금'):02d}.pkl", "rb"))["keep"]["m6"]
    allrows = pd.Series(True, index=P.index)
    O10, O20 = topq(P, oh, allrows, 0.9), topq(P, oh, allrows, 0.8)
    t_ss, t_f3 = topq(P, ss, allrows, 0.9), topq(P, f3, allrows, 0.9)
    bad = np.isnan(pen) | np.isnan(c1) | np.isnan(f3)
    U = np.where(bad, np.nan, ((np.nan_to_num(pen) > 0.5) | (np.nan_to_num(c1) > 0.5) | (np.nan_to_num(t_ss) > 0.5) | (t_f3 > 0.5)).astype(float))
    UO = np.where(np.isnan(U) | np.isnan(O10), np.nan, ((U > 0.5) | (O10 > 0.5)).astype(float))
    Uc = np.where(np.isnan(UO), np.nan, U)                 # ③ 비교는 같은 행끼리
    flags = {"① 매물대 상위 10% 빼기": O10, "② 매물대 상위 20% 빼기": O20}
    mo = P.mo & (P.date >= START)
    main_ = run(P, flags, mo, "ret20", rng, True)
    # ③ 합집합 ∪ ① − 합집합
    d = pd.DataFrame({"date": P.date, "r": P.ret20, "uo": UO, "u": Uc})[mo].dropna()
    allm = d.groupby("date").r.mean()
    a = (d[d.uo < 0.5].groupby("date").r.mean() - allm).dropna()
    b = (d[d.u < 0.5].groupby("date").r.mean() - allm).dropna()
    A = pd.DataFrame({"code": "X", "entry_date": a.index, "R": a.to_numpy()})
    B = pd.DataFrame({"code": "X", "entry_date": b.index, "R": b.to_numpy()})
    j3 = judge_diff(A, B, rng)
    pair = (a - b).dropna()
    c3 = {"합집합 ∪ ① 빼기 − 모집단 앞/최근": [round(float(a[a.index < m.SPLIT].mean()), 4), round(float(a[a.index >= m.SPLIT].mean()), 4)],
          "합집합만 빼기 − 모집단 앞/최근": [round(float(b[b.index < m.SPLIT].mean()), 4), round(float(b[b.index >= m.SPLIT].mean()), 4)],
          "차이의 차이(judge_diff)": {k: v for k, v in j3.items() if k != "판정"}, "판정": j3["판정"], "p": diff_p(A, B, rng),
          "짝 차이 평균 앞/최근 · 이긴 달(서술)": [round(float(pair[pair.index < m.SPLIT].mean()), 4), round(float(pair[pair.index >= m.SPLIT].mean()), 4), round(float((pair > 0).mean()), 3)],
          "짝 차이 최근 3년": round(float(pair[pair.index >= RECENT3].mean()), 4),
          "빠지는 비율 합집합 · 합집합 ∪ ①": [round(float(d.groupby("date").u.mean().mean()), 3), round(float(d.groupby("date").uo.mean().mean()), 3)]}
    main_["③ 합집합 ∪ ① − 합집합"] = c3
    names = list(main_)
    for nm, q in zip(names, bh([main_[n]["p"] for n in names])):
        main_[nm]["q"] = q
    # 보조
    hold = {}
    for H in (60, 250):
        sub = run(P, {**flags, "합집합 ∪ ①": UO, "합집합": Uc}, mo, f"x{H}", np.random.default_rng(H), False)
        hold[f"{H}일 보유(초과 차이 — 월 평균 · 누적 칸은 의미 없음)"] = {k: {"빠지는 비율": v["빠지는 비율 평균"], "전체 차이 · 이긴 달": [v["전체"]["모집단 대비 월 평균%p"], v["전체"]["모집단 대비 이긴 달"]],
                                                                       "최근 3년 차이 · 이긴 달": [v["최근 3년"]["모집단 대비 월 평균%p"], v["최근 3년"]["모집단 대비 이긴 달"]]} for k, v in sub.items()}
    bsel = P.basket
    bflags = {"① 바스켓 안 매물대 상위 10% 빼기": topq(P, oh, bsel, 0.9), "② 바스켓 안 상위 20% 빼기": topq(P, oh, bsel, 0.8)}
    basket = run(P, bflags, mo & bsel, "ret20", np.random.default_rng(2), True)
    on = mo.to_numpy() & (O10 > 0.5)
    overlap = {"① 중 연기금 연속 5일+ 비율": round(float(np.nanmean(np.nan_to_num(pen[on]) > 0.5)), 3),
               "① 중 기관합계 꾸준함 비율": round(float(np.nanmean(np.nan_to_num(c1[on]) > 0.5)), 3),
               "① 중 9.325 합집합 비율": round(float(np.nanmean(U[on] > 0.5)), 3),
               "평소(월 표본 전체) 합집합 비율": round(float(np.nanmean(U[mo.to_numpy()] > 0.5)), 3)}
    res = {"정의": "직전 250거래일(당일 제외) 수정 거래량 중 수정 종가가 (오늘 종가, 1.2 × 오늘 종가]였던 날의 비중. 상위 10% = 그날 값이 있는 표본 종목 안 순위 > 0.9.",
           "주(월 20일)": main_, "보조 보유 기간": hold, "보조 바스켓 안(월 20일)": basket, "겹침": overlap}
    out = results_dir() / "avoid_overhang.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
