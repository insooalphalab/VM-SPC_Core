"""9.169 꼬리형 규칙(컵앤핸들 · 스프링 뒤 돌파 · RS 70 돌파)의 최근 강세가 시장 폭 의존인가 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_tail_regime.py   → results/tail_regime.json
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

from rejudge_top_rules import read
from robust_eval import weekly
from validate_common_cause import judge_sym
from validate_fail_doe_market import SPLIT, ci as diff_ci, diff as diff_mean
from validate_new_swing import all_bars
from v2_config import results_dir

START = pd.Timestamp("2016-01-01")


def breadth_series() -> pd.Series:
    close = pd.DataFrame({c: b["close"] for c, b in all_bars().items()}).sort_index()
    ma = close.rolling(50, min_periods=50).mean()
    valid = ma.notna() & close.notna()
    br = ((close > ma) & valid).sum(axis=1) / valid.sum(axis=1)
    return br[valid.sum(axis=1) >= 300]


def stat(x: pd.DataFrame) -> dict:
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "R": round(float(x.R.mean()), 2), "승률": round(float((x.R > 0).mean()), 2), "주 수": int(len(weekly(x)))}


def streaks(x: pd.DataFrame) -> dict:
    if not len(x):
        return {}
    w = weekly(x)["mean"].sort_index()
    neg, best, cur = (w < 0).to_numpy(), 0, 0
    for v in neg:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    cum = w.cumsum()
    return {"주 수": int(len(w)), "플러스 주": round(float((w > 0).mean()), 2), "최장 연속 마이너스 주": int(best),
            "주 균등 R 누적 낙폭": round(float((cum - cum.cummax()).min()), 1)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    br = breadth_series()
    q1, q2 = br[br.index >= START].quantile([1 / 3, 2 / 3])
    cal = br.index

    cup = read("base_patterns_events")
    cup = cup[(cup.pattern == "1 컵앤핸들") & (cup.reg == "상승장")]
    sp = read("spring_breakout_events")
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    ex = ex.merge(sp[["code", "entry_date"]], on=["code", "entry_date"])
    sets = {"3 컵앤핸들 (상승장)": cup, "4 스프링 뒤 돌파 (RS 70↑)": sp[sp.depth.notna()], "6 상승장 RS 70 돌파 (50일선 청산)": ex}

    res = {"폭 3분위 경계(50일선 위 종목 비율)": [round(float(q1), 3), round(float(q2), 3)]}
    for name, x in sets.items():
        x = x.dropna(subset=["R"]).copy()
        pos = cal.searchsorted(x.entry_date.to_numpy()) - 1
        x["B"] = br.iloc[pos].to_numpy()
        x["terc"] = np.where(x.B <= q1, "하", np.where(x.B <= q2, "중", "상"))
        x["per"] = np.where(x.entry_date < SPLIT, "앞", "최근")
        o = {"연도별": {int(y): stat(g) for y, g in x.groupby(x.entry_date.dt.year)},
             "폭 구간 × 기간": {f"{t} {p}": stat(x[(x.terc == t) & (x.per == p)]) for t in ("하", "중", "상") for p in ("앞", "최근")}}
        sub = x[x.terc.isin(["상", "하"])].assign(hi=lambda d: d.terc == "상")
        o["폭 상 − 하 (전체 기간 기준)"] = judge_sym(sub, rng, since=pd.Timestamp("2000-01-01"))
        o["폭 상 − 하 (최근 기준)"] = judge_sym(sub, rng)
        o["같은 폭 구간 안 최근 − 앞"] = {t: {"차이": diff_mean(x[x.terc == t].assign(hi=lambda d: d.per == "최근")),
                                       "CI": diff_ci(x[x.terc == t].assign(hi=lambda d: d.per == "최근"), rng)} for t in ("하", "중", "상")}
        o["같은 폭 구간 안 최근 − 앞 (전체)"] = {"차이": diff_mean(x.assign(hi=x.per == "최근")), "CI": diff_ci(x.assign(hi=x.per == "최근"), rng)}
        o["연속 손실 서술"] = {p: streaks(x[x.per == p]) for p in ("앞", "최근")}
        o["폭 분포(사건) 앞/최근 중앙"] = [round(float(x[x.per == p].B.median()), 3) for p in ("앞", "최근")]
        res[name] = o
    (results_dir() / "tail_regime.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
