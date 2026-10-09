"""9.168 규칙들이 "시장 동시 신호" 하나로 설명되는가 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_common_cause.py   → results/common_cause.json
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
from rejudge_top_rules import judge_diff, read
from robust_eval import drop_top_weeks, weekly
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, ci as diff_ci, diff as diff_mean
from validate_group_rise import daily_ret, measures, sec_key, u_days
from validate_industry_action import sectors
from validate_new_swing import all_bars
from validate_recover_sector import load_events
from v2_config import results_dir

MIN_N, MIN_WEEKS = 30, 8


def cell(x: pd.DataFrame) -> dict:
    r, e = x[x.entry_date >= SPLIT], x[x.entry_date < SPLIT]
    return {"n 앞/최근": [int(len(e)), int(len(r))], "R 앞": round(float(e.R.mean()), 2) if len(e) else None, "R 최근": round(float(r.R.mean()), 2) if len(r) else None,
            "승률 최근": round(float((r.R > 0).mean()), 2) if len(r) else None, "주 수 최근": int(len(weekly(r))) if len(r) else 0}


def judge_pos(a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    ra, rb = a[a.entry_date >= SPLIT], b[b.entry_date >= SPLIT]
    if len(ra) < MIN_N or len(rb) < MIN_N or len(weekly(ra)) < MIN_WEEKS:
        return {"판정": "표본 부족", "최근 건수 영역/대조": [len(ra), len(rb)], "영역 최근 주 수": len(weekly(ra)) if len(ra) else 0}
    return judge_diff(a, b, rng)


def judge_sym(x: pd.DataFrame, rng, since=SPLIT) -> dict:
    """x.hi 신호 − 비신호. 최근 차이 부호 방향으로 5개 지표가 모두 같고 CI가 0을 배제하면 검증됨."""
    r = x[x.entry_date >= since]
    if len(weekly(r[r.hi])) < MIN_WEEKS or len(r[r.hi]) < MIN_N:
        return {"판정": "표본 부족", "신호 최근 건수": int(r.hi.sum()), "신호 최근 주 수": len(weekly(r[r.hi])) if r.hi.any() else 0}
    j = {"앞": diff_mean(x[x.entry_date < SPLIT]), "최근": diff_mean(r), "최근 CI": diff_ci(r, rng),
         "최근1": diff_mean(r[r.entry_date < HALF]), "최근2": diff_mean(r[r.entry_date >= HALF]),
         "상위1% 뺀 최근": diff_mean(r, True), "상위1주 뺀 최근": diff_mean(drop_top_weeks(r, 1))}
    s = 1 if j["최근"] > 0 else -1
    same = all(s * j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
    lo, hi = j["최근 CI"]
    ci_ok = lo > 0 if s > 0 else hi < 0
    j["판정"] = (f"검증됨({'+' if s > 0 else '−'})" if same and ci_ok else "약함" if same else "아님")
    return j


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime().shift(1)

    ev = load_events()
    m_entry = set(ev.loc[ev.ns >= 20, "entry_date"])
    ss = read("fail_strong_day_events")
    ss["reg"] = reg.reindex(pd.DatetimeIndex(ss.entry_date), method="pad").to_numpy()
    ss = ss[ss.reg == "횡보·전환"]
    fund = read("fail_fundamental_events")
    pairs = {"2 횡보·전환 T² 동반 − T² 없음": (ss[ss.t2], ss[~ss.t2]),
             "5 PBR 하위 10% − 나머지": (fund[fund.pbr_low == 1], fund[fund.pbr_low != 1])}
    res = {"A 가짜 이탈": {}}
    for name, (a, b) in pairs.items():
        am, bm = a.entry_date.isin(m_entry), b.entry_date.isin(m_entry)
        res["A 가짜 이탈"][name] = {
            "2×2": {"영역 · M": cell(a[am]), "영역 · 비M": cell(a[~am]), "대조 · M": cell(b[bm]), "대조 · 비M": cell(b[~bm])},
            "(i) 비M끼리 차이": judge_pos(a[~am], b[~bm], rng),
            "(ii) M끼리 차이(서술)": judge_pos(a[am], b[bm], rng),
            "전체 차이(참고)": judge_pos(a, b, rng)}

    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    bars = all_bars()
    r = daily_ret(bars)
    cal = r.index
    m, ind = sector_map.load(), sectors()
    secs = pd.Series({c: sec_key(c, m, ind) for c in bars}).dropna()
    ex["sec"] = ex.code.map(secs)
    ex = ex.dropna(subset=["sec"]).copy()
    pos = cal.searchsorted(ex.entry_date.to_numpy())
    ex["bday"] = cal[pos - 1]
    sb = ex.groupby("bday").sec.nunique()
    sb = sb[sb.index >= pd.Timestamp("2016-01-01")]
    res["B 돌파"] = {"사건": len(ex), "돌파 사건 있는 날": len(sb), "SB 분포(50 · 90 · 95%)": [float(sb.quantile(q)) for q in (.5, .9, .95)]}
    u1 = u_days(measures(r, secs), "U1", 0.02, 0.05)

    def run(flag_days: set, tag: str, full=False) -> dict:
        x = ex.assign(hi=ex.bday.isin(flag_days))
        out = {"신호일 수": len(flag_days), "신호 사건 앞/최근": [int((x.hi & (x.entry_date < SPLIT)).sum()), int((x.hi & (x.entry_date >= SPLIT)).sum())],
               "판정(신호 − 비신호)": judge_sym(x, rng)}
        if full:
            out["묶음"] = {f"{'신호' if h else '비신호'} {p}": {**cell(x[(x.hi == h) & ((x.entry_date < SPLIT) if p == '앞' else (x.entry_date >= SPLIT))])} for h in (True, False) for p in ("앞", "최근")}
        return out

    main_cut = sb.quantile(0.90)
    res["B 돌파"]["주: SB 상위 10%"] = run(set(sb.index[sb >= main_cut]), "main", full=True)
    res["B 돌파"]["DOE"] = {f"SB 상위 {t:.0%}": run(set(sb.index[sb >= sb.quantile(1 - t)]), "doe") for t in (0.05, 0.20)}
    res["B 돌파"]["DOE"]["U1 단체 상승일"] = run(set(u1), "u1")
    (results_dir() / "common_cause.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
