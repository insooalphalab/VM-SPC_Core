"""9.167 기대값 순위 상위 영역 재판정 — 같은 사건표를 현재 기준(두 기간 · 최근 두 반쪽 · 블록 CI · 상위 1% · 상위 1주 보정)으로 다시 본다.

  python research/rejudge_top_rules.py   → results/rejudge_top_rules.json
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

import validate_box as vb
from robust_eval import drop_top_weeks, weekly
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, ci as diff_ci, diff as diff_mean
from validate_recover_sector import load_events
from v2_config import results_dir

MIN_WEEKS = 8


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(results_dir() / f"{name}.csv", dtype={"code": str}, parse_dates=["entry_date"])


def block_ci(x: pd.DataFrame, rng) -> list[float]:
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.R.sum(), len(y)) for _, y in x.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def pf(r: pd.Series) -> float | None:
    loss = -r[r < 0].sum()
    return round(float(r[r > 0].sum() / loss), 2) if loss > 0 else None


def judge(x: pd.DataFrame, rng) -> dict:
    x = x.dropna(subset=["R"])
    e, r = x[x.entry_date < SPLIT], x[x.entry_date >= SPLIT]
    r1, r2 = r[r.entry_date < HALF], r[r.entry_date >= HALF]
    out = {"n 앞/최근": [len(e), len(r)]}
    if len(r) < 30:
        return {**out, "판정": "표본 부족"}
    w = weekly(r)
    t1, t99 = drop_top_weeks(r, 1), r[r.R < r.R.quantile(0.99)]
    ci = block_ci(r, rng)
    m = lambda d: round(float(d.R.mean()), 2) if len(d) else None
    out.update({"R 앞": m(e), "R 최근1": m(r1), "R 최근2": m(r2), "R 최근": m(r), "최근 CI": ci,
                "상위1% 뺀 최근": m(t99), "상위1주 뺀 최근": m(t1), "주 균등 R": round(float(w["mean"].mean()), 2),
                "승률(R>0)": round(float((r.R > 0).mean()), 2), "수익 배수": pf(r.R),
                "이긴 R": round(float(r.R[r.R > 0].mean()), 2), "진 R": round(float(r.R[r.R < 0].mean()), 2),
                "주 수": int(len(w)), "사건/주": round(float(len(r) / len(w)), 1),
                "최고 1주 R 합 비중": round(float(w["sum"].max() / w["sum"].sum()), 2) if w["sum"].sum() > 0 else None})
    if "sp" in r:
        out["평균 손절 거리"] = round(float(r.sp.mean()), 3)
    if not len(t1):
        out["판정"] = "표본 부족(주 수)"
        return out
    pos = all(v is not None and v > 0 for v in (out["R 최근1"], out["R 최근2"], out["상위1% 뺀 최근"], out["상위1주 뺀 최근"], out["주 균등 R"]))
    ci_ok, early_ok = ci[0] > 0, (out["R 앞"] or 0) > 0
    out["판정"] = "검증됨" if pos and ci_ok and early_ok else "최근경향" if pos and ci_ok else "약함" if pos else "아님"
    return out


def judge_diff(a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    x = pd.concat([a.assign(hi=True), b.assign(hi=False)]).dropna(subset=["R"])
    e, r = x[x.entry_date < SPLIT], x[x.entry_date >= SPLIT]
    j = {"앞": diff_mean(e), "최근": diff_mean(r), "최근 CI": diff_ci(r, rng), "최근1": diff_mean(r[r.entry_date < HALF]),
         "최근2": diff_mean(r[r.entry_date >= HALF]), "상위1% 뺀 최근": diff_mean(r, True), "상위1주 뺀 최근": diff_mean(drop_top_weeks(r, 1))}
    pos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
    j["판정"] = ("검증됨" if j["앞"] > 0 else "최근경향") if pos and j["최근 CI"][0] > 0 else ("약함" if pos else "아님")
    return j


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime().shift(1)

    ev = load_events()
    ev["mass"] = ev.ns >= 20
    ss = read("fail_strong_day_events")
    ss["reg"] = reg.reindex(pd.DatetimeIndex(ss.entry_date), method="pad").to_numpy()
    cup = read("base_patterns_events")
    cup = cup[cup.pattern == "1 컵앤핸들"]
    sp = read("spring_breakout_events")
    fund = read("fail_fundamental_events")
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    ex = ex.merge(sp[["code", "entry_date"]], on=["code", "entry_date"])

    sets = {
        "1 대량 복귀일 가짜 이탈 (횡보·하락)": ev[ev.mass],
        "1a  └ 횡보·전환": ev[ev.mass & (ev.reg == "횡보·전환")],
        "1b  └ 하락장": ev[ev.mass & (ev.reg == "하락장")],
        "1c 대조: 그 밖의 날 복귀 (횡보·하락)": ev[~ev.mass],
        "2 횡보·전환 T² 동반 가짜 이탈": ss[(ss.reg == "횡보·전환") & ss.t2],
        "2c 대조: 횡보·전환 T² 없는 가짜 이탈": ss[(ss.reg == "횡보·전환") & ~ss.t2],
        "3 컵앤핸들 (상승장)": cup[cup.reg == "상승장"],
        "4 스프링 뒤 돌파 (상승장 · RS 70↑)": sp[sp.depth.notna()],
        "4c 대조: 스프링 없는 돌파": sp[sp.depth.isna()],
        "5 가짜 이탈 × PBR 5년 밴드 하위 10%": fund[fund.pbr_low == 1],
        "5c 대조: 나머지 가짜 이탈": fund[fund.pbr_low != 1],
        "6 상승장 RS 70 돌파 (50일선 청산, 현행)": ex,
    }
    res = {k: judge(v, rng) for k, v in sets.items()}
    pairs = {"1 − 1c": ("1 대량 복귀일 가짜 이탈 (횡보·하락)", "1c 대조: 그 밖의 날 복귀 (횡보·하락)"),
             "2 − 2c": ("2 횡보·전환 T² 동반 가짜 이탈", "2c 대조: 횡보·전환 T² 없는 가짜 이탈"),
             "3 − 6": ("3 컵앤핸들 (상승장)", "6 상승장 RS 70 돌파 (50일선 청산, 현행)"),
             "4 − 4c": ("4 스프링 뒤 돌파 (상승장 · RS 70↑)", "4c 대조: 스프링 없는 돌파"),
             "5 − 5c": ("5 가짜 이탈 × PBR 5년 밴드 하위 10%", "5c 대조: 나머지 가짜 이탈")}
    res["대조 대비 차이(R)"] = {k: judge_diff(sets[a], sets[b], rng) for k, (a, b) in pairs.items()}
    (results_dir() / "rejudge_top_rules.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
