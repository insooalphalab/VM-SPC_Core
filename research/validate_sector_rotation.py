"""9.226 섹터 로테이션 — 약세 섹터 역추세 · 가짜 이탈 종목 선정 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_sector_rotation.py   → results/sector_rotation.json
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

from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, clean
from validate_industry_action import sectors
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HOLD, STEP, COST, Q = 20, 5, 0.003, 0.2
LOOKS = (20, 10, 60)
REGS = ("상승장", "횡보·전환", "하락장")


def sector_index(ind) -> tuple[pd.DataFrame, pd.Series]:
    closes = {}
    for c in validation_codes():
        if c not in ind:
            continue
        b = load_bars(LONG_HISTORY, c)
        if b is not None and len(b) >= 400:
            closes[c] = clean(b)["close"]
    ret = pd.DataFrame({c: s.pct_change() for c, s in closes.items()}).sort_index()
    grp = pd.Series({c: ind[c] for c in ret.columns})
    keep = grp.value_counts()[lambda s: s >= 5].index
    sec = pd.DataFrame({k: ret[grp[grp == k].index].mean(axis=1) for k in keep})
    return (1 + sec.fillna(0)).cumprod(), grp


def stat(x: pd.DataFrame, col: str) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        v = d[col].dropna()
        out[pn] = {"n": 0} if not len(v) else {"n": int(len(v)), "평균%": round(float(v.mean() * 100 if col != "R" else v.mean()), 3),
                                                "중앙": round(float(v.median() * (100 if col != "R" else 1)), 3), "양 비율": round(float((v > 0).mean()), 3),
                                                **({"PF": pf(v)} if col == "R" else {})}
    return out


def part_a(idx_c: pd.DataFrame, reg) -> dict:
    out = {}
    dates = idx_c.index[idx_c.index >= "2016-03-01"]
    for L in LOOKS:
        rows = []
        for i in range(0, len(dates) - HOLD - 1, STEP):
            t = idx_c.index.get_loc(dates[i])
            if t < L:
                continue
            past = idx_c.iloc[t] / idx_c.iloc[t - L] - 1
            fut = idx_c.iloc[t + 1 + HOLD] / idx_c.iloc[t + 1] - 1
            ok = past.notna() & fut.notna()
            past, fut = past[ok], fut[ok]
            lo, hi = past <= past.quantile(Q), past >= past.quantile(1 - Q)
            rows.append({"entry_date": idx_c.index[t + 1], "reg": reg.get(idx_c.index[t]), "code": "basket",
                         "weak": float(fut[lo].mean() - fut.mean()) - COST, "strong": float(fut[hi].mean() - fut.mean()) - COST,
                         "weak_abs": float(fut[lo].mean()) - COST, "all": float(fut.mean())})
        d = pd.DataFrame(rows)
        res = {}
        for rg in REGS:
            x = d[d.reg == rg]
            f = lambda col: pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x[col] * 100})
            res[rg] = {"약세 초과": stat(x, "weak"), "강세 초과": stat(x, "strong"), "약세 절대": stat(x, "weak_abs"), "전체 평균": stat(x, "all"),
                       "약세 초과 판정": judge(f("weak"), np.random.default_rng(0)), "강세 초과 판정": judge(f("strong"), np.random.default_rng(0))}
        out[f"L{L}"] = res
        print("A", L, {rg: (res[rg]["약세 초과"]["앞"].get("평균%"), res[rg]["약세 초과"]["최근"].get("평균%"), res[rg]["약세 초과 판정"].get("판정"),
                            res[rg]["강세 초과"]["최근"].get("평균%")) for rg in REGS}, flush=True)
    return out


def part_b(idx_c: pd.DataFrame, grp: pd.Series, rng) -> dict:
    ev = load_events()
    ev["R"] = ev.net / ev.sp
    ev["ind"] = ev.code.map(grp)
    past = idx_c / idx_c.shift(20) - 1
    rk = past.rank(axis=1, pct=True)
    ev["sec_pct"] = [rk.at[d, k] if d in rk.index and isinstance(k, str) and k in rk.columns else np.nan for d, k in zip(ev.rec_date, ev.ind)]
    ev = ev.dropna(subset=["sec_pct"])
    keys = ["code", "entry_date", "sp", "R"]
    out = {"사건": int(len(ev))}
    for sn, m in (("주: 횡보·전환 비대량", (ev.reg == "횡보·전환") & (ev.ns < 20)), ("참고: 하락장 비대량", (ev.reg == "하락장") & (ev.ns < 20)),
                  ("참고: 대량 복귀일", ev.ns >= 20)):
        x = ev[m]
        w, r = x[x.sec_pct <= Q], x[x.sec_pct > Q]
        s_ = x[x.sec_pct >= 1 - Q]
        out[sn] = {"약세 섹터": {"통계": stat(w, "R"), "판정": judge(w[keys], rng)}, "나머지": {"통계": stat(r, "R")}, "강세 섹터(참고)": {"통계": stat(s_, "R")},
                   "약세 − 나머지": judge_diff(w[keys], r[keys], rng)}
        print("B", sn, len(w), out[sn]["약세 섹터"]["판정"].get("판정"), out[sn]["약세 − 나머지"].get("판정"), flush=True)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ind = sectors()
    idx_c, grp = sector_index(ind)
    print("섹터", idx_c.shape[1], flush=True)
    res = {"섹터 수": int(idx_c.shape[1]), "(A) 섹터 역추세": part_a(idx_c, regime()), "(B) 가짜 이탈 종목 선정": part_b(idx_c, grp, rng)}
    (results_dir() / "sector_rotation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
