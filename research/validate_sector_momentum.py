"""9.228 강세 업종 지속 — 업종 단위 · 종목 선정 필터 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_sector_momentum.py   → results/sector_momentum.json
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
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT
from validate_industry_action import sectors
from validate_recover_sector import load_events
from validate_sector_cycle import START, rel
from validate_sector_rotation import sector_index
from v2_config import results_dir

LS, HS = (126, 63), (21, 63, 126)
REGS = ("전체", "상승장", "횡보·전환", "하락장")
KEYS = ["code", "entry_date", "sp", "R"]


def stat(x: pd.DataFrame, col: str = "R") -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        v = d[col].dropna()
        out[pn] = {"n": 0} if not len(v) else {"n": int(len(v)), "평균": round(float(v.mean()), 3), "양 비율": round(float((v > 0).mean()), 3), "PF": pf(v)}
    return out


def part_a(lv: pd.DataFrame, reg) -> dict:
    out = {}
    dates = lv.index[lv.index >= START]
    for L in LS:
        rows, prev = [], set()
        for i in range(0, len(dates), 21):
            t = lv.index.get_loc(dates[i])
            if t < L:
                continue
            past = (lv.iloc[t] - lv.iloc[t - L]).dropna()
            top = set(past[past >= past.quantile(0.8)].index)
            new = top - prev
            prev = top
            for H in HS:
                if t + 1 + H >= len(lv):
                    continue
                fut = (lv.iloc[t + 1 + H] - lv.iloc[t + 1]).dropna()
                ex = fut - fut.mean()
                rows.append({"code": "b", "entry_date": lv.index[t + 1], "sp": 1.0, "H": H, "reg": reg.get(lv.index[t]),
                             "R": float(ex[list(top & set(ex.index))].mean() * 100),
                             "R_new": float(ex[list(new & set(ex.index))].mean() * 100) if new & set(ex.index) else np.nan})
        d = pd.DataFrame(rows)
        res = {}
        for H in HS:
            for rg in REGS:
                x = d[(d.H == H) & ((d.reg == rg) | (rg == "전체"))]
                xn = x.dropna(subset=["R_new"]).assign(R=lambda z: z.R_new)
                res[f"H{H} · {rg}"] = {"강세 업종 초과": stat(x), "판정": judge(x[KEYS], np.random.default_rng(0)),
                                       "새로 강세 진입 초과": stat(xn), "새로 강세 판정": judge(xn[KEYS], np.random.default_rng(0))}
        out[f"L{L}"] = res
        print("A", L, {k: (v["강세 업종 초과"]["앞"].get("평균"), v["강세 업종 초과"]["최근"].get("평균"), v["판정"].get("판정"),
                           v["새로 강세 진입 초과"]["앞"].get("평균"), v["새로 강세 진입 초과"]["최근"].get("평균"), v["새로 강세 판정"].get("판정"))
                       for k, v in res.items() if "전체" in k or "횡보" in k}, flush=True)
    return out


def tag(ev: pd.DataFrame, date_col: str, lv: pd.DataFrame, grp: pd.Series) -> pd.DataFrame:
    rk = (lv - lv.shift(126)).rank(axis=1, pct=True)
    ev = ev.copy()
    ev["ind"] = ev.code.map(grp)
    pos = rk.index.searchsorted(ev[date_col]) - 1
    ev["sec_pct"] = [rk.iat[p, rk.columns.get_loc(k)] if p >= 0 and isinstance(k, str) and k in rk.columns else np.nan for p, k in zip(pos, ev.ind)]
    return ev.dropna(subset=["sec_pct"])


def part_b(lv: pd.DataFrame, grp: pd.Series, rng) -> dict:
    br = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str}).assign(code=lambda z: z.code.str.zfill(6))
    br = br[(br.reg == "상승장") & (br.rs >= 0.70)].assign(sp=lambda z: z.stop_pct)
    fe = load_events()
    fe["R"] = fe.net / fe.sp
    sets = {"상승장 RS ≥ 70 돌파": tag(br, "entry_date", lv, grp), "가짜 이탈 · 대량 복귀일": tag(fe[fe.ns >= 20], "entry_date", lv, grp),
            "가짜 이탈 · 비대량": tag(fe[fe.ns < 20], "entry_date", lv, grp)}
    out = {}
    for sn, x in sets.items():
        s, o = x[x.sec_pct >= 0.8], x[x.sec_pct < 0.8]
        out[sn] = {"강세 업종 사건": {"통계": stat(s), "판정": judge(s[KEYS], rng)}, "나머지": {"통계": stat(o)}, "강세 − 나머지": judge_diff(s[KEYS], o[KEYS], rng)}
        print("B", sn, len(s), len(o), out[sn]["강세 업종 사건"]["판정"].get("판정"), out[sn]["강세 − 나머지"].get("판정"), flush=True)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ind = sectors()
    ui, grp = sector_index(ind)
    lv = rel(ui).cumsum()
    res = {"업종 수": int(ui.shape[1]), "(A) 업종 단위": part_a(lv, regime()), "(B) 종목 선정 필터": part_b(lv, grp, rng)}
    (results_dir() / "sector_momentum.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
