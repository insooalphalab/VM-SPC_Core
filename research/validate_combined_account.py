"""9.178 RS 70 돌파(상승장) + 대량 복귀일 합친 15칸 계좌 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_combined_account.py   → results/combined_account.json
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

import validate_position_sizing as vps
from rejudge_top_rules import read
from validate_fail_doe_market import K, SPLIT
from validate_net_account import breakout_stops
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HALF = pd.Timestamp("2024-01-01")
N_SHUF = 30
PERIODS = {"앞": (None, SPLIT), "최근": (SPLIT, None), "최근1": (SPLIT, HALF), "최근2": (HALF, None), "전체": (None, None)}


def cut(x, lo, hi):
    m = pd.Series(True, index=x.index)
    if lo is not None:
        m &= x.entry_date >= lo
    if hi is not None:
        m &= x.entry_date < hi
    return x[m].reset_index(drop=True)


def run(x, rng, label):
    if len(x) < 5:
        return {"n": len(x)}
    cal, pth = vps.paths(x)
    d = x.entry_date.to_numpy().astype("int64")
    order = np.lexsort((x.sp.to_numpy(), d))
    mult = np.minimum(1, K / x.sp.to_numpy())
    a = vps.account(cal, pth, mult, order, detail=True)
    u = vps.account(cal, pth, np.ones(len(x)), order, detail=True)
    sh = [vps.account(cal, pth, mult, np.lexsort((rng.random(len(x)), d)), detail=True)["총수익"] for _ in range(N_SHUF)]
    keys = ("총수익", "연수익", "낙폭", "연수익÷낙폭", "평균 노출", "슬롯 가득 일수 비율", "진입", "슬롯 부족으로 못 산 사건")
    out = {"n 사건": len(x), "K/손절": {k: round(float(a[k]), 4) for k in keys},
           "균등": {k: round(float(u[k]), 4) for k in ("총수익", "낙폭", "연수익÷낙폭")},
           "무작위 순서 총수익 중앙 [5, 95]": [round(float(np.median(sh)), 4), round(float(np.quantile(sh, .05)), 4), round(float(np.quantile(sh, .95)), 4)]}
    if "area" in x:
        ent = x.iloc[a["진입 목록"]]
        out["진입 영역"] = ent.area.value_counts().to_dict()
        out["사건 영역"] = x.area.value_counts().to_dict()
        out["못 산 영역"] = (x.area.value_counts() - ent.area.value_counts()).fillna(x.area.value_counts()).astype(int).to_dict()
    print(label, out["K/손절"], flush=True)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events()
    B = ev[ev.ns >= 20][["code", "entry_date", "R", "sp", "net", "hold"]].copy()
    B["area"] = "B 대량 복귀일"
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    sp = read("spring_breakout_events")
    ex = ex.merge(sp[["code", "entry_date", "depth"]], on=["code", "entry_date"])
    ex = breakout_stops(ex.dropna(subset=["R"]))
    A = ex[["code", "entry_date", "R", "sp", "net", "hold"]].copy()
    A["area"] = "A RS70 돌파"
    both = pd.concat([A, B], ignore_index=True).sort_values("entry_date").reset_index(drop=True)
    res = {"사건": {"A": len(A), "B": len(B)}}
    dup = both.groupby(["code", "entry_date"]).size()
    res["같은 종목 · 같은 날 겹침"] = int((dup > 1).sum())
    k = load_bars(LONG_HISTORY, "069500")["close"]
    for per, (lo, hi) in PERIODS.items():
        res[per] = {}
        for nm, x in (("A", A), ("B", B), ("C", both)):
            res[per][nm] = run(cut(x, lo, hi), rng, f"{per} {nm}")
        t0 = both.entry_date.min()
        kk = k[(k.index >= (lo or t0)) & (k.index < (hi or k.index[-1] + pd.Timedelta(days=1)))]
        yrs = (kk.index[-1] - kk.index[0]).days / 365.25
        res[per]["KODEX200 보유"] = {"총수익": round(float(kk.iloc[-1] / kk.iloc[0] - 1), 4), "낙폭": round(float((kk / kk.cummax() - 1).min()), 4), "연수익": round(float((kk.iloc[-1] / kk.iloc[0]) ** (1 / yrs) - 1), 4)}
    (results_dir() / "combined_account.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
