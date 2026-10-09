"""9.165 알림 창 안에서는 신규 돌파 매수를 멈추는 브레이크 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_alarm_brake.py   → results/alarm_brake.json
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

from robust_eval import drop_top_weeks, robust_stats
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, ci, diff
from validate_mass_break_alarm import DOE, L_MAIN, T_MAIN, calendar, window
from v2_config import results_dir

COL = "E2 50일선|R"


def load() -> pd.DataFrame:
    b = pd.read_csv(results_dir() / "breakout_exits_events.csv", dtype={"code": str}, parse_dates=["entry_date"])
    b["R"] = b[COL]
    b["period"] = np.where(b.entry_date < SPLIT, "앞", np.where(b.entry_date < HALF, "최근1", "최근2"))
    reg = regime().shift(1)
    b["reg"] = reg.reindex(pd.DatetimeIndex(b.entry_date), method="pad").to_numpy()
    return b


def judge(x: pd.DataFrame, rng) -> dict:
    early = x.period == "앞"
    xe, xr = x[early], x[~early]
    j = {"앞": diff(xe), "최근": diff(xr), "최근 CI": ci(xr, rng), "최근1": diff(x[x.period == "최근1"]),
         "최근2": diff(x[x.period == "최근2"]), "상위1% 뺀 최근": diff(xr, True), "상위1주 뺀 최근": diff(drop_top_weeks(xr, 1))}
    allpos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
    j["판정"] = "검증됨" if allpos and j["최근 CI"][0] > 0 else ("약함" if allpos else "아님")
    return j


def one(b: pd.DataFrame, cal, nb, t: int, n: int, rng, full=False) -> dict:
    days, _ = window(cal, nb, t, n)
    x = b.assign(brake=b.entry_date.isin(days))
    x["hi"] = ~x.brake
    out = {"창 안 건수 앞/최근": [int((x.brake & (x.period == "앞")).sum()), int((x.brake & (x.period != "앞")).sum())],
           "주 판정(창 밖 − 창 안)": judge(x, rng)}
    if full:
        out["묶음"] = {f"{p} {'창 안' if br else '창 밖'}": robust_stats(x[(x.brake == br) & x.period.str.startswith(p)])
                     for p in ("앞", "최근") for br in (True, False)}
        out["창 안 주 수 앞/최근"] = [int(x[x.brake & (x.period == "앞")].entry_date.dt.to_period("W-FRI").nunique()),
                              int(x[x.brake & (x.period != "앞")].entry_date.dt.to_period("W-FRI").nunique())]
        out["장세별 건수"] = {k: int(v) for k, v in x.reg.value_counts().items()}
        out["R 합 창 안 앞/최근"] = [round(float(x[x.brake & (x.period == "앞")].R.sum()), 1), round(float(x[x.brake & (x.period != "앞")].R.sum()), 1)]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    b = load()
    cal, nb = calendar()
    res = {"돌파 사건": len(b), "주": one(b, cal, nb, T_MAIN, L_MAIN, rng, full=True),
           "DOE": {f"nb ≥ {t} · {n}일": one(b, cal, nb, t, n, rng) for t, n in DOE}}
    (results_dir() / "alarm_brake.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
