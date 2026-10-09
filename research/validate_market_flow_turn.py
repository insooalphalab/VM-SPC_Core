"""9.248 시장 외국인 현물 · 비차익 프로그램 급전환(선물 포지션 대리) — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_market_flow_turn.py   → results/market_flow_turn.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from rejudge_top_rules import judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import START
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    k = load_bars(LONG_HISTORY, "069500")
    o, c = k["open"], k["close"]
    idx = k.index
    lo60, hi60 = c.rolling(60).min(), c.rolling(60).max()
    low3 = c <= lo60 + (hi60 - lo60) / 3
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    prg = pd.read_csv(data_dir() / "_market" / "program_kospi.csv", dtype={"date": str})
    ser = {"외국인 현물": inv.set_index(pd.to_datetime(inv.date, format="%Y%m%d"))["foreign_amt"],
           "비차익 프로그램": prg.set_index(pd.to_datetime(prg.date, format="%Y%m%d"))["nabt_net"]}
    mass = {pd.Timestamp(d) for d in json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8"))}   # 9.152 · 9.153
    fwd = {h: (c.shift(-h) / o.shift(-1) - 1) * 100 for h in (10, 20)}
    weak = pd.Series(reg.reindex(idx).isin(["횡보·전환", "하락장"]).to_numpy(), index=idx)
    cond = weak & low3
    res = {"대량 복귀일 목록 수": len(mass)}
    for nm, s in ser.items():
        s = s[~s.index.duplicated()].reindex(idx)
        s5 = s.rolling(5).sum()
        z = (s5 - s5.rolling(250, min_periods=200).mean()) / s5.rolling(250, min_periods=200).std()
        trig = cond & (z >= 2) & (z.shift(5) <= 0)
        ev, last = [], -10 ** 9
        for i in np.flatnonzero(trig.to_numpy()):
            if idx[i] < START or i + 21 >= len(idx) or i - last < 20:
                continue
            last = i
            ev.append(idx[i])
        base_days = [d for d, ok in cond.items() if ok and d >= START and idx.get_loc(d) + 21 < len(idx)]
        cell = {"사건 수": len(ev), "사건일": [str(d.date()) for d in ev]}
        for h in (20, 10):
            fa = pd.DataFrame({"code": "K", "entry_date": [idx[idx.get_loc(d) + 1] for d in ev], "sp": 1.0, "R": [fwd[h][d] for d in ev]})
            fb = pd.DataFrame({"code": "K", "entry_date": [idx[idx.get_loc(d) + 1] for d in base_days], "sp": 1.0, "R": [fwd[h][d] for d in base_days]})
            cell[f"{h}일"] = {"사건 평균%": round(float(fa.R.mean()), 2) if len(fa) else None, "기준선 평균%": round(float(fb.R.mean()), 2),
                             "사건 상승 비율": round(float((fa.R > 0).mean()), 2) if len(fa) else None, "차이": judge_diff(fa, fb, rng) if len(fa) >= 5 else None}
        near = [d for d in ev if any(abs((d - mdd).days) <= 7 for mdd in mass)]
        cell["대량 복귀일 7일 안 겹침"] = len(near)
        cell["사건별 20일 %"] = {str(d.date()): round(float(fwd[20][d]), 2) for d in ev}
        res[nm] = cell
        d = cell["20일"]["차이"] or {}
        print("9.248", nm, "사건", len(ev), "20일", cell["20일"]["사건 평균%"], "기준선", cell["20일"]["기준선 평균%"], "상승", cell["20일"]["사건 상승 비율"],
              "| 차이", d.get("앞"), d.get("최근"), d.get("최근 CI"), d.get("판정"), "| 대량 복귀일 겹침", len(near), flush=True)
        print("   ", cell["사건별 20일 %"], flush=True)
    (results_dir() / "market_flow_turn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
