"""9.257 +5% 도달 기간 1 · 3 · 5 · 10일 — docs/검증/04_돌파.md 사전 등록 그대로. 9.256 사건표를 도달 간격으로 거른다.

  python research/validate_chase_5pct.py   (먼저)
  python research/validate_chase_speed.py  → results/chase_speed.json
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
from v2_config import results_dir

WS = (1, 3, 5, 10, 20)
REGS = ("전체", "상승장", "횡보·전환", "하락장")
BINS = [(0, 0, "당일"), (1, 2, "2 – 3일째"), (3, 4, "4 – 5일째"), (5, 9, "6 – 10일째"), (10, 19, "11 – 20일째")]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "chase_5pct_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.x == 0.05) & (d.exit == "30일선")]
    base = pd.read_csv(results_dir() / "exit_ma_grid_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    base = base[base["N"].astype(str) == "30(120일 상한)"]
    cols = ["code", "entry_date", "sp", "R"]

    def cell(z, cmp=False):
        j = judge(z[cols], rng)
        out = {"n": int(len(z)), "판정": j, "승률": round(float((z.net > 0).mean()), 3) if len(z) else None, "수익 배수": pf(z.R) if len(z) else None,
               "손절 비율": round(float(z.stopped.mean()), 3) if len(z) else None, "손절 폭%": round(float(z.sp.mean() * 100), 1) if len(z) else None,
               "거래당%": round(float(z.net.mean() * 100), 2) if len(z) else None, "이긴 평균%": round(float(z.net[z.net > 0].mean() * 100), 1) if len(z) else None}
        if cmp and len(z) >= 30:
            out["− 현행 돌파"] = judge_diff(z[cols], base[cols], rng)
        return out

    res = {}
    for mode in ("A 종가", "B 다음날 시가"):
        y0 = d[d["mode"] == mode]
        for w in WS:
            y = y0[y0.s_day <= w - 1]
            for rg in REGS:
                for rsn, z in (("전체", y), ("RS ≥ 70", y[y.rs >= 0.70])):
                    z = z if rg == "전체" else z[z.reg == rg]
                    c = cell(z, cmp=(rg == "상승장" and rsn == "RS ≥ 70"))
                    key = f"{mode} | {w}일 안 | {rg} | {rsn}"
                    res[key] = c
                    j, dv = c["판정"], c.get("− 현행 돌파") or {}
                    if mode == "A 종가" or rg in ("상승장", "횡보·전환"):
                        print(key, c["n"], j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"), j.get("상위1주 뺀 최근"), j.get("판정"),
                              "| 승률", c["승률"], "배수", c["수익 배수"], "손절", c["손절 비율"], "손절폭", c["손절 폭%"], "거래당", c["거래당%"], "이긴", c["이긴 평균%"],
                              "| 현행 대비", dv.get("앞"), dv.get("최근"), dv.get("최근 CI"), dv.get("판정"), flush=True)
        for lo, hi, lab in BINS:
            y = y0[(y0.s_day >= lo) & (y0.s_day <= hi)]
            for rg in REGS:
                z = y if rg == "전체" else y[y.reg == rg]
                c = cell(z)
                res[f"{mode} | 도달 {lab} | {rg}"] = c
                if mode == "A 종가":
                    j = c["판정"]
                    print("구간", lab, rg, c["n"], j.get("R 앞"), j.get("R 최근"), j.get("판정"), "| 승률", c["승률"], "배수", c["수익 배수"], "거래당", c["거래당%"], flush=True)
    (results_dir() / "chase_speed.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
