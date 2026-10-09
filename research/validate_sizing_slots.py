"""9.146 서술: 칸 수(5 · 8 · 10 · 15)별 S1 계좌 — 운영 가능한 동시 보유 종목 수를 본다."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_position_sizing as vps  # noqa: E402
from validate_sideways_breakout import results_dir  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    d = pd.read_csv(results_dir() / "loss_tail_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    k = float(d.loc[d.entry_date < vps.SPLIT, "sp"].median())
    res = {}
    for per, ev in (("앞", d[d.entry_date < vps.SPLIT]), ("최근", d[d.entry_date >= vps.SPLIT])):
        ev = ev.reset_index(drop=True)
        cal, pth = vps.paths(ev)
        sp = ev.sp.to_numpy()
        res[per] = {}
        for slots in (5, 8, 10, 15):
            vps.SLOTS = slots
            rows = []
            for sd in range(20):
                order = np.random.default_rng(100 + sd).permutation(len(ev))
                rows.append({"S0": vps.account(cal, pth, np.ones(len(ev)), order), "S1": vps.account(cal, pth, np.minimum(1, k / sp), order)})
            o = {}
            for t in ("S0", "S1"):
                g = lambda key: np.array([r[t][key] for r in rows])
                q = lambda a: [round(float(np.median(a)), 4), round(float(a.min()), 4), round(float(a.max()), 4)]
                o[t] = {"연수익": q(g("연수익")), "낙폭": q(g("낙폭")), "연수익÷낙폭": q(g("연수익÷낙폭")), "평균 보유": round(float(g("평균 보유 종목 수").mean()), 2),
                        "보유 95%": float(np.median(g("보유 종목 수 95%"))), "최대 보유": float(g("최대 보유 종목 수").max()), "진입": int(np.median(g("진입"))),
                        "한 종목 최대 손실": round(float(np.median(g("한 종목 최대 손실"))), 4)}
            res[per][slots] = o
    (results_dir() / "sizing_slots.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for per in res:
        for sl, o in res[per].items():
            for t, v in o.items():
                print(per, sl, t, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
