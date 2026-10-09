"""9.251 돌파 청산 이평선 20 – 120일 — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_exit_ma_grid.py   → results/exit_ma_grid.json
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
from validate_breakout_exits import simulate
from validate_position_sizing import account, paths
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
SPLIT = pd.Timestamp("2021-06-01")
NS = (20, 30, 40, 50, 60, 80, 100, 120)
CAP = 250


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "entry_trigger_events_rs.csv", parse_dates=["entry_date"], dtype={"code": str})
    ev = ev[ev.trig == "A 박스 돌파"].copy()
    ev["code"] = ev.code.str.zfill(6)
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        mas = {n: pd.Series(c).rolling(n).mean().to_numpy() for n in NS}
        for d in g.entry_date:
            e = int(b.index.searchsorted(d))
            t = e - 1
            stop0 = c[t] - atr[t]
            sp = max(1 - stop0 / o[e], 0.01)
            for n in NS:
                for cap in ((CAP, 120) if n in (30, 50) else (CAP,)):
                    ret, hold = simulate(o, h, l, c, mas[n], atr, e, stop0, (n, None, False, None, False, cap))
                    rows.append({"code": code, "entry_date": d, "N": n if cap == CAP else f"{n}(120일 상한)", "net": ret - COST, "R": (ret - COST) / sp, "sp": sp, "hold": hold})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "exit_ma_grid_events.csv", index=False)     # 30일선(120일 상한) = 2026-10-08부터 현행 규칙 — build_winrate_table 이 읽음
    print("거래", d.groupby("N").size().to_dict(), flush=True)
    base = d[d.N == 50]
    res = {}
    for n in list(NS) + ["30(120일 상한)", "50(120일 상한)"]:
        x = d[d.N == n].reset_index(drop=True)
        j = judge(x[["code", "entry_date", "sp", "R"]], rng)
        diff = judge_diff(x[["code", "entry_date", "sp", "R"]], base[["code", "entry_date", "sp", "R"]], rng) if n != 50 else None
        cell = {"판정": j, "− 50일선": diff, "승률": round(float((x.net > 0).mean()), 3), "수익 배수": pf(x.R), "평균 보유일": round(float(x.hold.mean()), 1)}
        for pn, y in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
            y = y.reset_index(drop=True)
            cal, pth = paths(y)
            a = account(cal, pth, np.ones(len(y)), rng.permutation(len(y)))
            cell[pn] = {"R": round(float(y.R.mean()), 3), "보유일당 수익%": round(float(y.net.mean() / y.hold.mean() * 100), 4),
                        "계좌 연수익": round(a["연수익"], 4), "계좌 낙폭": round(a["낙폭"], 4), "연수익÷낙폭": round(a["연수익÷낙폭"], 3), "평균 노출": round(a["평균 노출"], 3)}
        res[str(n)] = cell
        dd = diff or {}
        print(n, "R", cell["앞"]["R"], cell["최근"]["R"], "판정", j.get("판정"), "| −50", dd.get("앞"), dd.get("최근"), dd.get("최근 CI"), dd.get("판정"),
              "| 일당%", cell["앞"]["보유일당 수익%"], cell["최근"]["보유일당 수익%"], "| 계좌", cell["앞"]["계좌 연수익"], cell["앞"]["계좌 낙폭"], cell["앞"]["연수익÷낙폭"],
              "/", cell["최근"]["계좌 연수익"], cell["최근"]["계좌 낙폭"], cell["최근"]["연수익÷낙폭"], "| 승률", cell["승률"], "배수", cell["수익 배수"], "보유", cell["평균 보유일"], flush=True)
    (results_dir() / "exit_ma_grid.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
