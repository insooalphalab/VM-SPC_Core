"""9.270 하락장 매물 흡수를 매매 규칙으로 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_absorption_trade.py   → results/absorption_trade.json · results/absorption_trade_events.csv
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

from describe_2022_sideways_sim import sim
from rejudge_top_rules import judge, judge_diff
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST, HOLD, NEAR = 0.003, 20, 10


def pf(r: pd.Series):
    return round(float(r[r > 0].sum() / -r[r < 0].sum()), 2) if (r < 0).any() else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "flow_divergence_events.csv", dtype={"code": str}, parse_dates=["entry_date"])
    ev = ev[(ev.set == "A") & ev.reg.isin(["하락장", "횡보·전환"])].sort_values(["code", "entry_date"])
    mass = load_events()
    mass = mass[mass.ns >= 20]
    mass_by = {c: g.entry_date.sort_values().to_numpy() for c, g in mass.groupby("code")}
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx = b.index
        busy = {}
        for _, r in g.iterrows():
            i = idx.get_loc(r.entry_date)
            e = i + 1
            if e >= len(c) - 1 or e <= busy.get(r.grp, -1):
                continue
            stop = l[i]
            if not o[e] > stop:
                continue
            ret, j, why = sim(o, h, l, c, e, stop, np.inf)
            busy[r.grp] = j
            sp = max(1 - stop / o[e], 0.01)
            k = min(e + HOLD, len(c)) - 1
            md = mass_by.get(code, np.array([], dtype="datetime64[ns]"))
            near = bool(((md >= np.datetime64(idx[i])) & (md <= np.datetime64(idx[min(i + NEAR, len(idx) - 1)]))).any())
            rows.append({"code": code, "grp": r.grp, "reg": r.reg, "event_date": idx[i], "entry_date": idx[e], "sp": sp,
                         "R": (ret - COST) / sp, "net": ret - COST, "exit": why, "hold": j - e + 1,
                         "net_nostop": c[k] / o[e] - 1 - COST, "near_mass": near})
    t = pd.DataFrame(rows)
    t.to_csv(results_dir() / "absorption_trade_events.csv", index=False, encoding="utf-8-sig")

    def desc(x: pd.DataFrame) -> dict:
        return {"n": int(len(x)), "승률": round(float((x.R > 0).mean()), 3), "평균 R": round(float(x.R.mean()), 2), "수익 배수": pf(x.R),
                "평균 순수익%": round(float(x.net.mean()) * 100, 2), "손절 없이 20일 순수익%": round(float(x.net_nostop.mean()) * 100, 2),
                "손절 거리%": round(float(x.sp.mean()) * 100, 1), "청산": x.exit.value_counts(normalize=True).round(2).to_dict()}

    res = {}
    for g in ("하락장", "횡보·전환"):
        x = t[t.reg == g]
        a, s = x[x.grp == "흡수"], x[x.grp == "순매도"]
        cell = {"흡수": desc(a), "흡수 판정": judge(a, rng), "순매도": desc(s), "흡수 − 순매도": judge_diff(a, s, rng),
                "대량 복귀일 겹침": desc(a[a.near_mass]), "겹치지 않는 흡수": desc(a[~a.near_mass]), "겹치지 않는 흡수 판정": judge(a[~a.near_mass], rng)}
        res[g] = cell
        print(g, json.dumps(cell, ensure_ascii=False, default=str), flush=True)
    (results_dir() / "absorption_trade.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
