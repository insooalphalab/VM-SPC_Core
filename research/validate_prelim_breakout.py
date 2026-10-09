"""잠정실적 공시 직후 돌파 — 9.124를 실제 발표일로 — docs/검증/04_돌파.md 9.126 사전 등록 그대로.

  python research/validate_prelim_breakout.py   → results/prelim_breakout.json
  (먼저 validate_fundamental_breakout.py · dart_events/collect.py --validation-prelim)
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

import validate_rebreakout as vr
from build_winrate_table import pf
from client import dart_dir
from growth import table
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
T = 0.15


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "fundamental_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    pr = pd.read_csv(dart_dir() / "prelim.csv", dtype=str)
    nm = pr.report_nm.str.replace(r"\s+", "", regex=True)
    pr = pr[~nm.str.contains("자회사|월별")].assign(dt=lambda z: pd.to_datetime(z.rcept_dt, format="%Y%m%d"))
    k = pr.dt.dt.year * 4 + (pr.dt.dt.month - 1) // 3 + 1 - 1          # 발표 직전에 끝난 분기(table 의 k = 연도 × 4 + 분기)
    pr = pr.assign(k=k).sort_values("dt").drop_duplicates(["stock_code", "k"])
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    op = table(fin, "op")
    rows = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        p = pr[pr.stock_code == code]
        ot = op.get(code)
        for i, x in g.iterrows():
            e = int(b.index.searchsorted(x.entry_date))
            t = e - 1
            row = {"i": i}
            known = p[p.dt <= b.index[t]]
            if not known.empty and ot is not None:
                last = known.iloc[-1]
                row["days_prelim"] = int(t - b.index.searchsorted(last["dt"]))
                k = int(last.k)
                cur, prev = ot["value"].get(k), ot["value"].get(k - 4)
                if cur is not None and prev is not None and pd.notna(cur) and pd.notna(prev):
                    row["op_good_p"] = bool(cur > 0 and (prev <= 0 or cur / prev - 1 >= 0.20))
            rows.append(row)
    d = d.join(pd.DataFrame(rows).set_index("i"))
    d.to_csv(results_dir() / "prelim_breakout_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    excl = lambda q_: q_[1] > 0 or q_[2] < 0
    cut = d.R.quantile(0.99)
    desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                      "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None}

    def comp(a, b_, ci=True):
        if ci and min(len(per(a, OLD, SPLIT)), len(per(a, SPLIT, END))) >= 30:
            o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng)
            r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng)
        else:
            o_ = (float(per(a, OLD, SPLIT).R.mean() - per(b_, OLD, SPLIT).R.mean()), np.nan, np.nan)
            r2 = (float(per(a, SPLIT, END).R.mean() - per(b_, SPLIT, END).R.mean()), np.nan, np.nan)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        return o_, r2, h1, h2

    def judge(win: int):
        x = d[d.days_prelim.notna() & d.op_good_p.notna()]
        m = (x.days_prelim <= win) & (x.op_good_p == True)
        a, b_ = x[m], x[x.days_prelim > 10]
        o_, r2, h1, h2 = comp(a, b_)
        if not np.isfinite(o_[1]):
            v = "표본 부족"
        elif abs(r2[0]) >= T and abs(o_[0]) >= T and np.sign(o_[0]) == np.sign(r2[0]) and excl(o_) and excl(r2):
            v = "검증됨"
        elif abs(r2[0]) >= T and excl(r2) and np.sign(h1) == np.sign(h2) == np.sign(r2[0]):
            v = "최근경향"
        else:
            v = "아님"
        xt = x[x.R <= cut]
        mt = (xt.days_prelim <= win) & (xt.op_good_p == True)
        ot, rt, *_ = comp(xt[mt], xt[xt.days_prelim > 10], ci=False)
        bad = x[(x.days_prelim <= win) & (x.op_good_p == False)]
        return {"충족": desc(a), "발표 창 밖(10일 넘음)": desc(b_), "같은 창 실적 나쁨": desc(bad),
                "차이 앞 [CI]": [round(q_, 2) for q_ in o_], "차이 최근 [CI]": [round(q_, 2) for q_ in r2], "반쪽": [round(h1, 2), round(h2, 2)],
                "상위 1% 뺀 앞 / 최근": [round(ot[0], 2), round(rt[0], 2)], "판정": v}

    res = {"사건": len(d), "잠정실적 매칭": int(d.days_prelim.notna().sum()),
           "주: 창 0–5일": judge(5), "DOE: 창 0–3일": judge(3), "DOE: 창 0–10일": judge(10)}
    old = d[d.days_since_filing.notna() & d.op_good.notna()]
    a, b_ = old[(old.days_since_filing <= 5) & (old.op_good == True)], old[old.days_since_filing > 10]
    res["비교: 9.124 정기보고서 창 0–5일"] = {"충족": desc(a), "차이 앞 / 최근": [round(x_, 2) for x_ in (comp(a, b_, ci=False)[0][0], comp(a, b_, ci=False)[1][0])]}
    (results_dir() / "prelim_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
