"""돌파 후보 중 섹터와 같이 뚫은 종목이 혼자 뚫은 종목보다 나은가 — docs/검증/05_장세.md 9.137 사전 등록 그대로.

  python research/validate_sector_cobreak.py   → results/sector_cobreak.json  (먼저 validate_sideways_breakout.py, scenario/sector_map.py --bars)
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

import sector_map
from build_winrate_table import pf
from validate_compression_regime import regime
from validate_industry_action import sectors
from validate_limit_up_breakout import diff_ci
from validate_sector_basis import close_index
from validate_sector_etf_signal import START, SPLIT, HALF, END, COST, WIN, bars, break_signals
from v2_config import results_dir

MIN_HIST = 90


def unit_breaks(a) -> tuple[pd.DatetimeIndex, set]:
    return a["idx"], {a["idx"][t] for t in break_signals(a)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    m = sector_map.load()
    ind = sectors()
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6))
    d = d[d.code.isin(m)]
    stock = {c: bars(c) for c in m}
    units = {}
    for key in {v["key"] for v in m.values() if v["basis"] == "ETF"}:
        a = bars(key)
        if a is not None:
            units[("ETF", key)] = unit_breaks(a)
    for key in {ind[c] for c in m if c in ind}:
        a = close_index([c for c in m if ind.get(c) == key], stock)
        if a is not None:
            units[("섹터", key)] = unit_breaks(a)
    rows = []
    for x in d.itertuples():
        v = m[x.code]
        u = units.get((v["basis"], v["key"] if v["basis"] == "ETF" else ind.get(x.code)))
        sa = stock.get(x.code)
        if u is None or sa is None:
            continue
        e = int(sa["idx"].searchsorted(x.entry_date))
        if e < 1 or e >= len(sa["idx"]):
            continue
        bday = sa["idx"][e - 1]
        uidx, ub = u
        k = int(uidx.searchsorted(bday))
        if k < MIN_HIST or k >= len(uidx):
            continue
        win = set(uidx[max(k - WIN, 0):k + WIN + 1])
        rows.append({"code": x.code, "entry_date": x.entry_date, "basis": v["basis"], "label": v["label"], "R": x.R, "ret": x.ret - COST,
                     "co": bool(win & ub)})
    z = pd.DataFrame(rows)
    per = lambda q, a_, b_: q[(q.entry_date >= a_) & (q.entry_date < b_)]

    def cmp(q):
        a, b = q[q.co], q[~q.co]
        oc = diff_ci(per(a, START, SPLIT), per(b, START, SPLIT), rng)
        rc = diff_ci(per(a, SPLIT, END), per(b, SPLIT, END), rng)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b, HALF, END).R.mean())
        cut = q.R.quantile(0.99)
        at, bt = a[a.R <= cut], b[b.R <= cut]
        tr = [float(per(at, s, t).R.mean() - per(bt, s, t).R.mean()) for s, t in ((START, SPLIT), (SPLIT, END))]
        signs = [oc[0], rc[0], h1, h2, *tr]
        v = ("검증됨" if rc[1] > 0 else "약함") if all(s_ > 0 for s_ in signs) else "아님"
        lv = {}
        for nm, s, t in (("앞", START, SPLIT), ("최근", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END)):
            aa, bb = per(a, s, t), per(b, s, t)
            lv[nm] = {"동반 건수 · 승률 · R · 배수 · 거래당": [len(aa), round(float((aa.R > 0).mean()), 3), round(float(aa.R.mean()), 3), pf(aa.R), f"{aa.ret.mean():+.2%}"],
                      "단독": [len(bb), round(float((bb.R > 0).mean()), 3), round(float(bb.R.mean()), 3), pf(bb.R), f"{bb.ret.mean():+.2%}"]}
        return {"동반 비율": round(float(q.co.mean()), 3), "수준": lv, "동반 − 단독 R 앞 [CI]": [round(q_, 3) for q_ in oc],
                "최근 [CI]": [round(q_, 3) for q_ in rc], "반쪽": [round(h1, 3), round(h2, 3)], "상위 1% 뺀 앞 / 최근": [round(q_, 3) for q_ in tr], "판정": v}

    res = {"사건": len(z), "전체": cmp(z), "서술: ETF 기준": cmp(z[z.basis == "ETF"]), "서술: 섹터 기준": cmp(z[z.basis == "섹터"])}
    (results_dir() / "sector_cobreak.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
