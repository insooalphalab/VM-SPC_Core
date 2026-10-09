"""9.249 연기금 매수 시작 vs 시가총액 대비 누적 매수 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_pension_flow.py           → results/pension_flow.json
  python research/validate_pension_flow.py --rejudge → results/pension_flow_rejudge.json (790종목 · 2016 – 재판정, S는 전 종목 · C는 주식수 있는 종목만)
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

from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_disclosure_events import REGS, Fwd, fr, sel, show
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

GAP = 20
REJUDGE = "--rejudge" in sys.argv
XS = (0.25, 0.5, 1.0)


def spaced(flags: pd.Series) -> list:
    out, last = [], -10 ** 9
    for i in np.flatnonzero(flags.fillna(False).to_numpy()):
        if i - last >= GAP:
            out.append(flags.index[i])
            last = i
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    F = Fwd(panel())
    sh = pd.read_csv(data_dir() / "_dart" / "shares.csv", dtype={"stock_code": str}).set_index("stock_code").shares
    ev, ctl = {"S": []} | {f"C{x}": [] for x in XS}, []
    n_codes = 0
    for p in sorted((data_dir() / "_investor_detail").glob("*.csv")):
        code = p.stem
        b = load_bars(LONG_HISTORY, code)
        if b is None or code not in F.cols or (code not in sh.index and not REJUDGE):
            continue
        n_codes += 1
        d = pd.read_csv(p, dtype={"date": str})
        d = d.set_index(pd.to_datetime(d.date, format="%Y%m%d"))
        d = d[~d.index.duplicated(keep="last")].sort_index()
        pen = d["연기금"]
        mc = (b["close"] * sh[code] / 1e6).reindex(d.index) if code in sh.index else None   # 백만 원(투자자 대금과 같은 단위)
        s20 = pen.rolling(20).sum()
        start = (s20 > 0) & (s20.shift(1).rolling(20).max() <= 0)
        flags = {"S": start}
        if mc is not None:
            r60 = pen.rolling(60).sum() / mc * 100
            flags |= {f"C{x}": (r60 >= x) & (r60.shift(1).rolling(20).max() < x) for x in XS}

        def row(dt):
            t = int(F.idx.searchsorted(dt))
            if t >= len(F.idx) or F.idx[t] != dt or t + 61 >= len(F.idx):
                return None
            return {"code": code, "entry_date": F.idx[t + 1], "reg": reg.get(dt), "ex20": F.ex(code, t + 1, t + 20), "ex60": F.ex(code, t + 1, t + 60)}

        for k, f in flags.items():
            for dt in spaced(f):
                r = row(dt)
                if r:
                    ev[k].append(r)
        for i, dt in enumerate(d.index):
            if i % 5 == 0 and i >= 60:
                r = row(dt)
                if r:
                    ctl.append(r)
    ev = {k: pd.DataFrame(v) for k, v in ev.items()}
    ctl = pd.DataFrame(ctl)
    print("종목", n_codes, {k: len(v) for k, v in ev.items()}, "대조", len(ctl), flush=True)
    res = {"종목": n_codes, "건수": {k: len(v) for k, v in ev.items()}}
    for rg in REGS:
        cell = {}
        y = sel(ctl, rg)
        s = sel(ev["S"], rg)
        for k, v in ev.items():
            x = sel(v, rg)
            cell[k] = {h: {"사건": judge(fr(x, h), rng), "− 대조": judge_diff(fr(x, h), fr(y, h), rng),
                           "− 시작(S)": judge_diff(fr(x, h), fr(s, h), rng) if k != "S" else None} for h in ("ex20", "ex60")}
            d1 = cell[k]["ex20"]["− 대조"]
            d2 = cell[k]["ex20"]["− 시작(S)"] or {}
            print("9.249", rg, k, len(x), show("20일", cell[k]["ex20"]["사건"]), "| −대조 앞", d1["앞"], d1["최근1"], d1["최근2"], d1["최근"], d1["최근 CI"], d1["판정"],
                  "| −S", d2.get("최근"), d2.get("최근 CI"), d2.get("판정"), "| 60일 −대조", cell[k]["ex60"]["− 대조"]["최근"], cell[k]["ex60"]["− 대조"]["판정"], flush=True)
        res[rg] = cell
    (results_dir() / ("pension_flow_rejudge.json" if REJUDGE else "pension_flow.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
