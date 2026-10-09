"""9.246 외인 · 기관 동시 순매수 연속 — 지수 횡보 · 조정 중 박스 안 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_streak.py   → results/flow_streak.json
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

from box_rules import BOX
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_disclosure_events import Fwd, fr, show
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

GAP = 20
WEAK = ("횡보·전환", "하락장")


def collect(F: Fwd, reg) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev, ctl = [], []
    for p in sorted((data_dir() / "_investor_detail").glob("*.csv")):
        code = p.stem
        b = load_bars(LONG_HISTORY, code)
        if b is None or code not in F.cols:
            continue
        inv = pd.read_csv(p, dtype={"date": str})
        inv["date"] = pd.to_datetime(inv["date"], format="%Y%m%d")
        inv = inv.drop_duplicates("date", keep="last").set_index("date").sort_index()
        inst = inv["기관합계"] - inv["금융투자"].fillna(0)
        both = ((inv["외국인"] > 0) & (inst > 0)).astype(int)
        run = both.groupby((both == 0).cumsum()).cumsum()
        amt = (b["close"] * b["volume"] / 1e6).reindex(inv.index)
        conc = ((inv["외국인"] + inst).rolling(10).sum() / amt.rolling(10).sum()).rename("conc")
        H = b["high"].rolling(BOX).max().shift(1).reindex(inv.index)
        c = b["close"].reindex(inv.index)
        inbox = c <= H
        last = {n: -10 ** 9 for n in (5, 10, 15)}
        for i, d in enumerate(inv.index):
            t = int(F.idx.searchsorted(d))
            if t >= len(F.idx) or F.idx[t] != d or t + 61 >= len(F.idx) or not inbox.iloc[i]:
                continue
            rg = reg.get(d)
            r = int(run.iloc[i])
            base = {"code": code, "entry_date": F.idx[t + 1], "reg": rg, "ex20": F.ex(code, t + 1, t + 20), "ex60": F.ex(code, t + 1, t + 60)}
            for n in (5, 10, 15):
                if r == n and t - last[n] >= GAP:
                    last[n] = t
                    ev.append({**base, "N": n, "conc": float(conc.iloc[i])})
            if t % 5 == 0 and r < 5:
                ctl.append(base)
    return pd.DataFrame(ev), pd.DataFrame(ctl)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    F = Fwd(panel())
    ev, ctl = collect(F, reg)
    print("사건", ev.groupby("N").size().to_dict(), "대조", len(ctl), flush=True)
    res = {}
    for n in (10, 5, 15):
        for scope, rs in (("횡보·하락(주)", WEAK), ("장세 무관", ("상승장",) + WEAK)):
            x = ev[(ev.N == n) & ev.reg.isin(rs)]
            y = ctl[ctl.reg.isin(rs)]
            cell = {}
            for h in ("ex20", "ex60"):
                cell[h] = {"사건": judge(fr(x, h), rng), "사건 − 대조": judge_diff(fr(x, h), fr(y, h), rng)}
            if n == 10:
                hi = x[x.conc >= x.conc.median()]
                lo = x[x.conc < x.conc.median()]
                cell["집중도 상위 − 하위 20일"] = judge_diff(fr(hi, "ex20"), fr(lo, "ex20"), rng)
            res[f"{n}일 연속 | {scope}"] = cell
            d = cell["ex20"]["사건 − 대조"]
            print(n, scope, len(x), show("사건20", cell["ex20"]["사건"]), "| 차이 앞", d["앞"], d["최근1"], d["최근2"], d["최근"], d["최근 CI"], d["판정"],
                  "| 60일", cell["ex60"]["사건"].get("R 최근"), cell["ex60"]["사건 − 대조"]["최근"], cell["ex60"]["사건 − 대조"]["판정"], flush=True)
    (results_dir() / ("flow_streak_rejudge.json" if "--rejudge" in sys.argv else "flow_streak.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
