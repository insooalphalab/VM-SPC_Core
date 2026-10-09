"""9.236 지수 급락일(KODEX 200 −2% 이하)에 버틴 종목 — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_crash_day_rs.py   → results/crash_day_rs.json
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

from validate_compression_regime import regime
from validate_factor_shape import REGS, compare, excess, long, panel
from validate_fail_doe_market import START
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    P = panel()
    c, o = P["close"], P["open"]
    k = load_bars(LONG_HISTORY, "069500")["close"].reindex(c.index)
    kr = k.pct_change()
    idx = c.index
    crash = idx[(kr <= -0.02).to_numpy() & (idx >= START) & (idx < idx[-61])]
    k20 = (k.shift(-20) / k - 1).reindex(crash)
    print("급락일", len(crash), "그중 20일 뒤 지수 상승", int((k20 > 0).sum()), flush=True)
    r = c.pct_change() * 100
    body = (c / o - 1) * 100
    df = pd.concat([long(x, crash, n) for x, n in ((excess(c, 20), "ex20"), (excess(c, 60), "ex60"), (r, "ret"), (body, "body"))], axis=1).reset_index()
    df.columns = ["date", "code", "ex20", "ex60", "ret", "body"]
    df = df.dropna(subset=["ex20", "ret"])
    df["reg"] = df.date.map(reg)
    df["kup"] = df.date.map(k20) > 0
    print("종목·일", len(df), "버팀(≥0%)", int((df.ret >= 0).sum()), flush=True)
    res = {"급락일 수": int(len(crash)), "지수 20일 뒤 상승 급락일": int((k20 > 0).sum())}
    for nm, m in (("주 수익률 ≥ 0%", df.ret >= 0), ("DOE 양봉(종가 ≥ 시가)", df.body >= 0), ("DOE 수익률 ≥ −0.5%", df.ret >= -0.5)):
        res[nm] = compare(f"9.236 {nm}", df[m], df[~m], rng)
        u = df[df.kup]
        mu = m[df.kup]
        res[nm + " | 지수 20일 반등한 급락일만"] = compare(f"9.236 {nm} 반등만", u[mu], u[~mu], rng)
    (results_dir() / "crash_day_rs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
