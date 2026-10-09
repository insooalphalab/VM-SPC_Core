"""9.238 9.81 하락장 "이익 실현 고려" 종목 안에서 최근 1개월 눌림이면 경고를 낮출 수 있는가 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_hold_dip_rule.py   → results/hold_dip_rule.json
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

from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_factor_shape import excess, fr, long, summ
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    cl, hi = {}, {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        cl[code], hi[code] = b["close"], b["high"]
    c = pd.DataFrame(cl).sort_index()
    h = pd.DataFrame(hi).reindex(c.index)
    r = lambda k: c / c.shift(k) - 1
    comp = {"ma60": c / c.rolling(60).mean() - 1, "ma120": c / c.rolling(120).mean() - 1, "hi52": c / h.rolling(252).max() - 1,
            "rs": 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)}
    idx = c.index
    wk = pd.Series(idx, index=idx)
    wk = wk[(wk >= START) & (wk.index < idx[-61])]
    dates = wk.groupby(wk.dt.to_period("W")).first().values
    dates = [d for d in dates if reg.get(d) == "하락장"]
    cols = [(excess(c, 20), "ex20"), (excess(c, 60), "ex60"), (r(20), "r20")] + [(v, k) for k, v in comp.items()]
    df = pd.concat([long(x, dates, n) for x, n in cols], axis=1).reset_index()
    df.columns = ["date", "code"] + [n for _, n in cols]
    df = df.dropna(subset=["ex20", "r20", *comp])
    g = df.groupby("date")
    df["trend"] = pd.concat([g[k].rank(pct=True) for k in comp], axis=1).mean(axis=1)
    df["r20_p"] = g["r20"].rank(pct=True)
    top = df[df.trend >= 0.8].copy()
    top["neg"] = top.r20 < 0
    top["low20"] = top.r20_p <= 0.2
    print("하락장 주", len(dates), "행", len(df), "상위 20%", len(top), "그중 1개월 < 0", int(top.neg.sum()), "전 종목 하위 20%", int(top.low20.sum()), flush=True)
    neg = lambda x, col: fr(x.assign(**{col: -x[col]}), col)
    res = {"하락장 주": len(dates), "상위 20% 행": int(len(top)), "1개월 < 0 비율": round(float(top.neg.mean()), 3), "하위 20% 비율": round(float(top.low20.mean()), 3)}
    res["9.81 재현: 상위 20% 판 쪽 이득"] = {c2: judge(neg(top, c2), rng) for c2 in ("ex20", "ex60")}
    for nm, m in (("① 1개월 < 0", "neg"), ("② 1개월 전 종목 하위 20%", "low20")):
        a, b2 = top[top[m]], top[~top[m]]
        cell = {}
        for col in ("ex20", "ex60"):
            cell[col] = {"요약 눌림 / 안 눌림": summ(a, b2, col),
                         "눌림 − 안 눌림": judge_diff(fr(a, col), fr(b2, col), rng),
                         "눌림 판 쪽 이득": judge(neg(a, col), rng),
                         "안 눌림 판 쪽 이득": judge(neg(b2, col), rng),
                         "상위 20% 전체 − 안 눌림(강화 근거)": judge_diff(fr(top, col), fr(b2, col), rng)}
        res[nm] = cell
        for col in ("ex20", "ex60"):
            x = cell[col]
            print(nm, col, len(a), len(b2), "| 차이", x["눌림 − 안 눌림"]["앞"], x["눌림 − 안 눌림"]["최근"], x["눌림 − 안 눌림"]["최근 CI"], x["눌림 − 안 눌림"]["판정"],
                  "| 눌림 판쪽", x["눌림 판 쪽 이득"].get("R 앞"), x["눌림 판 쪽 이득"].get("R 최근"), x["눌림 판 쪽 이득"].get("판정"),
                  "| 안눌림 판쪽", x["안 눌림 판 쪽 이득"].get("R 앞"), x["안 눌림 판 쪽 이득"].get("R 최근"), x["안 눌림 판 쪽 이득"].get("최근 CI"), x["안 눌림 판 쪽 이득"].get("판정"),
                  "| 강화", x["상위 20% 전체 − 안 눌림(강화 근거)"]["앞"], x["상위 20% 전체 − 안 눌림(강화 근거)"]["최근"], x["상위 20% 전체 − 안 눌림(강화 근거)"]["판정"], flush=True)
    j = res["9.81 재현: 상위 20% 판 쪽 이득"]["ex20"]
    print("9.81 재현", j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("판정"))
    (results_dir() / "hold_dip_rule.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
