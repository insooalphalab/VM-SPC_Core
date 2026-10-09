"""9.264 신용 잔고율 바닥 종목의 60일 박스 첫 돌파 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_low_credit_breakout.py   → results/low_credit_breakout.json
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

from box_rules import EXIT_MA
from build_winrate_table import pf
from collect_credit import load_credit
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_breakout_exits import simulate
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
BOX60 = 60
REGS = ("전체", "상승장", "횡보·전환", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    bars, cred = {}, {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        cr = load_credit(code)
        if b is None or len(b) < 400 or cr is None:
            continue
        bars[code] = clean(b)
        cred[code] = cr["loan_rate"]
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    CR = pd.DataFrame(cred).reindex(C.index).ffill(limit=10).shift(2)            # 결제일 기준 확정 지연 — 2일 전 값까지만 안다고 본다
    CRp = CR.rank(axis=1, pct=True)
    CRmin = CR.rolling(250, min_periods=150).min()
    rows = []
    for code, b in bars.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        Hb = b["high"].rolling(BOX60).max().shift(1).to_numpy()
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(EXIT_MA).mean().to_numpy()
        cr, crp, crm = (X[code].reindex(idx).to_numpy() for X in (CR, CRp, CRmin))
        rs = RS[code].reindex(idx).to_numpy()
        busy = -1
        for t in range(max(int(idx.searchsorted(START)), 260), n - 2):
            if t <= busy or not (np.isfinite(Hb[t]) and np.isfinite(Hb[t - 1]) and c[t] > Hb[t] and c[t - 1] <= Hb[t - 1]) or not np.isfinite(atr[t]):
                continue
            if not np.isfinite(cr[t]):
                continue
            e, stop = t + 1, c[t] - atr[t]
            if not o[e] > stop:
                continue
            ret, days = simulate(o, h, l, c, ma, atr, e, stop, (EXIT_MA, None, False, None, False, 120))
            busy = e + days - 1
            sp = max(1 - stop / o[e], 0.01)
            rows.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "rs": rs[t], "sp": sp, "net": ret - COST, "R": (ret - COST) / sp,
                         "low1y": bool(np.isfinite(crm[t]) and cr[t] <= crm[t] * 1.1), "low10": bool(crp[t] <= 0.10), "high20": bool(crp[t] >= 0.80), "cr": cr[t]})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "low_credit_breakout_events.csv", index=False)
    print("60일 돌파", len(d), "1년 바닥", int(d.low1y.sum()), "하위 10%", int(d.low10.sum()), "상위 20%", int(d.high20.sum()), flush=True)
    cols = ["code", "entry_date", "sp", "R"]
    res = {}
    for rg in REGS:
        for rsn in ("전체", "RS ≥ 70"):
            x = d if rg == "전체" else d[d.reg == rg]
            x = x if rsn == "전체" else x[x.rs >= 0.70]
            for nm, m in (("1년 바닥(주)", x.low1y), ("하위 10%", x.low10), ("신용 많음 상위 20%", x.high20)):
                a, b_ = x[m], x[~m]
                ja = judge(a[cols], rng)
                jd = judge_diff(a[cols], b_[cols], rng)
                cell = {"n": int(len(a)), "나머지 n": int(len(b_)), "판정": ja, "− 나머지": jd, "승률": round(float((a.net > 0).mean()), 3) if len(a) else None,
                        "수익 배수": pf(a.R) if len(a) else None, "나머지 R": round(float(b_.R.mean()), 2) if len(b_) else None}
                res[f"{rg} | {rsn} | {nm}"] = cell
                print(rg, rsn, nm, len(a), ja.get("R 앞"), ja.get("R 최근"), ja.get("최근 CI"), ja.get("판정"), "| 승률", cell["승률"], "배수", cell["수익 배수"],
                      "| 나머지 R", cell["나머지 R"], "| 차이", jd["앞"], jd["최근"], jd["최근 CI"], jd["판정"], flush=True)
    (results_dir() / "low_credit_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
