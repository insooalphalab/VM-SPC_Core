"""9.267 기관 종류별 장기 누적 수급 × 장세 · 하락장 기관 매수 상위가 9.81 추세 강도와 다른 정보인가
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_inst_type_holding.py   → results/inst_type_holding.json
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

from collect_investor_detail import load_detail
from collect_program import load_program
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_holding_factors import boot, sample_days, spreads
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, MIN_SPREAD = pd.Timestamp("2021-06-01"), 0.01
WINS = (20, 60, 120)
REGS = ("상승장", "횡보·전환", "하락장")
TYPES = ["연기금", "투신", "사모", "금융투자", "기타법인", "보험", "은행", "기타금융", "기관합계", "기관(금융투자 제외)"]
REF = {"보험", "은행", "기타금융"}


def rows(code: str, days: pd.DatetimeIndex) -> pd.DataFrame | None:
    b = load_bars(LONG_HISTORY, code)
    prog, inv = load_program(code), load_detail(code)
    if b is None or len(b) < 300 or prog is None or prog.empty or inv is None or inv.empty:
        return None
    b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
    c, h = b["close"], b["high"]
    pr, iv = prog.reindex(b.index), inv.reindex(b.index)
    iv["기관(금융투자 제외)"] = iv["기관합계"] - iv["금융투자"]
    f = pd.DataFrame(index=b.index)
    for n in WINS:
        val = pr["value"].rolling(n, min_periods=int(n * 0.75)).sum()
        for t in TYPES:
            f[f"{t}|{n}"] = iv[t].rolling(n, min_periods=int(n * 0.75)).sum() * 1e6 / val
    f["ma60"] = c / c.rolling(60).mean() - 1                                  # 9.81 추세 강도 재료(9.80 패널과 같은 식)
    f["ma120"] = c / c.rolling(120).mean() - 1
    f["hi52"] = c / h.rolling(252).max() - 1
    f["rs"] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
    f["fwd20"] = c.shift(-20) / c - 1
    out = f.loc[b.index.intersection(days)].replace([np.inf, -np.inf], np.nan)
    out["code"] = code
    return out


def judge(sp: pd.DataFrame, rng) -> dict:
    a, b = sp[sp.index < SPLIT].spread, sp[sp.index >= SPLIT].spread
    if len(a) < 20 or len(b) < 20:
        return {"표본 부족": [len(a), len(b)]}
    f, t = boot(a, rng), boot(b, rng)
    excl = lambda x: x[1] > 0 if x[0] > 0 else x[2] < 0
    same = np.sign(f[0]) == np.sign(t[0])
    v = ("판단에 씀" if same and excl(f) and excl(t) and min(abs(f[0]), abs(t[0])) >= MIN_SPREAD else "참고(약함)" if same else "판단 없음")
    return {"앞": [round(x * 100, 2) for x in f], "최근": [round(x * 100, 2) for x in t], "주 수": [len(a), len(b)], "verdict": v}


def within(d: pd.DataFrame, ctrl: str, col: str, fwd: str = "x20") -> pd.DataFrame:
    """그날 ctrl 3분위 안에서 col 상위 20% − 하위 20%, 세 분위 평균."""
    rows_ = []
    for day, g in d[[ctrl, col, fwd]].dropna().groupby(level=0):
        if len(g) < 150:
            continue
        t3 = pd.qcut(g[ctrl].rank(method="first"), 3, labels=False)
        sp = []
        for k in range(3):
            gg = g[t3 == k]
            q = gg[col].rank(pct=True)
            sp.append(gg.loc[q > 0.8, fwd].mean() - gg.loc[q <= 0.2, fwd].mean())
        rows_.append({"date": day, "spread": float(np.mean(sp)), "t1": sp[0], "t2": sp[1], "t3": sp[2]})
    return pd.DataFrame(rows_).set_index("date")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    days = sample_days()
    d = pd.concat([r for code in validation_codes() if (r := rows(code, days)) is not None])
    d.index.name = "date"
    d["x20"] = d["fwd20"] - d.groupby(level=0)["fwd20"].transform("mean")
    d["trend"] = d[["ma60", "ma120", "hi52", "rs"]].groupby(level=0).rank(pct=True).mean(axis=1, skipna=False)
    d["reg"] = regime().reindex(d.index).to_numpy()
    print("종목", d.code.nunique(), "행", len(d), flush=True)

    res = {"① 종류별": {}, "② 추세 강도 겹침(하락장 20일)": {}}
    falls = []
    for t in TYPES:
        out = {}
        for n in WINS:
            col = f"{t}|{n}"
            x = d[d[col].notna()]
            r = {"전체": judge(spreads(x, col, "x20"), rng)}
            for g in REGS:
                r[g] = judge(spreads(x[x.reg == g], col, "x20"), rng)
            out[f"{n}일"] = r
            print("①", t, n, {k: (v.get("앞", [None])[0], v.get("최근", [None])[0], v.get("verdict")) for k, v in r.items()}, flush=True)
        res["① 종류별"][t + (" (참고)" if t in REF else "")] = out
        if out["20일"]["하락장"].get("verdict") == "판단에 씀" and t != "기관(금융투자 제외)":
            falls.append(t)

    fall = d[d.reg == "하락장"]
    tr = judge(spreads(fall, "trend", "x20"), rng)
    res["② 추세 강도 겹침(하락장 20일)"]["9.81 추세 강도 상위 − 하위(이 표본)"] = tr
    print("② 추세 강도 자체", tr, flush=True)
    for t in ["기관(금융투자 제외)"] + falls:
        col = f"{t}|20"
        x = fall[[col, "trend", "x20"]].dropna()
        ic = x.groupby(level=0).apply(lambda g: g[col].rank().corr(g["trend"].rank()) if len(g) > 50 else np.nan).dropna()
        b_ = within(x, "trend", col)
        c_ = within(x, col, "trend")
        cell = {"같은 날 순위 상관(평균)": round(float(ic.mean()), 3),
                "통제 없음": judge(spreads(x, col, "x20"), rng),
                "(b) 추세 강도 3분위 안 기관 상위 − 하위": judge(b_, rng),
                "(b) 분위별 평균(약 · 중 · 강)": [round(float(b_[k].mean()) * 100, 2) for k in ("t1", "t2", "t3")],
                "(서술 · 결과 본 뒤) 강한 3분위 안만": judge(b_[["t3"]].rename(columns={"t3": "spread"}), rng),
                "(서술 · 결과 본 뒤) 약 · 중 3분위 평균": judge(b_[["t1", "t2"]].mean(axis=1).rename("spread").to_frame(), rng),
                "(c) 기관 3분위 안 추세 강도 상위 − 하위": judge(c_, rng)}
        res["② 추세 강도 겹침(하락장 20일)"][t] = cell
        print("②", t, json.dumps(cell, ensure_ascii=False), flush=True)
    (results_dir() / "inst_type_holding.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
