"""9.234 추세 매끄러움 · 9.235 Amihud 비유동성 · 9.237 12개월 강세 + 1개월 눌림 — docs/검증/06_보유판단.md 사전 등록 그대로.
9.236(지수 급락일 버팀)은 validate_crash_day_rs.py — 패널 적재(panel)는 여기 것을 같이 쓴다.

  python research/validate_factor_shape.py   → results/factor_shape.json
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

from rejudge_top_rules import judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

REGS = ("전체", "상승장", "횡보·전환", "하락장")


def panel() -> dict[str, pd.DataFrame]:
    cl, op, vo = {}, {}, {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        cl[code], op[code], vo[code] = b["close"], b["open"], b["volume"]
    c = pd.DataFrame(cl).sort_index()
    return {"close": c, "open": pd.DataFrame(op).reindex(c.index), "vol": pd.DataFrame(vo).reindex(c.index)}


def excess(c: pd.DataFrame, h: int) -> pd.DataFrame:
    """t 종가 → t+h 종가 수익률 − 같은 날 표본 평균(%)."""
    f = c.shift(-h) / c - 1
    return f.sub(f.mean(axis=1), axis=0) * 100


def long(df: pd.DataFrame, dates, name: str) -> pd.Series:
    return df.loc[dates].stack().rename(name)


def fr(x: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x.date, "sp": 1.0, "R": x[col]}).dropna(subset=["R"])


def sel(x: pd.DataFrame, rg: str) -> pd.DataFrame:
    return x if rg == "전체" else x[x.reg == rg]


def summ(a: pd.DataFrame, b: pd.DataFrame, col: str) -> dict:
    out = {}
    for pn, f in (("앞", lambda d: d.date < SPLIT), ("최근1", lambda d: (d.date >= SPLIT) & (d.date < HALF)), ("최근2", lambda d: d.date >= HALF)):
        ya, yb = a[f(a)][col].dropna(), b[f(b)][col].dropna()
        out[pn] = {"n": [int(len(ya)), int(len(yb))], "평균": [round(float(ya.mean()), 2) if len(ya) else None, round(float(yb.mean()), 2) if len(yb) else None]}
    return out


def compare(name: str, a: pd.DataFrame, b: pd.DataFrame, rng, extra: tuple = ()) -> dict:
    res = {}
    for rg in REGS:
        xa, xb = sel(a, rg), sel(b, rg)
        cell = {}
        for col in ("ex20", "ex60") + extra:
            cell[col] = {"요약": summ(xa, xb, col), "차이": judge_diff(fr(xa, col), fr(xb, col), rng)}
        res[rg] = cell
        d = cell["ex20"]["차이"]
        print(name, rg, len(xa), len(xb), "20일", d["앞"], d["최근"], d["최근 CI"], d["최근1"], d["최근2"], d["판정"],
              "| 60일", cell["ex60"]["차이"]["앞"], cell["ex60"]["차이"]["최근"], cell["ex60"]["차이"]["판정"], flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    P = panel()
    c, v = P["close"], P["vol"]
    r = c.pct_change()
    ex20, ex60 = excess(c, 20), excess(c, 60)
    mom = c.shift(20) / c.shift(250) - 1                                   # 12–1개월
    up = (r > 0).astype(float).where(r.notna())
    dn = (r < 0).astype(float).where(r.notna())
    pu = up.shift(20).rolling(230, min_periods=200).mean()
    pdn = dn.shift(20).rolling(230, min_periods=200).mean()
    ID = np.sign(mom) * (pdn - pu)
    illiq = (r.abs() / (c * v)).rolling(20, min_periods=15).mean() * 1e9
    amt = (c * v).rolling(20, min_periods=15).mean()
    r20 = c / c.shift(20) - 1
    idx = c.index
    wk = pd.Series(idx, index=idx)
    wk = wk[(wk >= START) & (wk.index < idx[-61])]
    dates = wk.groupby(wk.dt.to_period("W")).first().values
    # 60일 안 고점(진입 종가 포함) 대비 최대 하락(%) — 표본 날짜만
    C = c.to_numpy()
    dd = np.full((len(dates), C.shape[1]), np.nan)
    for k, d in enumerate(dates):
        i = idx.get_loc(d)
        path = C[i:i + 61]
        dd[k] = np.nanmin(path / np.fmax.accumulate(path, axis=0) - 1, axis=0) * 100
    dd60 = pd.DataFrame(dd, index=pd.DatetimeIndex(dates), columns=c.columns).reindex(idx)
    df = pd.concat([long(x, dates, n) for x, n in ((ex20, "ex20"), (ex60, "ex60"), (mom, "mom"), (ID, "ID"), (illiq, "illiq"),
                                                     (amt, "amt"), (r20, "r20"), (dd60, "dd60"))], axis=1).reset_index()
    df.columns = ["date", "code"] + list(df.columns[2:])
    df = df.dropna(subset=["ex20"])
    df["reg"] = df.date.map(reg)
    g = df.groupby("date")
    pct = lambda col: g[col].rank(pct=True)
    df["mom_p"], df["ill_p"], df["r20_p"] = pct("mom"), pct("illiq"), pct("r20")
    print("행", len(df), "날짜", df.date.nunique(), flush=True)
    res = {}
    # 9.234
    w = df[df.mom_p >= 0.70].dropna(subset=["ID"]).copy()
    w["id_p"] = w.groupby("date").ID.rank(pct=True)
    res["9.234 모멘텀 상위 30% 안 매끄러움 − 울퉁불퉁"] = compare("9.234", w[w.id_p <= 1 / 3], w[w.id_p > 2 / 3], rng, ("dd60",))
    a = df.dropna(subset=["ID"]).copy()
    a["id_p"] = a.groupby("date").ID.rank(pct=True)
    res["9.234 보조 전 종목 매끄러움 하위 20% − 상위 20%"] = compare("9.234b", a[a.id_p <= 0.2], a[a.id_p >= 0.8], rng)
    # 9.235
    res["9.235 ILLIQ 상위 20% − 하위 20%"] = compare("9.235", df[df.ill_p >= 0.8], df[df.ill_p <= 0.2], rng)
    df["amt_t"] = df.groupby("date").amt.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    sub = {}
    for k in range(3):
        y = df[df.amt_t == k].copy()
        y["ip"] = y.groupby("date").illiq.rank(pct=True)
        sub[f"거래대금 {k + 1}분위"] = compare(f"9.235 대금{k + 1}", y[y.ip >= 0.8], y[y.ip <= 0.2], rng)
    res["9.235 보조 거래대금 3분위 안"] = sub
    # 9.237
    top = df[df.mom_p >= 0.8]
    dip = top[top.r20_p <= 0.2]
    res["9.237 12개월 상위 20% ∧ 1개월 하위 20% − 12개월 상위 나머지"] = compare("9.237", dip, top[top.r20_p > 0.2], rng)
    res["9.237 보조 같은 집합 − 전 종목"] = compare("9.237b", dip, df, rng)
    (results_dir() / "factor_shape.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
