"""9.345 미국 표본 — VM-SPC_Global 바스켓 일봉(수정주가)으로 9.321 base와 같은 모양의 표 + 종목 일봉 읽기.

  from us_base import us_bars, us_series, us_base, US_ETFS
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from v2_config import results_dir

GDIR = Path(r"C:\Users\USER\Desktop\New toy\VM-SPC_Global")
DATA = GDIR / "data"
PARTS = results_dir() / "us_parts"
START = pd.Timestamp("2016-01-01")
PATH_H = (1, 5, 10, 20, 40, 60, 120, 250)
CTRL = ["r5p", "r20p", "r60p", "vol20", "ladv"]


@lru_cache(maxsize=1)
def universe() -> tuple[dict, dict]:
    """(종목 → 업종, ETF → 바스켓)."""
    th = json.loads((GDIR / "basket_watchlist.json").read_text(encoding="utf-8"))["themes"]
    etf = {v["target"]["code"]: v["basket_name"] for v in th.values()}
    ind = {}
    order = sorted(etf.values(), key=lambda b: (b in ("us_sp500", "us_nasdaq100"), b))
    for b in order:
        for p in (DATA / b).glob("*.csv"):
            t = p.stem
            if t not in etf and t not in ind:
                ind[t] = b
    return ind, etf


def _path(t: str) -> Path | None:
    for b in sorted(p.name for p in DATA.glob("us_*")):
        p = DATA / b / f"{t}.csv"
        if p.exists():
            return p
    p = DATA / "for_core" / f"{t}.csv"
    return p if p.exists() else None


@lru_cache(maxsize=400)
def us_bars(t: str) -> pd.DataFrame | None:
    p = _path(t)
    if p is None:
        return None
    d = pd.read_csv(p, encoding="utf-8-sig", dtype={"date": str})
    d.index = pd.to_datetime(d["date"], format="%Y%m%d")
    d = d[~d.index.duplicated(keep="last")].sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
    return d[(d > 0).all(1)]


def us_series(t: str) -> pd.DataFrame | None:
    """국장 stock_series와 같은 모양(value = 달러 거래대금)."""
    b = us_bars(t)
    if b is None or len(b) < 300:
        return None
    x = b.copy()
    x["value"] = x.close * x.volume
    return x


def load_bars_us(_basket, t):
    return us_bars(t)


def us_base() -> pd.DataFrame:
    f = PARTS / "base.pkl"
    if f.exists():
        return pd.read_pickle(f)
    ind, _ = universe()
    cal = us_bars("SPY").index
    cal = cal[cal >= START]
    s = pd.Series(cal, index=cal)
    wk, mo = set(s.groupby(cal.to_period("W-FRI")).max()), set(s.groupby(cal.to_period("M")).max())
    keep = list(wk | mo)
    parts = []
    for t, b_ in ind.items():
        x = us_series(t)
        if x is None:
            continue
        o, c, n = x.open.to_numpy(), x.close.to_numpy(), len(x)
        sel = x.index.isin(keep)
        adv = x.value.rolling(20).mean().shift(1)
        r1 = x.close.pct_change()
        row = {"date": x.index[sel], "code": t, "adv": adv.to_numpy()[sel], "ladv": np.log(adv.where(adv > 0)).to_numpy()[sel],
               "pr20": (x.close / x.close.shift(20) - 1).to_numpy()[sel], "r5p": (x.close / x.close.shift(5) - 1).to_numpy()[sel],
               "r60p": (x.close / x.close.shift(60) - 1).to_numpy()[sel], "vol20": r1.rolling(20).std().to_numpy()[sel], "ind": b_, "basket": False}
        for H in PATH_H:
            r = np.full(n, np.nan)
            r[:n - H] = (c[H:] / o[1:n - H + 1] - 1) * 100
            row[f"ret{H}"] = r[sel]
        parts.append(pd.DataFrame(row))
    P = pd.concat(parts, ignore_index=True)
    P["r20p"] = P.pr20
    P["code"], P["ind"] = P.code.astype("category"), P.ind.astype("category")
    for H in PATH_H:
        P[f"x{H}"] = (P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")).astype(np.float32)
        if H != 20:
            del P[f"ret{H}"]
    P["wk"], P["mo"] = P.date.isin(wk), P.date.isin(mo)
    for k in CTRL:
        P[f"q_{k}"] = (P.groupby("date")[k].rank(pct=True) - 0.5).astype(np.float32)
    PARTS.mkdir(parents=True, exist_ok=True)
    P.to_pickle(f)
    return P


US_ETFS = lambda: universe()[1]
