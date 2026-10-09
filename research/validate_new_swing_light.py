"""9.158 지수 박스 시소 · 9.159 배당락 전 선취매 · 9.160 변동성 급등 뒤 복귀(실현변동성 대리) — docs/검증/08_새전략_후보.md, 가볍게.

  python research/validate_new_swing_light.py   → results/new_swing_light.json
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

from client import dart_dir
from validate_compression_regime import regime
from validate_new_swing import SPLIT, START, all_bars, clean, pf
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

ETF_COST = 0.001


def desc(x: pd.DataFrame, col="ret") -> dict:
    if x.empty:
        return {"건수": 0}
    a, r = x[x.entry_date < SPLIT], x[x.entry_date >= SPLIT]
    m = lambda z: round(float(z[col].mean()), 4) if len(z) else None
    return {"건수 앞/최근": [len(a), len(r)], "평균 앞/최근": [m(a), m(r)], "승률": round(float((x[col] > 0).mean()), 3),
            "수익 배수": pf(x[col]), "중앙": round(float(x[col].median()), 4)}


def seesaw(k: pd.DataFrame, reg: pd.Series) -> pd.DataFrame:
    o, h, l, c = (k[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    hi60 = pd.Series(h).rolling(60).max().shift(1).to_numpy()
    lo60 = pd.Series(l).rolling(60).min().shift(1).to_numpy()
    ma20 = pd.Series(c).rolling(20).mean().to_numpy()
    rows, busy, n = [], -1, len(c)
    for t in range(max(int(k.index.searchsorted(START)), 61), n - 2):
        if t <= busy or reg.get(k.index[t]) != "횡보·전환":
            continue
        inside = lo60[t] < c[t] < hi60[t]
        side = 1 if inside and l[t] <= lo60[t] * 1.01 else (-1 if inside and h[t] >= hi60[t] * 0.99 else 0)
        if side == 0 or (side == 1 and o[t + 1] >= ma20[t]) or (side == -1 and o[t + 1] <= ma20[t]):
            continue
        e, tgt = t + 1, ma20[t]
        for j in range(e, min(e + 20, n)):
            if (side == 1 and h[j] >= tgt) or (side == -1 and l[j] <= tgt):
                px, why = tgt, "20일선"
                break
            out = c[j] < lo60[t] * 0.985 if side == 1 else c[j] > hi60[t] * 1.015
            if out and j + 1 < n:
                j += 1
                px, why = o[j], "박스 이탈"
                break
        else:
            px, why = c[j], "만기"
        ret = side * (px / o[e] - 1) - ETF_COST
        rows.append({"entry_date": k.index[e], "side": "매수" if side == 1 else "인버스", "ret": ret, "ret2x": 2 * ret, "exit": why, "hold": j - e + 1})
        busy = j
    return pd.DataFrame(rows)


def vol_proxy(k: pd.DataFrame, reg: pd.Series) -> pd.DataFrame:
    o, l, c = (k[x].to_numpy(float) for x in ("open", "low", "close"))
    rv = pd.Series(c).pct_change().rolling(20).std() * np.sqrt(252)
    mid, sd = rv.rolling(20).mean(), rv.rolling(20).std()
    up = (mid + 2 * sd).to_numpy()
    rv, mid = rv.to_numpy(), mid.to_numpy()
    rows, busy, n = [], -1, len(c)
    for t in range(max(int(k.index.searchsorted(START)), 45), n - 2):
        if t <= busy or not (rv[t - 1] > up[t - 1] and rv[t] <= up[t]):
            continue
        e = t + 1
        stop = o[e] * 0.97
        for j in range(e, min(e + 20, n)):
            if l[j] <= stop:
                px, why = stop, "손절"
                break
            if rv[j] < mid[j] and j + 1 < n:
                j += 1
                px, why = o[j], "변동성 평균 아래"
                break
        else:
            px, why = c[j], "만기"
        rows.append({"entry_date": k.index[e], "reg": reg.get(k.index[t]), "ret": px / o[e] - 1 - ETF_COST, "exit": why, "hold": j - e + 1})
        busy = j
    return pd.DataFrame(rows)


def dividend(bars: dict) -> dict:
    dv = pd.read_csv(dart_dir() / "dividend.csv", dtype={"stock_code": str})
    piv = dv.pivot_table(index="stock_code", columns="year", values="yield")
    cal = load_bars(LONG_HISTORY, "069500").index
    out, rows = {}, []
    for y in range(2016, 2026):
        dec = cal[(cal.year == y) & (cal.month == 12)]
        if len(dec) < 3:
            continue
        x_i = int(cal.get_loc(dec[-3]))
        e_i = x_i - 15
        avg = piv[[c for c in (y - 1, y - 2, y - 3) if c in piv.columns]].mean(1, skipna=False).dropna()
        top = set(avg[avg >= avg.quantile(0.9)].index)
        for code, b in bars.items():
            if code not in avg.index:
                continue
            d_e, d_x = cal[e_i], cal[x_i]
            if d_e not in b.index or d_x not in b.index:
                continue
            ie, ix = b.index.get_loc(d_e), b.index.get_loc(d_x)
            if ie < 10:
                continue
            o, l, c = b.open.to_numpy(float), b.low.to_numpy(float), b.close.to_numpy(float)
            stop = l[ie - 10:ie].min()
            hit = np.where(l[ie:ix + 1] <= stop)[0]
            px = stop if len(hit) else c[ix]
            if o[ie] <= stop:
                continue
            rows.append({"year": y, "code": code, "top": code in top, "ret": px / o[ie] - 1 - 0.003, "ret_nostop": c[ix] / o[ie] - 1 - 0.003})
    d = pd.DataFrame(rows)
    yr = d.groupby(["year", "top"]).ret.mean().unstack().round(4)
    yr["차이"] = (yr[True] - yr[False]).round(4)
    out["연도별 평균(상위10% / 나머지 / 차이)"] = yr.rename(columns={True: "상위10%", False: "나머지"}).to_dict("index")
    base = d[d.year <= 2022]
    out["2016–2022 상위10% 평균 · 승률"] = [round(float(base[base.top].ret.mean()), 4), round(float((base[base.top].ret > 0).mean()), 3)]
    out["2016–2022 나머지 평균"] = round(float(base[~base.top].ret.mean()), 4)
    out["2016–2022 차이 > 0 인 해"] = f"{int((yr.loc[yr.index <= 2022, '차이'] > 0).sum())}/{int((yr.index <= 2022).sum())}"
    out["손절 없이 상위10% 평균(2016–2022)"] = round(float(base[base.top].ret_nostop.mean()), 4)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    k = clean(load_bars(LONG_HISTORY, "069500"))
    ss = seesaw(k, reg)
    vp = vol_proxy(k, reg)
    res = {"9.158 지수 시소": {"전체": desc(ss), "매수": desc(ss[ss.side == "매수"]), "인버스": desc(ss[ss.side == "인버스"]),
                            "2배 단순": desc(ss, "ret2x"), "청산": ss.exit.value_counts().to_dict(), "사건": ss.assign(entry_date=ss.entry_date.astype(str)).round(4).to_dict("records")},
           "9.160 변동성 대리": {"전체": desc(vp), **{rg: desc(vp[vp.reg == rg]) for rg in ("횡보·전환", "하락장", "상승장")},
                              "청산": vp.exit.value_counts().to_dict()}}
    kc = k["close"]
    fwd = (kc.shift(-20) / k["open"].shift(-1) - 1).dropna()
    fwd = fwd[fwd.index >= START]
    res["기준: KODEX 200 아무 날 20일(다음 날 시가→)"] = {"평균": round(float(fwd.mean()), 4), "횡보·전환": round(float(fwd[reg.reindex(fwd.index) == "횡보·전환"].mean()), 4)}
    if (dart_dir() / "dividend.csv").exists():
        res["9.159 배당락 전 선취매"] = dividend(all_bars())
    (results_dir() / "new_swing_light.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for key, v in res.items():
        print("=====", key)
        for kk, vv in v.items():
            if kk != "사건":
                print("  ", kk, vv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
