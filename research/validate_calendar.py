"""9.239 연말 양도세 투매 → 1월 반등 · 9.240 배당락 뒤 회복 · 9.241 선물옵션 만기일 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_calendar.py   → results/calendar.json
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
from rejudge_top_rules import judge_diff
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

N_BOOT = 2000


def year_ci(v: list[float], rng) -> dict:
    a = np.array([x for x in v if x == x], float)
    if len(a) < 3:
        return {"n": int(len(a))}
    bs = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
    return {"n": int(len(a)), "평균": round(float(a.mean()), 2), "CI": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
            "양 횟수": int((a > 0).sum())}


def tax_loss(c: pd.DataFrame, kosdaq: set, rng) -> dict:
    idx = c.index
    month_end = pd.Series(idx, index=idx).groupby(idx.to_period("M")).last()
    res = {}
    for mk, cols in (("코스닥", [k for k in c.columns if k in kosdaq]), ("코스피", [k for k in c.columns if k not in kosdaq])):
        x = c[cols]
        rows = []
        for per, d1 in month_end.items():
            if per.month not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) or per.year < 2015:
                continue
            prev = month_end.get(per - 1)
            i = idx.get_loc(d1)
            if prev is None or i + 20 >= len(idx):
                continue
            r1 = x.loc[d1] / x.loc[prev] - 1
            ok = r1.dropna().index
            lo = r1[ok][r1[ok].rank(pct=True) <= 0.2].index
            out = {}
            for h in (10, 20):
                f = x.iloc[i + h][ok] / x.loc[d1][ok] - 1
                out[h] = float((f[lo].mean() - f.mean()) * 100)
            rows.append({"year": per.year + (1 if per.month == 12 else 0), "dec": per.month == 12, "m": per.month, "ex10": out[10], "ex20": out[20]})
        df = pd.DataFrame(rows)
        jan = df[df.dec].set_index("year")
        oth = df[~df.dec].groupby("year")[["ex10", "ex20"]].mean()
        cell = {"연도별 1월(12월 낙폭 하위 20%) 10일 · 20일": {int(y): [round(a, 2), round(b, 2)] for y, a, b in zip(jan.index, jan.ex10, jan.ex20)}}
        for h in ("ex10", "ex20"):
            v = jan[h]
            d = (jan[h] - oth[h].reindex(jan.index)).dropna()
            cell[h] = {"1월": year_ci(v.tolist(), rng), "앞(2016–2021)": round(float(v[v.index <= 2021].mean()), 2), "최근(2022–2026)": round(float(v[v.index >= 2022].mean()), 2),
                       "50억 뒤(2024–2026)": round(float(v[v.index >= 2024].mean()), 2), "다른 달 평균": year_ci(oth[h].tolist(), rng), "1월 − 다른 달": year_ci(d.tolist(), rng)}
        res[mk] = cell
        print("9.239", mk, cell["ex10"], flush=True)
    return res


def ex_div(c: pd.DataFrame, rng) -> dict:
    dv = pd.read_csv(dart_dir() / "dividend.csv", dtype={"stock_code": str}).pivot_table(index="stock_code", columns="year", values="yield")
    idx = c.index
    rows, per_year = [], {}
    for y in range(2015, 2023):
        dec = idx[(idx.year == y) & (idx.month == 12)]
        if len(dec) < 3 or y not in dv.columns:
            continue
        exd = dec[-2]                                             # 폐장일 바로 전 거래일
        i = idx.get_loc(exd)
        prev_y = dv[y - 1] if (y - 1) in dv.columns else None
        if prev_y is None:
            print("9.240", y, "직전 해 배당률 없음 — 제외", flush=True)
            continue
        cur = dv[y].reindex(c.columns)
        pv = prev_y.reindex(c.columns)
        r_ex = c.iloc[i] / c.iloc[i - 1] - 1
        base = r_ex.mean()
        f20, f40 = c.iloc[i + 20] / c.iloc[i] - 1, c.iloc[i + 40] / c.iloc[i] - 1
        f20, f40 = f20 - f20.mean(), f40 - f40.mean()
        paid = cur[cur > 0].index.intersection(pv[pv > 0].index)
        hi = pv[paid][pv[paid].rank(pct=True) >= 0.9].index
        lo = paid.difference(hi)
        drop = (r_ex + cur / 100 - base) * 100
        rec = {"year": y, "배당락일": str(exd.date()), "고배당 n": int(len(hi)), "고배당 배당률 평균": round(float(cur[hi].mean()), 2),
               "초과 하락 고배당": round(float(drop[hi].mean()), 2), "초과 하락 대조": round(float(drop[lo].mean()), 2),
               "20일 고배당": round(float(f20[hi].mean() * 100), 2), "20일 대조": round(float(f20[lo].mean() * 100), 2),
               "40일 고배당": round(float(f40[hi].mean() * 100), 2), "40일 대조": round(float(f40[lo].mean() * 100), 2)}
        rows.append(rec)
        print("9.240", rec, flush=True)
    df = pd.DataFrame(rows)
    return {"연도별": rows, "20일 고배당 − 대조": year_ci((df["20일 고배당"] - df["20일 대조"]).tolist(), rng),
            "40일 고배당 − 대조": year_ci((df["40일 고배당"] - df["40일 대조"]).tolist(), rng),
            "초과 하락 고배당": year_ci(df["초과 하락 고배당"].tolist(), rng), "초과 하락 고배당 − 대조": year_ci((df["초과 하락 고배당"] - df["초과 하락 대조"]).tolist(), rng)}


def expiry(c: pd.DataFrame, kosdaq: set, rng) -> dict:
    k = load_bars(LONG_HISTORY, "069500")["close"]
    k = k[k.index >= "2015-12-01"]
    kr = k.pct_change() * 100
    eq = c[[x for x in c.columns if x not in kosdaq]].pct_change().mean(axis=1).reindex(k.index) * 100
    idx = k.index
    exp, quad = [], []
    for per in pd.period_range("2016-01", idx[-1].to_period("M"), freq="M"):
        first = per.start_time
        thu = first + pd.Timedelta(days=(3 - first.weekday()) % 7 + 7)
        cand = idx[idx <= thu]
        if not len(cand) or cand[-1].to_period("M") != per:
            continue
        exp.append(cand[-1])
        if per.month in (3, 6, 9, 12):
            quad.append(cand[-1])
    pos = {d: i for i, d in enumerate(idx)}
    res = {"만기일 수": len(exp), "동시만기 수": len(quad)}
    for nm, sr in (("KODEX 200", kr), ("코스피 종목 동일가중", eq)):
        cell = {}
        for setn, days in (("전체 만기", exp), ("동시만기", quad)):
            for when, off in (("당일", 0), ("다음날", 1), ("만기 전 3일", -1)):
                if off == -1:
                    sel = sorted({idx[pos[d] - j] for d in days for j in (1, 2, 3) if pos[d] - j >= 0})
                else:
                    sel = [idx[pos[d] + off] for d in days if pos[d] + off < len(idx)]
                sel = [d for d in sel if d >= pd.Timestamp("2016-01-01")]
                other = idx[(idx >= pd.Timestamp("2016-01-01")) & ~idx.isin(sel)]
                fa = pd.DataFrame({"code": "K", "entry_date": sel, "sp": 1.0, "R": sr.reindex(sel).to_numpy()}).dropna()
                fb = pd.DataFrame({"code": "K", "entry_date": other, "sp": 1.0, "R": sr.reindex(other).to_numpy()}).dropna()
                d = judge_diff(fa, fb, rng)
                cell[f"{setn} {when}"] = {"n": int(len(fa)), "평균%": round(float(fa.R.mean()), 3), "평소%": round(float(fb.R.mean()), 3),
                                         "상승 비율": round(float((fa.R > 0).mean()), 3), "차이": d}
                print("9.241", nm, setn, when, len(fa), round(float(fa.R.mean()), 3), round(float(fb.R.mean()), 3), "|", d["앞"], d["최근"], d["최근 CI"], d["판정"], flush=True)
        res[nm] = cell
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    c = panel()["close"]
    kosdaq = set(json.loads((data_dir() / LONG_HISTORY / "oos_kosdaq_codes.json").read_text(encoding="utf-8"))["codes"])
    res = {"9.239 1월 효과": tax_loss(c, kosdaq, rng), "9.240 배당락": ex_div(c, rng), "9.241 만기일": expiry(c, kosdaq, rng)}
    (results_dir() / "calendar.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
