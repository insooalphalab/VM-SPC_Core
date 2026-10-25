"""9.349 신용 급감(반대매매 · 투매) 사건 뒤 흐름 — docs/검증/05_장세.md 사전 등록 그대로(서술 위주).

  python research/validate_credit_crash.py   → results/credit_crash.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_fail_doe_market as m
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_credit_adr_trend import credit_index

HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub")
HS = (20, 60, 120, 250)
N_BOOT = 2000


def r2(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def index_series() -> pd.Series:
    k = m.clean(load_bars(LONG_HISTORY, "069500")).close.astype(float)
    mx = pd.read_csv(HUB / "4_macro" / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    cap = mx["k_kospi_cap"].dropna()
    pre = cap[cap.index < k.index[0]]
    if len(pre):
        pre = pre * (k.iloc[0] / cap.reindex([k.index[0]], method="ffill").iloc[0])
        k = pd.concat([pre, k])
    return k[~k.index.duplicated()].sort_index()


def row(I: pd.Series, d) -> dict:
    p = I.index.searchsorted(d)
    if p >= len(I):
        return {}
    v = I.to_numpy()
    out = {"지수 날짜": str(I.index[p].date()),
           "고점 대비 %": r2((v[p] / v[max(0, p - 249):p + 1].max() - 1) * 100),
           "직전 20일 %": r2((v[p] / v[p - 20] - 1) * 100) if p >= 20 else None}
    for H in HS:
        out[f"이후 {H}일 %"] = r2((v[p + H] / v[p] - 1) * 100) if p + H < len(v) else None
    if p + 1 < len(v):
        out["추가 하락 최대 %"] = r2((v[p + 1:p + 251].min() / v[p] - 1) * 100)
    lo, hi = max(0, p - 250), min(len(v), p + 251)
    j = lo + int(np.argmin(v[lo:hi]))
    out["최종 저점"] = str(I.index[j].date())
    out["저점과 거리(거래일, − = 사건이 앞)"] = int(p - j)
    return out


def dedupe(dates, gap_days: int) -> list:
    out = []
    for d in sorted(dates):
        if not out or (d - out[-1]).days > gap_days:
            out.append(d)
    return out


def compare(ev: pd.DataFrame, ct: pd.DataFrame, split, rng) -> dict:
    res = {}
    for H in HS:
        c = f"이후 {H}일 %"
        a, b = ev[c].dropna().astype(float), ct[c].dropna().astype(float)
        if len(a) < 3 or len(b) < 3:
            continue
        bs = [rng.choice(a.to_numpy(), len(a)).mean() - rng.choice(b.to_numpy(), len(b)).mean() for _ in range(N_BOOT)]
        per = {}
        for nm, sel_a, sel_b in (("앞", ev.date < split, ct.date < split), ("최근", ev.date >= split, ct.date >= split)):
            aa, bb = ev.loc[sel_a, c].dropna().astype(float), ct.loc[sel_b, c].dropna().astype(float)
            per[nm] = [len(aa), len(bb), r2(aa.mean() - bb.mean()) if len(aa) and len(bb) else None]
        res[f"{H}일"] = {"사건 n · 평균": [len(a), r2(a.mean())], "대조 n · 평균": [len(b), r2(b.mean())], "차이": r2(a.mean() - b.mean()),
                        "CI": [r2(np.percentile(bs, 2.5)), r2(np.percentile(bs, 97.5))], "사건 오른 비율 · 대조": [r2((a > 0).mean()), r2((b > 0).mean())],
                        "기간별 [n 사건, n 대조, 차이]": per}
    return res


def verdict(n: int, cmp: dict) -> str:
    if n < 10:
        return "사건 10개 미만 — 서술만"
    ok = [k for k, v in cmp.items() if v["CI"][0] is not None and v["CI"][0] > 0
          and all(x[2] is not None and x[2] > 0 for x in v["기간별 [n 사건, n 대조, 차이]"].values())]
    return f"약함({', '.join(ok)})" if ok else "아님"


def controls(I: pd.Series, ev_dates, thr20: float, start, near_days: int, gap_days: int, monthly: bool) -> list:
    v = pd.Series(I.to_numpy(), index=I.index)
    r20 = v / v.shift(20) - 1
    cand = r20[(r20 <= thr20) & (r20.index >= start)]
    if monthly:
        me = I.groupby(I.index.to_period("M")).apply(lambda s: s.index[-1])
        cand = cand[cand.index.isin(pd.DatetimeIndex(me.to_numpy()))]
    evd = pd.DatetimeIndex(ev_dates)
    far = [d for d in cand.index if len(evd) == 0 or np.min(np.abs((evd - d).days)) > near_days]
    return dedupe(far, gap_days)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    I = index_series()
    res = {}
    # (a) 일
    ci, _ = credit_index()
    c10 = np.log(ci / ci.shift(10)).dropna()
    thr = float(c10[c10.index >= "2016-01-01"].quantile(0.01))
    hit = c10[c10 <= thr]
    first = [d for d in hit.index if not ((hit.index < d) & (hit.index >= d - pd.Timedelta(days=90))).any()]
    a_dates = dedupe(first, 90)          # 60거래일 ≈ 90일
    ev = pd.DataFrame([{"date": d, "신용 10일 %": r2((np.exp(c10[d]) - 1) * 100),
                        "신용 60일 %": r2((ci[d] / ci.shift(60)[d] - 1) * 100) if np.isfinite(ci.shift(60)[d]) else None, **row(I, d)} for d in a_dates])
    thr20 = float(ev["직전 20일 %"].dropna().median()) / 100
    ct = pd.DataFrame([{"date": d, **row(I, d)} for d in controls(I, a_dates, thr20, pd.Timestamp("2016-01-01"), 90, 90, False)])
    cmp = compare(ev, ct, m.SPLIT, rng)
    res["(a) 일 — 신용 합계 10일 변화 하위 1%"] = {"문턱 10일 %": r2((np.exp(thr) - 1) * 100), "사건 수": len(ev), "사건": ev.assign(date=ev.date.astype(str)).to_dict("records"),
                                            "대조 문턱(직전 20일 ≤ %)": r2(thr20 * 100), "대조 수": len(ct), "사건 − 대조": cmp, "판정": verdict(len(ev), cmp)}
    # (b) 월
    mx = pd.read_csv(HUB / "4_macro" / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    mg = mx["k_margin"].dropna()
    lm = np.log(mg)
    d1, d2 = lm.diff(), lm - lm.shift(2)
    q5 = float(d1.quantile(0.05))
    hitm = mg.index[((d1 <= q5) | (d2 <= np.log(0.85))).to_numpy()]
    hitm = dedupe(list(hitm), 92)
    rows = []
    for mth in hitm:
        known = (mth + pd.DateOffset(months=2)) - pd.Timedelta(days=1)            # 그 달 값은 다음 달 말에 앎
        kd = I.index[I.index <= known]
        r = {"date": known, "신용 달": str(mth.date())[:7], "월 변화 %": r2((np.exp(d1[mth]) - 1) * 100),
             "2개월 누적 %": r2((np.exp(d2[mth]) - 1) * 100) if np.isfinite(d2[mth]) else None, "잔고(조)": r2(mg[mth] / 1e12)}
        if len(kd) and known >= I.index[0]:
            r.update(row(I, kd[-1]))
            r["date"] = kd[-1]
        rows.append(r)
    evm = pd.DataFrame(rows)
    evx = evm[evm["date"] >= I.index[0]] if len(evm) else evm
    thr20m = float(evx["직전 20일 %"].dropna().median()) / 100
    ctm = pd.DataFrame([{"date": d, **row(I, d)} for d in controls(I, list(evx.date), thr20m, I.index[0], 92, 92, True)])
    cmpm = compare(evx, ctm, pd.Timestamp("2016-01-01"), rng)
    res["(b) 월 — 공식 신용 월 변화 하위 5% 또는 2개월 −15%"] = {"월 변화 하위 5% 문턱 %": r2((np.exp(q5) - 1) * 100), "사건 수(지수 있는 것)": [len(evm), len(evx)],
                                                     "사건": evm.assign(date=evm.date.astype(str)).to_dict("records"), "대조 문턱(직전 20일 ≤ %)": r2(thr20m * 100),
                                                     "대조 수": len(ctm), "사건 − 대조(2016 – 나눔)": cmpm, "판정": verdict(len(evx), cmpm)}
    # 지금
    res["지금"] = {"기준일": str(ci.index[-1].date()), "신용 10일 %": r2((np.exp(c10.iloc[-1]) - 1) * 100), "문턱 10일 %": r2((np.exp(thr) - 1) * 100),
                 "최근 60일 안 최저 10일 변화 %": r2((np.exp(c10.iloc[-60:].min()) - 1) * 100), "그날": str(c10.iloc[-60:].idxmin().date()),
                 "신용 60일 %": r2((ci.iloc[-1] / ci.iloc[-61] - 1) * 100), "신용 250일 고점 대비 %": r2((ci.iloc[-1] / ci.iloc[-250:].max() - 1) * 100),
                 "공식 월 최근": {str(d.date())[:7]: [r2((np.exp(d1[d]) - 1) * 100), r2((np.exp(d2[d]) - 1) * 100) if np.isfinite(d2[d]) else None] for d in mg.index[-4:]},
                 "공식 월 문턱 %": r2((np.exp(q5) - 1) * 100)}
    (results_dir() / "credit_crash.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
