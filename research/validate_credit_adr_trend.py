"""9.348 신용잔고 누적 추이 · ADR 누적 흐름을 추세로 — docs/검증/05_장세.md 사전 등록 그대로.
틀(KODEX 200 이후 수익 · 겹치지 않는 표본 · judge_diff 양쪽)은 9.344(validate_kr_flow_items)와 같음.

  python research/validate_credit_adr_trend.py   → results/credit_adr_trend.json · credit_adr_trend_cells.csv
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
import validate_kr_flow_items as kf
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh

K = kf.K
kf.FWD[120] = K.shift(-120) / K - 1
HS = (20, 60, 120)
START, OLD0 = kf.START, kf.OLD0
r3 = kf.r3


def credit_index() -> tuple[pd.Series, pd.Series]:
    """(신용 누적 지수 — 이어 붙인 변화율, 2거래일 늦춤 · 원 합계)."""
    S = {}
    for p in (data_dir() / "_credit").glob("*.csv"):
        d = pd.read_csv(p, usecols=["date", "loan_amt"], dtype={"date": str})
        d.index = pd.to_datetime(d.date, format="%Y%m%d")
        s = d.loan_amt.astype(float)
        S[p.stem] = s[~s.index.duplicated(keep="last")]
    A = pd.DataFrame(S).sort_index()
    A = A.where(A > 0)
    prev = A.shift(1)
    both = A.notna() & prev.notna()
    r = A.where(both).sum(1) / prev.where(both).sum(1)
    ci = r.fillna(1.0).cumprod()
    ci = ci.reindex(K.index).ffill().shift(2)            # 공표 지연 2거래일
    return ci.dropna(), A.sum(1)


def adr_lines() -> dict:
    codes = sorted(p.stem for p in (data_dir() / "_investor_detail").glob("*.csv"))
    C = {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        if b is not None and len(b) > 300:
            C[c] = m.clean(b).close.astype(float)
    C = pd.DataFrame(C).sort_index()
    C = C[C.index >= "2009-06-01"]
    ok = C.notna() & C.shift(1).notna()
    up, dn = ((C > C.shift(1)) & ok).sum(1), ((C < C.shift(1)) & ok).sum(1)
    n = ok.sum(1).replace(0, np.nan)
    net = (up - dn) / n
    adl = net.cumsum()
    osc = net.ewm(span=19, adjust=False).mean() - net.ewm(span=39, adjust=False).mean()
    return {"adl": adl, "summ": osc.cumsum(), "adr20": up.rolling(20).sum() / dn.rolling(20).sum().replace(0, np.nan), "n": n}


def trend_state(x: pd.Series, ma: int) -> pd.Series:
    mv = x.rolling(ma).mean()
    upt = (x > mv) & (mv > mv.shift(20))
    dnt = (x < mv) & (mv < mv.shift(20))
    return pd.Series(np.where(upt, 1, np.where(dnt, -1, 0)), index=x.index).where(mv.notna() & mv.shift(20).notna())


def state_cells(name, a: pd.Series, b: pd.Series, rng) -> list:
    """사건 a − 대조 b(불리언), H일 간격 표본."""
    out = []
    a, b = a.fillna(False).astype(bool), b.fillna(False).astype(bool)
    for H in HS:
        dts = a.index[a.index >= OLD0][::H]
        Y = kf.FWD[H].reindex(dts)
        A, B = Y[a.reindex(dts).to_numpy()], Y[b.reindex(dts).to_numpy()]
        out.append({"칸": f"{name} · {H}일", **kf.jd(A[A.index >= START], B[B.index >= START], H, rng, A[A.index < START], B[B.index < START])})
    return out


def turns(x: pd.Series) -> pd.Series:
    """120일 이평 기울기 부호 전환(새 부호가 20일 유지된 것만) — 값 = 새 부호."""
    mv = x.rolling(120).mean()
    sg = np.sign(mv - mv.shift(20)).dropna()
    keep = sg.rolling(20).apply(lambda w: float(np.all(w == w[-1])), raw=True)
    st = sg.where(keep == 1).ffill().dropna()
    ch = st[st != st.shift(1)].iloc[1:]
    return ch


def lead_lag(x: pd.Series, lo, hi) -> dict:
    tk, tx = turns(K), turns(x)
    tk = tk[(tk.index >= lo) & (tk.index <= hi)]
    pos = {d: K.index.get_loc(d) for d in K.index}
    leads = []
    for d, s in tk.items():
        cand = tx[(tx == s)]
        if not len(cand):
            continue
        dd = np.array([pos.get(c, np.nan) for c in cand.index], float) - pos[d]
        dd = dd[np.isfinite(dd) & (np.abs(dd) <= 250)]
        if len(dd):
            leads.append(-dd[np.argmin(np.abs(dd))])          # + = 누적 선이 먼저 꺾임
    leads = np.array(leads)
    return {"지수 전환 수": int(len(tk)), "짝 지은 수": int(len(leads)), "앞섬 거래일 중앙값(+ 선행)": r3(np.median(leads)) if len(leads) else None,
            "먼저 꺾인 비율": r3((leads > 0).mean()) if len(leads) else None, "목록": [int(v) for v in leads]}


def xcorr(x: pd.Series, lo, hi, log=True) -> dict:
    w = K.resample("W-FRI").last()
    xw = x.resample("W-FRI").last()
    kc = np.log(w / w.shift(12))
    xc = (np.log(xw / xw.shift(12)) if log else xw - xw.shift(12))
    sel = (kc.index >= lo) & (kc.index <= hi)
    res = {}
    for L in range(-26, 27, 2):
        z = pd.DataFrame({"x": xc.shift(L), "k": kc}).loc[sel].dropna()   # L > 0: 누적 선 L주 전 ↔ 지수 지금(선행)
        res[L] = r3(z.x.corr(z.k)) if len(z) > 30 else None
    best = max((k for k in res if res[k] is not None), key=lambda k: abs(res[k]))
    return {"시차별 상관(+ = 누적 선 선행 주)": res, "가장 큰 시차": best, "그 상관": res[best], "시차 0": res[0]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    cells, desc = [], {}
    ci, raw = credit_index()
    lev = ci / K.reindex(ci.index)
    A = adr_lines()
    adl = A["adl"].reindex(K.index).ffill()
    kch60 = K / K.shift(60) - 1
    # 신용
    for nm, s in (("신용 누적", ci), ("신용 ÷ 지수", lev)):
        ls = np.log(s)
        for N in (20, 60, 120):
            cells += [dict(c, 측정="T1") for c in kf.cont_cells(f"{nm} {N}일 변화", ls - ls.shift(N), rng, hs=HS, vol=False)]
        for ma in (60, 120):
            st = trend_state(ls, ma)
            cells += [dict(c, 측정="T2") for c in state_cells(f"{nm} {ma}일선 상승 추세 − 하락 추세", st == 1, st == -1, rng)]
        cells += [dict(c, 측정="T3") for c in kf.cont_cells(f"{nm} 250일 고점 대비", ls - ls.rolling(250, min_periods=200).max(), rng, hs=HS, vol=False)]
    c60 = np.log(ci / ci.shift(60)).reindex(K.index)
    cells += [dict(c, 측정="T4") for c in state_cells("신용 괴리: 지수↓ · 신용↑(물타기) − 지수↓ · 신용↓(청산)", (kch60 < 0) & (c60 > 0), (kch60 < 0) & (c60 < 0), rng)]
    cells += [dict(c, 측정="T4") for c in state_cells("신용 괴리: 지수↑ · 신용↑(빚 동반) − 지수↑ · 신용↓", (kch60 > 0) & (c60 > 0), (kch60 > 0) & (c60 < 0), rng)]
    # ADR
    for N in (20, 60, 120):
        cells += [dict(c, 측정="T1") for c in kf.cont_cells(f"ADL {N}일 변화", adl - adl.shift(N), rng, hs=HS, vol=False)]
    for ma in (60, 120):
        st = trend_state(adl, ma)
        cells += [dict(c, 측정="T2") for c in state_cells(f"ADL {ma}일선 상승 추세 − 하락 추세", st == 1, st == -1, rng)]
    cells += [dict(c, 측정="T3") for c in kf.cont_cells("ADL 250일 고점 대비", adl - adl.rolling(250, min_periods=200).max(), rng, hs=HS, vol=False)]
    a60 = adl - adl.shift(60)
    cells += [dict(c, 측정="T4") for c in state_cells("ADL 괴리: 지수↑ · ADL↓(약세 괴리) − 지수↑ · ADL↑", (kch60 > 0) & (a60 < 0), (kch60 > 0) & (a60 > 0), rng)]
    cells += [dict(c, 측정="T4") for c in state_cells("ADL 괴리: 지수↓ · ADL↑(강세 괴리) − 지수↓ · ADL↓", (kch60 < 0) & (a60 > 0), (kch60 < 0) & (a60 < 0), rng)]
    cells += [dict(c, 측정="T4") for c in kf.cont_cells("맥클렐런 합산 지수", A["summ"].reindex(K.index), rng, hs=HS, vol=False)]
    cells += [dict(c, 측정="T4") for c in kf.cont_cells("ADR 20일", A["adr20"].reindex(K.index), rng, hs=HS, vol=False)]
    # 조합
    cst, ast = trend_state(np.log(ci), 60).reindex(K.index), trend_state(adl, 60)
    cells += [dict(c, 측정="T5") for c in state_cells("조합: 신용 상승 추세 · ADL 하락 추세 − 나머지", (cst == 1) & (ast == -1), ~((cst == 1) & (ast == -1)) & cst.notna() & ast.notna(), rng)]
    cells += [dict(c, 측정="T5") for c in state_cells("조합: 둘 다 상승 추세 − 둘 다 하락 추세", (cst == 1) & (ast == 1), (cst == -1) & (ast == -1), rng)]
    fam = [c for c in cells if c.get("p") is not None]
    for c, q in zip(fam, bh([c["p"] for c in fam])):
        c["q"] = q
    for c in cells:
        ok = c.get("q") is not None and c["q"] <= 0.10
        c["살아남음"] = bool(ok and (c.get("따라가기 판정") == "검증됨" or c.get("되돌림 판정") == "검증됨"))
    # 서술
    now = K.index[-1]
    desc["(a) 전환 선행"] = {"신용 누적 2016 –": lead_lag(ci, START, now), "ADL 2016 –": lead_lag(adl, START, now), "ADL 2010 – 2015": lead_lag(adl, OLD0, START)}
    desc["(b) 교차 상관(12주 변화, 주)"] = {"신용 누적 2016 –": xcorr(ci, START, now), "신용 ÷ 지수 2016 –": xcorr(lev, START, now),
                                       "ADL 2016 –": xcorr(adl, START, now, log=False), "ADL 2010 – 2015": xcorr(adl, OLD0, START, log=False)}
    mx = pd.read_csv(kf.HUB / "4_macro" / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    mg = mx["k_margin"].dropna()
    mg = pd.Series(mg.to_numpy(), index=mg.index + pd.DateOffset(months=1))          # 1개월 늦춤
    me = K.groupby(K.index.to_period("M")).apply(lambda s: s.index[-1])
    mgm = mg.reindex(mg.index.union(pd.DatetimeIndex(me.to_numpy()))).sort_index().ffill().reindex(pd.DatetimeIndex(me.to_numpy()))
    cim = ci.reindex(pd.DatetimeIndex(me.to_numpy()))
    z = pd.DataFrame({"a": np.log(cim).diff(), "b": np.log(mgm).diff()}).dropna()
    desc["신용 합계 vs 공식 월 신용 월 변화 상관(2016 – , 공식은 1개월 늦춤이라 같은 달 아님)"] = r3(z.a.corr(z.b))
    lm = np.log(mgm)
    mv = lm.rolling(12).mean()
    stm = pd.Series(np.where((lm > mv) & (mv > mv.shift(1)), 1, np.where((lm < mv) & (mv < mv.shift(1)), -1, 0)), index=lm.index).where(mv.notna())
    old = {}
    for H, lab in ((21, "1개월"), (63, "3개월"), (126, "6개월")):
        y = kf.FWD[H].reindex(lm.index) * 100
        sel = (lm.index >= "2002-01-01") & (lm.index < START)
        old[lab] = {"상승 추세 평균": r3(y[sel & (stm == 1)].mean()), "하락 추세 평균": r3(y[sel & (stm == -1)].mean()), "그 밖": r3(y[sel & (stm == 0)].mean()),
                    "달 수 상승 · 하락": [int((sel & (stm == 1)).sum()), int((sel & (stm == -1)).sum())]}
    desc["(c) 공식 월 신용 12개월선 추세 상태 → 이후 KODEX 200(2002 – 2015, 서술)"] = old
    desc["지금 상태"] = {"신용 60일 변화 %": r3((ci.iloc[-1] / ci.iloc[-61] - 1) * 100), "신용 ÷ 지수 60일 변화 %": r3((lev.iloc[-1] / lev.iloc[-61] - 1) * 100),
                     "신용 60 · 120일 추세": [int(trend_state(np.log(ci), 60).iloc[-1]), int(trend_state(np.log(ci), 120).iloc[-1])],
                     "신용 250일 고점 대비 %": r3((ci.iloc[-1] / ci.iloc[-250:].max() - 1) * 100),
                     "ADL 60일 변화": r3(a60.iloc[-1]), "ADL 60 · 120일 추세": [int(trend_state(adl, 60).iloc[-1]), int(trend_state(adl, 120).iloc[-1])],
                     "ADL 250일 고점 대비": r3(adl.iloc[-1] - adl.iloc[-250:].max()), "ADR 20일": r3(A["adr20"].iloc[-1]), "기준일": str(K.index[-1].date())}
    summ = {"칸": len(cells), "p 있는 칸": len(fam), "우연 기대(p<0.05)": round(len(fam) * 0.05, 1), "살아남음": int(sum(c["살아남음"] for c in cells))}
    pd.DataFrame(cells).to_csv(results_dir() / "credit_adr_trend_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "credit_adr_trend.json").write_text(json.dumps({"요약": summ, "칸": cells, "서술": desc}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"요약": summ}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
