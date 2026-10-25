"""9.344 국장 흐름 아이템 — 시장 폭 · 개인 쏠림 · 이익 추정 · 주변 자금 · 이벤트 달력 · 밸류에이션 · 회전율 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_kr_flow_items.py   → results/kr_flow_items.json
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

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge, judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub")
START, OLD0 = pd.Timestamp("2016-01-01"), pd.Timestamp("2010-01-01")
HS = (1, 5, 20, 60)


def r3(x):
    return round(float(x), 3) if x is not None and np.isfinite(x) else None


def read_etf(code):
    d = pd.read_csv(HUB / "2_kr_market" / "data" / "retail_etf" / f"{code}.csv", dtype={"date": str})
    d.index = pd.to_datetime(d.date, format="%Y%m%d")
    return d[~d.index.duplicated(keep="last")].sort_index()


K = read_etf("069500").close.astype(float)
KR = K.pct_change()
FWD = {H: K.shift(-H) / K - 1 for H in (1, 5, 20, 60, 21, 63, 126, 252)}
FVOL = KR[::-1].rolling(20).std()[::-1].shift(-1) * np.sqrt(252) * 100


def jd(A: pd.Series, B: pd.Series, blk, rng, old_A=None, old_B=None) -> dict:
    A, B = A.dropna() * 100 if A.abs().max() < 5 else A.dropna(), B.dropna() * 100 if B.abs().max() < 5 else B.dropna()
    out = {"n 사건 · 나머지(2016 – )": [len(A), len(B)]}
    if old_A is not None and len(old_A.dropna()) and len(old_B.dropna()):
        oa, ob = old_A.dropna(), old_B.dropna()
        sc = 100 if oa.abs().max() < 5 else 1
        out["2010 – 2015 차이(서술)"] = r3((oa.mean() - ob.mean()) * sc)
    if min((A.index >= m.SPLIT).sum(), (B.index >= m.SPLIT).sum()) < 6 or min((A.index < m.SPLIT).sum(), (B.index < m.SPLIT).sum()) < 3:
        return {**out, "판정": "표본 부족", "p": None}
    a = pd.DataFrame({"code": "K", "entry_date": A.index, "R": A.to_numpy()})
    b = pd.DataFrame({"code": "K", "entry_date": B.index, "R": B.to_numpy()})
    vb.BLOCK = max(21, blk)
    jp, jn = judge_diff(a, b, rng), judge_diff(b, a, rng)
    return {**out, "차이 앞/최근": [jp["앞"], jp["최근"]], "최근 CI": jp["최근 CI"], "최근1/최근2": [jp["최근1"], jp["최근2"]],
            "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": diff_p(a, b, rng)}


def cont_cells(name, x: pd.Series, rng, hs=HS, vol=True, monthly=False) -> list:
    cells = []
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    for H in hs:
        if monthly:
            dts = x.index
        else:
            idx = x.index[x.index >= OLD0]
            dts = idx[::H]
        Y = FWD[H].reindex(dts)
        s = pd.DataFrame({"x": x.reindex(dts), "y": Y}).dropna()
        z = s[s.index >= START]
        if len(z) < 30:
            cells.append({"칸": f"{name} · {H}{'개월' if monthly else '일'}", "판정": "표본 부족", "p": None})
            continue
        lo, hi = z.x.quantile(1 / 3), z.x.quantile(2 / 3)
        o = s[s.index < START]
        lab = {21: 1, 63: 3, 126: 6, 252: 12}.get(H, H) if monthly else H
        cells.append({"칸": f"{name} · 상위 − 하위 1/3 · {lab}{'개월' if monthly else '일'}", **jd(z.y[z.x >= hi], z.y[z.x <= lo], H, rng, o.y[o.x >= hi], o.y[o.x <= lo])})
    if vol and not monthly:
        dts = x.index[x.index >= OLD0][::20]
        s = pd.DataFrame({"x": x.reindex(dts), "y": FVOL.reindex(dts)}).dropna()
        z = s[s.index >= START]
        lo, hi = z.x.quantile(1 / 3), z.x.quantile(2 / 3)
        o = s[s.index < START]
        cells.append({"칸": f"{name} · 상위 − 하위 1/3 · 다음 20일 변동성(%)", **jd(z.y[z.x >= hi], z.y[z.x <= lo], 20, rng, o.y[o.x >= hi], o.y[o.x <= lo])})
    return cells


def event_cells(name, ev: pd.Series, rng, hs=HS) -> list:
    cells = []
    ev = ev.fillna(False).astype(bool)
    for H in hs:
        idx = ev.index[ev.index >= OLD0]
        e_days, last = [], None
        for t in idx[ev.reindex(idx).to_numpy()]:
            if last is None or (idx.get_loc(t) - idx.get_loc(last)) > H:
                e_days.append(t)
                last = t
        e_days = pd.DatetimeIndex(e_days)
        rest = idx[::H].difference(e_days)
        A, B = FWD[H].reindex(e_days), FWD[H].reindex(rest)
        cells.append({"칸": f"{name} · 사건 − 나머지 · {H}일", "사건 수 2010 – 2015 · 앞 · 최근": [int((e_days < START).sum()), int(((e_days >= START) & (e_days < m.SPLIT)).sum()), int((e_days >= m.SPLIT).sum())],
                      **jd(A[A.index >= START], B[B.index >= START], H, rng, A[A.index < START], B[B.index < START])})
    return cells


def breadth():
    codes = sorted(p.stem for p in (data_dir() / "_investor_detail").glob("*.csv"))
    C = {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        if b is not None and len(b) > 300:
            C[c] = m.clean(b).close.astype(float)
    C = pd.DataFrame(C).sort_index()
    C = C[C.index >= "2014-01-01"]
    up = (C > C.shift(1)).where(C.notna() & C.shift(1).notna())
    adv = up.mean(axis=1)
    nh = (C >= C.rolling(250, min_periods=200).max()).where(C.notna())
    nl = (C <= C.rolling(250, min_periods=200).min()).where(C.notna())
    nhnl = (nh.sum(axis=1) - nl.sum(axis=1)) / C.notna().sum(axis=1)
    pct60 = (C > C.rolling(60).mean()).where(C.rolling(60).mean().notna()).mean(axis=1)
    return {"adv10": adv.rolling(10).mean(), "nhnl": nhnl, "pct60": pct60, "dpct60": pct60 - pct60.shift(20)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    cells, desc = [], {}
    # 1 폭
    B = breadth()
    for k, nm in (("adv10", "1 상승 비율 10일 평균"), ("nhnl", "1 (신고가 − 신저가) ÷ 종목 수"), ("pct60", "1 60일선 위 비율"), ("dpct60", "1 60일선 위 비율 20일 변화")):
        cells += cont_cells(nm, B[k].reindex(K.index), rng)
    a10 = B["adv10"].reindex(K.index)
    thrust = (a10 >= 0.615) & (a10.shift(1) < 0.615) & (a10.rolling(10).min() <= 0.40)
    diverg = (K / K.shift(20) - 1 > 0) & (B["dpct60"].reindex(K.index) < 0)
    cells += event_cells("1 폭 급확대(Zweig)", thrust, rng)
    cells += event_cells("1 지수 대비 폭 괴리", diverg, rng)
    desc["1 폭 급확대 사건 날짜"] = [str(d.date()) for d in thrust[thrust].index]
    # 2 개인 쏠림
    tv = {c: (lambda d: d.close * d.volume)(read_etf(c)) for c in ("122630", "114800", "252670", "233740", "251340")}
    T = pd.DataFrame(tv).sort_index()
    rk = np.log(T["122630"].rolling(20).mean() / (T["114800"].fillna(0) + T["252670"].fillna(0)).rolling(20).mean())
    rk = rk.where(T.index >= pd.Timestamp("2016-10-01"))
    rq = np.log(T["233740"].rolling(20).mean() / T["251340"].rolling(20).mean())
    cells += cont_cells("2 코스피 레버리지 ÷ 인버스 거래대금(20일)", rk.reindex(K.index), rng)
    cells += cont_cells("2 코스닥 레버리지 ÷ 인버스 거래대금(20일)", rq.reindex(K.index), rng)
    r1y = rk.rolling(250, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True).reindex(K.index)
    cells += event_cells("2 코스피 쏠림 극단 상위 10%(레버리지 쏠림)", r1y >= 0.9, rng)
    cells += event_cells("2 코스피 쏠림 극단 하위 10%(인버스 쏠림)", r1y <= 0.1, rng)
    # 3 리포트(서술)
    try:
        rp = pd.read_csv(HUB / "5_news" / "data" / "_reports" / "reports.csv", dtype={"code": str})
        rp["date"] = pd.to_datetime(rp.date)
        wk = rp.groupby(rp.date.dt.to_period("W-FRI"))
        net = (wk.apply(lambda g: ((g.dir == "up").sum() - (g.dir == "down").sum()) / len(g)))
        net.index = net.index.to_timestamp(how="end").normalize()
        kw = K.resample("W-FRI").last()
        f1, f4 = kw.shift(-1) / kw - 1, kw.shift(-4) / kw - 1
        z = pd.DataFrame({"n": net, "f1": f1.reindex(net.index, method="ffill"), "f4": f4.reindex(net.index, method="ffill")}).dropna()
        up = rp[rp.dir == "up"].copy()
        exc = []
        for _, r in up.iterrows():
            b = load_bars(LONG_HISTORY, r.code)
            if b is None:
                continue
            c_ = b.close
            p = c_.index.searchsorted(r.date)
            q = K.index.searchsorted(r.date)
            if p + 20 < len(c_) and q + 20 < len(K):
                exc.append((c_.iloc[p + 20] / c_.iloc[p] - K.iloc[q + 20] / K.iloc[q]) * 100)
        desc["3 리포트(2025-07 – , 서술)"] = {"주 수": len(z), "(상향 − 하향) ÷ 전체 ↔ 다음 1주 · 4주 KODEX 스피어만": [r3(z.n.corr(z.f1, method="spearman")), r3(z.n.corr(z.f4, method="spearman"))],
                                            "상향 리포트 수 · 그중 20일 결과 있는 수": [int(len(up)), len(exc)], "상향 뒤 20일 KODEX 대비 초과 평균 · 중앙(%)": [r3(np.mean(exc)) if exc else None, r3(np.median(exc)) if exc else None],
                                            "리포트 방향 분포": rp.dir.value_counts().to_dict()}
    except Exception as e:
        desc["3 리포트"] = repr(e)
    # 4 주변 자금(월, 1개월 늦춤)
    mx = pd.read_csv(HUB / "4_macro" / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    me = pd.DatetimeIndex(K.groupby(K.index.to_period("M")).apply(lambda s: s.index[-1]).to_numpy())
    capm = mx["k_kospi_cap"].dropna().reindex(me, method="ffill") * 1e8
    mon = lambda c: (lambda s: pd.Series(s.to_numpy(), index=s.index + pd.DateOffset(months=1)))(mx[c].dropna())
    asof = lambda s: s.reindex(s.index.union(me)).sort_index().ffill().reindex(me)
    dep, mar, misu = asof(mon("k_deposit")), asof(mon("k_margin")), asof(mon("k_misu"))
    funds = {"신용 ÷ 시총": mar / capm, "예탁금 ÷ 시총": dep / capm, "신용 ÷ 예탁금": mar / dep, "미수금 ÷ 시총": misu / capm}
    for nm, s in funds.items():
        rk10 = s.rolling(120, min_periods=60).apply(lambda w: (w <= w[-1]).mean(), raw=True)
        cells += cont_cells(f"4 {nm} 10년 순위", rk10, rng, hs=(21, 63, 126), vol=False, monthly=True)
        cells += cont_cells(f"4 {nm} 6개월 변화", s - s.shift(6), rng, hs=(21, 63, 126), vol=False, monthly=True)
    desc["4 주변 자금 최근 값"] = {nm: r3(s.dropna().iloc[-1]) for nm, s in funds.items()}
    # 7 밸류에이션
    from fundamentals import quarterly
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"], fin["add_amount"] = pd.to_numeric(fin["amount"], errors="coerce"), pd.to_numeric(fin["add_amount"], errors="coerce")
    q = quarterly(fin, "ni")
    q[["year", "q"]] = q[["year", "q"]].astype(int)
    q = q.sort_values(["stock_code", "year", "q"])
    q["k"] = q.year * 4 + q.q
    q["ttm"] = q.groupby("stock_code").value.transform(lambda z: z.rolling(4).sum()).where(q.groupby("stock_code").k.transform(lambda z: z - z.shift(3)) == 3)
    q["avail"] = pd.to_datetime(q.rcept_dt, format="%Y%m%d")
    q = q.dropna(subset=["ttm"])
    ni = pd.Series(np.nan, index=me)
    for t in me[me >= pd.Timestamp("2016-06-01")]:
        z = q[(q.avail <= t) & (q.avail > t - pd.DateOffset(months=15))].sort_values("avail").groupby("stock_code").ttm.last()
        ni[t] = z.sum()
    ep = ni / capm * 100
    ktb = mx["k_ktb10"].dropna().reindex(me, method="ffill")
    erp = ep - ktb
    rkx = lambda s: s.expanding(36).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    cells += cont_cells("7 이익수익률(근사) 순위(가능한 기간 전체)", rkx(ep), rng, hs=(21, 63, 126, 252), vol=False, monthly=True)
    cells += cont_cells("7 이익수익률 − 국고 10년 순위(가능한 기간 전체)", rkx(erp), rng, hs=(21, 63, 126, 252), vol=False, monthly=True)
    desc["7 이익수익률 · 위험 프리미엄 최근"] = [r3(ep.dropna().iloc[-1]), r3(erp.dropna().iloc[-1])]
    tvk = mx["k_kospi_tv"].dropna() / mx["k_kospi_cap"].dropna()
    tvk = tvk.dropna()
    t20 = tvk.rolling(20).mean()
    cells += cont_cells("7 회전율 20일 1년 순위", t20.rolling(250, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True).reindex(K.index), rng, vol=False)
    cells += cont_cells("7 회전율 급증(20일 ÷ 250일)", (t20 / tvk.rolling(250).mean()).reindex(K.index), rng, vol=False)
    # 5 이벤트 달력(서술)
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "foreign_amt"], dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    fo = inv.foreign_amt.astype(float).reindex(K.index)
    days = K.index[K.index >= OLD0]
    s = pd.Series(days, index=days)
    thu = s[s.dt.weekday == 3]
    second_thu = thu.groupby(thu.index.to_period("M")).apply(lambda z: z.iloc[1] if len(z) > 1 else pd.NaT).dropna()
    opt = pd.DatetimeIndex(second_thu.to_numpy())
    quad = opt[opt.month.isin([3, 6, 9, 12])]
    lastbd = s.groupby(s.index.to_period("M")).max()
    msci = pd.DatetimeIndex(lastbd[lastbd.index.month.isin([2, 5, 8, 11])].to_numpy())
    dec5 = pd.DatetimeIndex(s.groupby(s.index.to_period("M")).apply(lambda z: list(z.iloc[-5:]) if z.index[0].month == 12 else []).sum())
    jan5 = pd.DatetimeIndex(s.groupby(s.index.to_period("M")).apply(lambda z: list(z.iloc[:5]) if z.index[0].month == 1 else []).sum())
    ret = KR * 100
    nxt = ret.shift(-1)
    cal = {}
    for nm, ev in (("옵션 만기(동시만기 제외)", opt.difference(quad)), ("동시만기", quad), ("MSCI 정기변경일", msci), ("12월 마지막 5거래일", dec5), ("1월 첫 5거래일", jan5)):
        for per, lo, hi in (("2016 – ", START, K.index.max()), ("2010 – 2015", OLD0, START - pd.Timedelta(days=1))):
            e = ev[(ev >= lo) & (ev <= hi)]
            rest = days[(days >= lo) & (days <= hi)].difference(e)
            cal.setdefault(nm, {})[per] = {"날 수": len(e), "그날 수익 평균 · 평소(%)": [r3(ret.reindex(e).mean()), r3(ret.reindex(rest).mean())],
                                          "다음 날 수익 평균 · 평소": [r3(nxt.reindex(e).mean()), r3(nxt.reindex(rest).mean())],
                                          "|그날 수익| 평균 · 평소": [r3(ret.abs().reindex(e).mean()), r3(ret.abs().reindex(rest).mean())],
                                          "외국인 순매수(억) 평균 · 평소": [r3(fo.reindex(e).mean() / 100), r3(fo.reindex(rest).mean() / 100)] if per == "2016 – " else None}
    desc["5 이벤트 달력(서술)"] = cal
    desc["6 외국인 선물"] = "KIS 시장별 투자자 TR이 현물만 — 자료 없어 뺌"
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, qv in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = qv
    for c_ in cells:
        c_["방향"] = "따라가기(+)" if c_.get("따라가기 판정") == "검증됨" else "되돌림(−)" if c_.get("되돌림 판정") == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and c_.get("q") is not None and c_["q"] <= 0.10)
    surv = [c_ for c_ in cells if c_["살아남음"]]
    res = {"칸": cells, "서술": desc, "판정 칸": len(fam), "우연 기대": round(len(fam) * 0.05, 1), "살아남음": len(surv)}
    (results_dir() / "kr_flow_items.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for c_ in cells:
        print(c_["칸"], c_.get("사건 수 2010 – 2015 · 앞 · 최근", c_.get("n 사건 · 나머지(2016 – )")), c_.get("차이 앞/최근"), c_.get("최근 CI"), c_.get("최근1/최근2"),
              c_.get("따라가기 판정"), "/", c_.get("되돌림 판정"), c_.get("q") and round(c_["q"], 3), "old", c_.get("2010 – 2015 차이(서술)"), "S" if c_["살아남음"] else "")
    print(json.dumps({k: v for k, v in res.items() if k != "칸"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
