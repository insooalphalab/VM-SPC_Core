"""9.354 남은 약한 방향 신호 8개 체크리스트 — 고정 목록 점수 vs 걷는 앞 고르기 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

항목 정의는 원 검증(9.336 · 9.294 · 9.348 · 9.338 · 9.339 · 9.351 · 9.342) 그대로 월말 값으로. 허브 파일은 읽기만.

  python research/validate_checklist_combo.py   → results/checklist_combo.json · checklist_combo_months.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub")
_sys.path.insert(0, str(HUB / "4_macro"))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_credit_adr_trend import credit_index
from validate_hub_themes2 import bh
from validate_spot_arbt import SPLIT, Y2025, scale
from validate_trendlines import diff_p

import checklist as ck

START, WF0 = pd.Timestamp("2016-01-01"), pd.Timestamp("2019-01-01")
HN = {20: 20, 60: 60, 126: 126}
BLK = {20: 21, 60: 63, 126: 126}
NAMES = ["1 매크로 부담", "2 10Y−2Y 가팔라짐", "3 신용 ÷ 지수", "4 EWY ÷ SPY 3개월", "5 VKOSPI 경보", "6 원화 고유 강세 ∧ 외국인 매도",
         "7 기관 현 · 선 동반 매수", "8 월봉 아랫꼬리"]


def exp_terc(v: pd.Series, need=12) -> pd.Series:
    """그 시점까지 쌓인 값의 3분위 → +1 상위 / −1 하위 / 0."""
    out = pd.Series(np.nan, index=v.index)
    hist = []
    for t, x in v.items():
        if pd.notna(x):
            hist.append(x)
            if len(hist) >= need:
                h = np.array(hist)
                out[t] = 1.0 if x >= np.quantile(h, 2 / 3) else (-1.0 if x <= np.quantile(h, 1 / 3) else 0.0)
    return out


def asof(s: pd.Series, ms) -> pd.Series:
    s = s.dropna().sort_index()
    return pd.Series(s.reindex(ms, method="ffill").to_numpy(), index=ms)


def items(ms: pd.DatetimeIndex, k: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame(index=ms)
    df = pd.read_csv(HUB / "4_macro" / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    # 1 부담(월말 원점수, 2006 – 기준선)
    msl = pd.date_range("2006-01-01", ms[-1], freq="ME")
    raw = pd.Series([ck.burden_at(df, t, lag=True) for t in msl], index=msl, dtype=float)
    X[NAMES[0]] = -exp_terc(raw).reindex(ms.to_period("M").to_timestamp("M")).to_numpy()
    # 2 10Y − 2Y 63일 평균의 63일 차이
    md = pd.read_csv(HUB / "4_macro" / "data" / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    a = md["INVERT_10Y2Y"].ffill().rolling(63, min_periods=50).mean()
    f2 = asof(a - a.shift(63), ms)
    X[NAMES[1]] = exp_terc(f2)
    # 3 신용 ÷ 지수 log 60일 변화 (상승 → 약함)
    ci, _ = credit_index()
    lev = np.log(ci / k.reindex(ci.index))
    X[NAMES[2]] = -exp_terc(asof(lev - lev.shift(60), ms))
    # 4 EWY ÷ SPY 3개월
    r_ = np.log((df["y_ewy"] / df["y_spy"]).dropna())
    v4 = asof(r_, ms) - pd.Series([r_[r_.index <= t - pd.DateOffset(months=3)].iloc[-1] if (r_.index <= t - pd.DateOffset(months=3)).any() else np.nan
                                    for t in ms], index=ms)
    X[NAMES[3]] = exp_terc(v4)
    # 5 VKOSPI 경보(9.339 ③) ∨ 그달 1개월 +50%
    vk = pd.read_csv(HUB / "exchange" / "2_kr_market" / "vkospi.csv", parse_dates=["date"]).set_index("date").close.dropna()
    m1 = vk - vk.reindex(vk.index - pd.DateOffset(months=1), method="ffill").to_numpy()
    up1m = (vk / vk.shift(21) - 1 >= 0.5).groupby(vk.index.to_period("M")).max()
    al = pd.Series(0.0, index=ms)
    for t in ms:
        s = vk[vk.index <= t]
        if len(s) < 300:
            al[t] = np.nan
            continue
        v, dt = s.iloc[-1], s.index[-1]
        y1 = s[s.index > dt - pd.DateOffset(years=1)]
        mm = m1[(m1.index <= dt) & (m1.index > dt - pd.DateOffset(years=3))]
        c1 = m1[m1.index <= dt].iloc[-1]
        alert = (c1 > 0 and c1 >= 1.5 * mm.std()) or (y1 <= v).mean() >= 0.9 or v >= 30
        al[t] = 1.0 if alert or bool(up1m.get(t.to_period("M"), False)) else 0.0
    X[NAMES[4]] = al
    # 6 원화 고유 몫 3개월 > 0 ∧ 외국인 60일 달러 누적 ≤ 0 (9.338 ⑤)
    lkrw, ldxy = np.log(df["y_krw"].dropna()), np.log(df["y_dxy"].dropna())
    wk = pd.DataFrame({"k": lkrw, "d": ldxy}).dropna().resample("W-FRI").last().diff().dropna()
    back = lambda s, t: s[s.index <= t - pd.DateOffset(months=3)].iloc[-1]
    own = pd.Series(np.nan, index=ms)
    for t in ms:
        w = wk[wk.index <= t].iloc[-104:]
        if len(w) > 52:
            beta = float(np.polyfit(w.d, w.k, 1)[0])
            tot = -(lkrw[lkrw.index <= t].iloc[-1] - back(lkrw, t))
            usd = -beta * (ldxy[ldxy.index <= t].iloc[-1] - back(ldxy, t))
            own[t] = tot - usd
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    usd60 = (inv.foreign_amt.astype(float) / df["y_krw"].reindex(inv.index, method="ffill")).rolling(60).sum()
    f60 = asof(usd60, ms).where(ms >= inv.index.min() + pd.Timedelta(days=90))
    X[NAMES[5]] = ((own > 0) & (f60 <= 0)).astype(float).where(own.notna() & f60.notna())
    # 7 기관 현물 · 선물 20일 동반 순매수(9.351)
    fut = pd.read_csv(HUB / "2_kr_market" / "data" / "futures_investor.csv")
    fut = fut[fut.source == "krx"]
    fut.index = pd.to_datetime(fut.date)
    s20 = scale(inv.inst_amt.astype(float)).rolling(20, min_periods=20).sum()
    f20 = scale(fut.orgn_amt.astype(float)).rolling(20, min_periods=20).sum()
    s20m, f20m = asof(s20, ms), asof(f20, ms)
    X[NAMES[6]] = ((s20m > 0) & (f20m > 0)).astype(float).where(s20m.notna() & f20m.notna())
    # 8 월봉 아랫꼬리 비율 상위 1/3 → 약함
    b = load_bars(LONG_HISTORY, "069500")
    b.index = pd.to_datetime(b.index)
    mb = b.resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    lw = (np.minimum(mb.open, mb.close) - mb.low) / (mb.high - mb.low).replace(0, np.nan)
    t8 = exp_terc(lw)
    X[NAMES[7]] = -(t8 == 1).astype(float).where(t8.notna()).reindex(ms.to_period("M").to_timestamp("M")).to_numpy()
    return X


def tstat(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    d = a.mean() - b.mean()
    se = np.sqrt(a.var() / max(len(a) / 3, 1) + b.var() / max(len(b) / 3, 1))
    return float(d), float(d / se) if se > 0 else 0.0


def jd(score: pd.Series, y: pd.Series, H: int, rng, lo=START) -> dict:
    z = pd.DataFrame({"s": score, "y": y}).dropna()
    z = z[z.index >= lo]
    A = pd.DataFrame({"code": "K", "entry_date": z.index[z.s > 0], "R": z.y[z.s > 0].to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": z.index[z.s < 0], "R": z.y[z.s < 0].to_numpy()})
    if min(len(A), len(B)) < 6 or (A.entry_date >= SPLIT).sum() < 6:
        return {"판정": "판단 불가", "p": None, "+ 달": len(A), "− 달": len(B)}
    vb.BLOCK = BLK[H]
    j = judge_diff(A, B, rng)
    rr = z[z.index >= SPLIT]
    ex = rr[rr.index < Y2025]
    return {"+ 달": int(len(A)), "− 달": int(len(B)), "앞": j["앞"], "최근": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]],
            "최근 2025 – 뺌": round(float(ex.y[ex.s > 0].mean() - ex.y[ex.s < 0].mean()), 3) if (ex.s > 0).any() and (ex.s < 0).any() else None,
            "스피어만 앞 · 최근": [round(float(z[z.index < SPLIT].s.corr(z[z.index < SPLIT].y, method="spearman")), 3),
                              round(float(rr.s.corr(rr.y, method="spearman")), 3)],
            "판정": j["판정"], "p": diff_p(A, B, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna().astype(float)
    k.index = pd.to_datetime(k.index)
    ms_all = pd.date_range("2015-01-01", k.index.max(), freq="ME")
    pos = k.index.searchsorted(ms_all, side="right") - 1
    c = k.to_numpy()
    Y = {H: pd.Series([(c[p + n] / c[p] - 1) * 100 if p + n < len(c) else np.nan for p in pos], index=ms_all) for H, n in HN.items()}
    lr = np.log(k).diff()
    RV = pd.Series([lr.iloc[p + 1:p + 61].std() * np.sqrt(252) * 100 if p + 60 < len(c) else np.nan for p in pos], index=ms_all)
    mom = pd.Series([np.sign(c[p] / c[p - 250] - 1) for p in pos], index=ms_all)
    # 결과가 다 나온 날짜(월말 + 60거래일)
    done = pd.Series([k.index[p + 60] if p + 60 < len(c) else pd.Timestamp("2100-01-01") for p in pos], index=ms_all)

    X = items(ms_all, k)
    ms = ms_all[ms_all >= START]
    X16 = X.loc[ms]
    S = X16.sum(axis=1, min_count=6)

    # B 걷는 앞
    W = pd.Series(np.nan, index=ms)
    picks = {n: [] for n in NAMES}
    for t in ms[ms >= WF0]:
        past = ms[(done.reindex(ms) < t).to_numpy()]
        sc = 0.0
        for n in NAMES:
            x, y = X16.loc[past, n], Y[60].loc[past]
            ok = x.notna() & y.notna()
            x, y = x[ok], y[ok]
            if (x == -1).sum() >= 6:
                a, b_ = y[x == 1], y[x == -1]
            else:
                a, b_ = y[x == 1], y[x == 0]
            if len(a) < 6 or len(b_) < 6:
                picks[n].append(0)
                continue
            d, ts = tstat(a, b_)
            w = float(np.sign(d)) if abs(ts) >= 1 else 0.0
            picks[n].append(w)
            if pd.notna(X16.at[t, n]):
                sc += w * X16.at[t, n]
        W[t] = sc

    rows, desc = [], {}
    for H in HN:
        y = Y[H].loc[ms]
        rows.append({"칸": f"A 고정 목록 점수 · {H}일", **jd(S, y, H, rng)})
        rows.append({"칸": f"B 걷는 앞 점수 · {H}일", **jd(W, y, H, rng, WF0)})
        rows.append({"칸": f"기준 부담만 · {H}일", **jd(X16[NAMES[0]], y, H, rng)})
        rows.append({"칸": f"기준 모멘텀만 · {H}일", **jd(mom.loc[ms], y, H, rng)})
    for r, q in zip(rows, bh([r["p"] for r in rows])):
        r["q"] = q
        if r["칸"].startswith("A") and r["판정"] == "검증됨":
            r["판정"] = "최근경향"   # 사후 선택 목록 상한

    y60 = Y[60].loc[ms]
    desc["점수 단계별 다음 60일(고정 목록, 2016 – )"] = {int(s): [int((S == s).sum()), round(float(y60[S == s].mean()), 2)] for s in sorted(S.dropna().unique())}
    desc["점수 단계별 다음 60일(걷는 앞, 2019 – )"] = {int(s): [int((W == s).sum()), round(float(y60[W == s].mean()), 2)] for s in sorted(W.dropna().unique())}
    act = X16.abs().sum(axis=1, min_count=6)
    desc["켜진 체크 수 ↔ |60일 수익| · 60일 변동성 스피어만(2016 – )"] = [round(float(act.corr(y60.abs(), method="spearman")), 3),
                                                                round(float(act.corr(RV.loc[ms], method="spearman")), 3)]
    desc["켜진 체크 수 단계별 60일 변동성"] = {int(a_): [int((act == a_).sum()), round(float(RV.loc[ms][act == a_].mean()), 2)] for a_ in sorted(act.dropna().unique())}
    C = X16.corr()
    lam = np.linalg.eigvalsh(C.fillna(0).to_numpy())
    desc["실효 항목 수"] = round(float(lam.sum() ** 2 / (lam ** 2).sum()), 2)
    desc["항목 간 상관(|ρ| ≥ 0.2)"] = {f"{a_} ~ {b_}": round(float(C.loc[a_, b_]), 2) for i, a_ in enumerate(NAMES) for b_ in NAMES[i + 1:]
                                    if abs(C.loc[a_, b_]) >= 0.2}
    desc["항목별(2016 – ) +1 · −1 · 0 달 수"] = {n: [int((X16[n] == 1).sum()), int((X16[n] == -1).sum()), int((X16[n] == 0).sum())] for n in NAMES}
    desc["항목별 단독 차이 60일(앞 · 최근, + 달 − 반대 쪽)"] = {}
    for n in NAMES:
        x = X16[n]
        other = -1 if (x == -1).sum() >= 6 else 0
        if (x == 1).sum() < 3 and other == 0:          # 한쪽(−1)만 있는 항목(8): −1 달 − 0 달을 거꾸로
            a_, b_ = y60[x == -1], y60[x == 0]
            sgn = -1
        else:
            a_, b_ = y60[x == 1], y60[x == other]
            sgn = 1
        f = lambda m_: round(float(sgn * (a_[m_(a_.index)].mean() - b_[m_(b_.index)].mean())), 2)
        desc["항목별 단독 차이 60일(앞 · 최근, + 달 − 반대 쪽)"][n] = [f(lambda i: i < SPLIT), f(lambda i: i >= SPLIT), f(lambda i: (i >= SPLIT) & (i < Y2025))]
    pk = pd.DataFrame(picks, index=ms[ms >= WF0])
    desc["걷는 앞 항목별 넣힌 달 비율 · 마지막 부호"] = {n: [round(float((pk[n] != 0).mean()), 2), int(pk[n].iloc[-1])] for n in NAMES}
    z = pd.DataFrame({"W": W, "B": X16[NAMES[0]], "M": mom.loc[ms], "y": y60}).dropna()
    desc["같은 달(2019 – ) 스피어만 W · 부담만 · 모멘텀만"] = [round(float(z[c_].corr(z.y, method="spearman")), 3) for c_ in ("W", "B", "M")]
    desc["같은 달(2019 – , 2025 – 뺌) 스피어만 W · 부담만 · 모멘텀만"] = [round(float(z[z.index < Y2025][c_].corr(z[z.index < Y2025].y, method="spearman")), 3) for c_ in ("W", "B", "M")]
    desc["지금(마지막 달)"] = {"달": str(ms[-1].date()), **{n: X16[n].iloc[-1] for n in NAMES}, "S": S.iloc[-1], "W": W.iloc[-1]}

    meta = {"칸": rows, "서술": desc}
    out = results_dir()
    pd.concat([X16, S.rename("S"), W.rename("W"), y60.rename("다음 60일")], axis=1).to_csv(out / "checklist_combo_months.csv", encoding="utf-8-sig")
    (out / "checklist_combo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
