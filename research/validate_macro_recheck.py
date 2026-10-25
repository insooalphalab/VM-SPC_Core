"""9.335 9.334 "빼기" 18체크 재검증 — 조건부 부호(금리 이유 · 국면 · 속도), 동시 · 역인과(환율), 형태 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_macro_recheck.py   → results/macro_recheck.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_macro_checklist import HUB, checks, positions, series
from validate_macro_flow import monthly, spear, tert_judge, underlying, zchg
from validate_trendlines import diff_p

START, OLD0, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2006-01-01"), pd.Timestamp("2015-12-31")
TARGET = ["5y5y 선도 기대인플레", "미 10년", "미 30년", "10년 실질금리(TIPS)", "10년 기간 프리미엄", "레버리지론 ETF 한 달", "시카고 연준 금융여건(NFCI)",
          "은행 중소기업 대출 긴축 응답", "연준 총자산 13주 변화", "역레포 잔고", "이탈리아 − 독일 10년(월)", "영국 10년(월)", "달러인덱스", "한국 ÷ 대만 ETF 3개월",
          "신흥국 ETF 한 달", "반도체 ETF 한 달", "반도체 ÷ S&P500 3개월", "엔비디아 한 달"]
RATE = {"5y5y 선도 기대인플레", "미 10년", "미 30년", "10년 실질금리(TIPS)", "10년 기간 프리미엄", "영국 10년(월)", "이탈리아 − 독일 10년(월)"}
FXMK = {"달러인덱스", "한국 ÷ 대만 ETF 3개월", "신흥국 ETF 한 달", "반도체 ETF 한 달", "반도체 ÷ S&P500 3개월", "엔비디아 한 달", "원/달러"}


def cond_cell(name, ch6: pd.Series, G: pd.Series, y: pd.Series, pre, rec, rng) -> dict:
    up = ch6 > 0
    ok = ch6.notna() & G.notna() & y.notna()
    g = (G > 0.5) & ok
    d_pre = y[pre & g & up].mean() - y[pre & g & ~up].mean()
    c = {"칸": name, "앞 상승 − 하락": round(float(d_pre), 3) if np.isfinite(d_pre) else None,
         "최근 상승 − 하락": round(float(y[rec & g & up].mean() - y[rec & g & ~up].mean()), 3) if (rec & g).sum() else None,
         "앞 · 최근 달 수(상승 · 하락)": [[int((pre & g & up).sum()), int((pre & g & ~up).sum())], [int((rec & g & up).sum()), int((rec & g & ~up).sum())]],
         "2006 – 2015 상승 − 하락(서술)": round(float(y[(G > 0.5) & ok & up & (y.index <= OLD1)].mean() - y[(G > 0.5) & ok & ~up & (y.index <= OLD1)].mean()), 3)}
    nA, nB = (rec & g & up).sum(), (rec & g & ~up).sum()
    if not np.isfinite(d_pre) or min(nA, nB) < 6:
        return {**c, "판정": "표본 부족", "p": None}
    better_up = d_pre > 0
    hi, lo = (up, ~up) if better_up else (~up, up)
    A = pd.DataFrame({"code": "K", "entry_date": y.index[rec & g & hi], "R": y[rec & g & hi].to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": y.index[rec & g & lo], "R": y[rec & g & lo].to_numpy()})
    vb.BLOCK = 126
    j = judge_diff(A, B, rng)
    return {**c, "앞에서 정한 좋은 쪽": "상승" if better_up else "하락", "최근(좋은 쪽 − 나쁜 쪽)": j["최근"], "최근 CI": j["최근 CI"],
            "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)}


def decomp_cell(name, x: pd.Series, y6, pre, rec, rng) -> dict:
    F = {f"F{k}": zchg(x, k, False) for k in (6, 12)}
    rp = {f: spear(F[f][pre], y6[pre]) for f in F}
    rr = {f: spear(F[f][rec], y6[rec]) for f in F}
    best = max(rp, key=lambda f: abs(rp[f]) if np.isfinite(rp[f]) else -1)
    dr = 1 if rp[best] < 0 else -1
    conf = tert_judge(dr * F[best], y6, rec, 6, rng)
    return {"칸": name, "고른 형태": best, "권하는 방향": "+" if dr > 0 else "−", "앞 ρ": {f: round(v, 3) for f, v in rp.items()},
            "최근 ρ": {f: round(v, 3) for f, v in rr.items()}, **conf,
            "2006 – 2015 ρ(서술)": round(spear(F[best][(F[best].index >= OLD0) & (F[best].index <= OLD1)], y6[(y6.index >= OLD0) & (y6.index <= OLD1)]), 3)}


def xcorr(d6: pd.Series, back6: pd.Series, sel) -> dict:
    xc = {k: spear(d6[sel], back6.shift(-k)[sel]) for k in range(-12, 13)}
    v = {k: x for k, x in xc.items() if np.isfinite(x)}
    bk = max(v, key=lambda k: abs(v[k])) if v else None
    r = lambda k: round(xc[k], 3) if np.isfinite(xc[k]) else None
    return {"최대 k": bk, "최대 ρ": r(bk) if bk is not None else None, "k0": r(0), "k+6": r(6), "k−6": r(-6)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    months = pd.DatetimeIndex(pd.Series(k.index, index=k.index).groupby(k.index.to_period("M")).max().to_numpy())
    months = months[months >= OLD0]
    c_ = k.to_numpy(float)
    pos = k.index.searchsorted(months, side="right") - 1
    Y = {}
    for h, n in {3: 63, 6: 126, 12: 252}.items():
        r = np.full(len(months), np.nan)
        ok = pos + n < len(c_)
        r[ok] = (c_[pos[ok] + n] / c_[pos[ok]] - 1) * 100
        Y[h] = pd.Series(r, index=months)
    back6 = pd.Series(np.where(pos >= 126, c_[pos] / c_[np.maximum(pos - 126, 0)] - 1, np.nan) * 100, index=months)
    jm = months >= START
    pre, rec = jm & (months < m.SPLIT), months >= m.SPLIT
    pre_s, rec_s = pd.Series(pre, index=months), pd.Series(rec, index=months)
    y6 = Y[6]
    # 국면
    sp, tl = df["y_spy"].dropna(), df["y_tlt"].dropna()
    rc = sp.pct_change().rolling(126).corr(tl.pct_change())
    G_corr = monthly(rc.dropna(), "d", months)
    cpi = df["f_core_cpi"].dropna()
    cpi.index = cpi.index + pd.DateOffset(months=1)
    yoy = cpi.pct_change(12) * 100
    infl = monthly(yoy.dropna(), "m", months)
    G_infl = (infl - infl.shift(12) > 0).astype(float).where(infl.notna() & infl.shift(12).notna())
    regimes = {"주식 · 채권 상관 음(성장 국면)": (G_corr < 0).astype(float).where(G_corr.notna()), "주식 · 채권 상관 양(물가 국면)": (G_corr > 0).astype(float).where(G_corr.notna()),
               "물가 상승 국면(근원 CPI 전년비 12개월 상승)": G_infl, "물가 하락 국면": (1 - G_infl)}
    cs = checks()
    byname = {c["label"]: c for c in cs}
    cells, rows = [], []
    for nm in TARGET + ["원/달러"]:
        c = byname[nm]
        s = series(df, c)
        mv = monthly(s, c["fq"], months)
        u = underlying(df, c)
        src, pct = (monthly(u, "d", months), True) if u is not None else (mv, False)
        ch6 = (src / src.shift(6) - 1) * 100 if pct else src - src.shift(6)
        z6 = zchg(src, 6, pct)
        row = {"체크": nm, "지금 방향": c["d"], "대상 18": nm in TARGET}
        # H4 형태
        forms = {"L10": positions(s, c["fq"], months, 10, True, c["d"]), "F12": zchg(src, 12, pct), "F6": z6}
        forms["Q"] = ((positions(s, c["fq"], months, 5, True, c["d"]) >= 0.5).astype(float) + (ch6 > 0).astype(float)).where(ch6.notna())
        row["H4 형태 앞 · 최근 ρ(6개월)"] = {f: [round(spear(v[pre], y6[pre]), 3), round(spear(v[rec], y6[rec]), 3)] for f, v in forms.items()}
        row["H4 형태 선택 탓"] = [f for f, (a, b) in row["H4 형태 앞 · 최근 ρ(6개월)"].items()
                              if np.isfinite(a) and np.isfinite(b) and np.sign(a) == np.sign(b) and min(abs(a), abs(b)) >= 0.2]
        row["H3 교차상관(2016 – )"] = xcorr(ch6, back6, jm)
        row["H3 교차상관(2006 – 2015 서술)"] = xcorr(ch6, back6, (months >= OLD0) & (months <= OLD1))
        my = []
        if nm in TARGET:
            fast = (z6.abs() > 1.5).astype(float).where(z6.notna())
            for lab, G in (("빠른 변화(|F6| > 1.5)", fast), ("느린 변화", 1 - fast)):
                cc = cond_cell(f"{nm} · H2 {lab}", ch6, G, y6, pre, rec, rng)
                cc.update({"체크": nm, "가설": "H2", "조건": "속도", "그룹": lab})
                cells.append(cc)
                my.append(cc)
            if nm in RATE:
                for lab, G in regimes.items():
                    cc = cond_cell(f"{nm} · H1 {lab}", ch6, G, y6, pre, rec, rng)
                    cc.update({"체크": nm, "가설": "H1", "조건": "상관 국면" if "상관" in lab else "물가 국면", "그룹": lab})
                    cells.append(cc)
                    my.append(cc)
        rows.append(row)
    # 분해
    d = {kk: monthly(df[kk].dropna(), "d", months) for kk in ("f_dgs10", "f_real10", "f_bei10", "f_tp10")}
    dec = [decomp_cell("10년 중 실질금리 몫", d["f_real10"], y6, pre, rec, rng), decomp_cell("10년 중 기대인플레 몫", d["f_bei10"], y6, pre, rec, rng),
           decomp_cell("10년 중 기간 프리미엄 몫", d["f_tp10"], y6, pre, rec, rng), decomp_cell("10년 중 기대 경로 몫(10년 − 기간 프리미엄)", d["f_dgs10"] - d["f_tp10"], y6, pre, rec, rng)]
    krw, dxy, brd = (np.log(monthly(df[kk].dropna(), "d", months)) for kk in ("y_krw", "y_dxy", "f_dtwex"))
    dk, dd_, db = krw.diff(6), dxy.diff(6), brd.diff(6)
    fit = pd.Series(np.nan, index=months)
    for i, t in enumerate(months):
        z = pd.DataFrame({"k": dk, "d": dd_, "b": db})[:t].dropna()
        if len(z) < 36:
            continue
        X = np.c_[np.ones(len(z)), z.d, z.b]
        beta = np.linalg.lstsq(X, z.k.to_numpy(), rcond=None)[0]
        if np.isfinite(dd_[t]) and np.isfinite(db[t]):
            fit[t] = beta[0] + beta[1] * dd_[t] + beta[2] * db[t]
    resid = dk - fit
    lvl_d, lvl_r = fit.cumsum(), resid.fillna(0).cumsum().where(resid.notna())
    dec += [decomp_cell("원/달러 중 달러 전체 몫", fit.fillna(0).cumsum().where(fit.notna()), y6, pre, rec, rng),
            decomp_cell("원/달러 중 원화 고유 몫", lvl_r, y6, pre, rec, rng)]
    for c in dec:
        c["가설"] = "분해"
    fx = {"원화 고유 몫 6개월 ↔ KOSPI 교차상관": xcorr(resid * 100, back6, jm), "달러 전체 몫 6개월 ↔ KOSPI 교차상관": xcorr(fit * 100, back6, jm)}
    fr = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "foreign_amt"], dtype={"date": str})
    fr.index = pd.to_datetime(fr.date)
    f6 = monthly(fr.foreign_amt.astype(float).rolling(126).sum().dropna(), "d", months)
    fx["외국인 6개월 누적 ↔ 원화 고유 몫(같은 달 · 외국인이 6개월 앞 · 원화가 6개월 앞)"] = [round(spear(f6[jm], resid[jm]), 3), round(spear(f6[jm], resid.shift(-6)[jm]), 3),
                                                                           round(spear(f6.shift(-6)[jm], resid[jm]), 3)]
    fx["외국인 6개월 누적 ↔ 달러 전체 몫(같은 달)"] = round(spear(f6[jm], fit[jm]), 3)
    fx["원화 고유 몫 분산 비중(2016 – , 6개월 변화)"] = round(float(resid[jm].var() / dk[jm].var()), 3)
    fam = cells + dec
    for c, q in zip(fam, bh([c.get("p") for c in fam])):
        c["q"] = q
        c["살아남음"] = bool(c["판정"] in ("검증됨", "최근경향", "약함") and q is not None and q <= 0.10)
    # 분류
    for row in rows:
        nm = row["체크"]
        mine = [c for c in cells if c["체크"] == nm]
        lab = None
        for c in [z for z in mine if z["살아남음"]]:
            other = [z for z in mine if z["조건"] == c["조건"] and z is not c]
            v = c["최근 상승 − 하락"] or 0
            if all(o["최근 상승 − 하락"] is None or np.sign(o["최근 상승 − 하락"]) != np.sign(v) or abs(o["최근 상승 − 하락"]) < abs(v) / 3 for o in other):
                lab = f"조건부 확인 — {c['그룹']}에서 흐름 {c['앞에서 정한 좋은 쪽']}이 좋은 쪽"
                break
        x = row["H3 교차상관(2016 – )"]
        if lab is None and x["k0"] is not None and abs(x["k0"]) >= 0.4 and (x["k+6"] is None or abs(x["k+6"]) < 0.2):
            lab = "동시 지표"
        if lab is None and x["최대 k"] is not None and x["최대 k"] < 0 and abs(x["최대 ρ"]) >= 0.3 and abs(x["최대 ρ"]) > abs(x["k0"] or 0):
            lab = "역인과(시장이 앞섬)"
        if lab is None and row["H4 형태 선택 탓"]:
            lab = f"형태 선택 탓({', '.join(row['H4 형태 선택 탓'])})"
        row["분류"] = lab or "정말 무관"
    res = {"분류": rows, "조건부 칸": cells, "분해 칸": dec, "환율 서술": fx,
           "우연 기대": {"칸 수": len(fam), "BH 전 p < 0.05 기대": round(len(fam) * 0.05, 1), "실제 p < 0.05": int(sum(1 for c in fam if c.get("p") is not None and c["p"] < 0.05)),
                     "살아남음": int(sum(c["살아남음"] for c in fam))}}
    (results_dir() / "macro_recheck.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["체크"], "|", r["분류"], "|", r["H3 교차상관(2016 – )"], "|", r["H4 형태 앞 · 최근 ρ(6개월)"])
    for c in fam:
        if c.get("p") is not None:
            print(c["칸"], c.get("앞 상승 − 하락", c.get("고른 형태")), c.get("최근 상승 − 하락", c.get("하위 − 상위 1/3")), c["판정"], round(c["q"], 3), "S" if c["살아남음"] else "")
    print(json.dumps({"분해": dec, "환율": fx, "우연": res["우연 기대"]}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
