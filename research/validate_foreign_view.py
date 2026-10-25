"""9.338 허브 "외국인 시선"(달러 기준) — 앞서기 · 동시 · 역인과, 부담 점수에 넣을 만한가 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_foreign_view.py   → results/foreign_view.json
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
from validate_trendlines import diff_p

HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
START, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2015-12-31")
HZ = {1: 21, 3: 63, 6: 126, 12: 252}
BLK = {1: 21, 3: 63, 6: 126, 12: 252}


def spear(a, b):
    z = pd.DataFrame({"a": a, "b": b}).dropna()
    return float(z.a.rank().corr(z.b.rank())) if len(z) >= 20 else np.nan


def asof(s: pd.Series, ms) -> pd.Series:
    j = s.index.searchsorted(ms, side="right") - 1
    return pd.Series(np.where(j >= 0, s.to_numpy(float)[np.maximum(j, 0)], np.nan), index=ms)


def months_back(s: pd.Series, ms, n) -> pd.Series:
    return asof(s, ms - pd.DateOffset(months=n)).set_axis(ms)


def tert(val, y, sel, H, rng):
    z = pd.DataFrame({"v": val, "y": y})[sel].dropna()
    if len(z) < 24:
        return {"판정": "표본 부족", "p": None}
    lo, hi = z.v.quantile(1 / 3), z.v.quantile(2 / 3)
    A = pd.DataFrame({"code": "K", "entry_date": z.index[z.v <= lo], "R": z.y[z.v <= lo].to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": z.index[z.v >= hi], "R": z.y[z.v >= hi].to_numpy()})
    vb.BLOCK = BLK[H]
    j = judge_diff(A, B, rng)
    return {"하위 − 상위 1/3": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    kodex = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    ms = pd.date_range("2006-01-01", kodex.index.max(), freq="ME")
    c = kodex.to_numpy(float)
    pos = kodex.index.searchsorted(ms, side="right") - 1
    Y = {h: pd.Series([(c[p + n] / c[p] - 1) * 100 if p >= 0 and p + n < len(c) else np.nan for p in pos], index=ms) for h, n in HZ.items()}
    back6 = pd.Series([(c[p] / c[p - 126] - 1) * 100 if p >= 126 else np.nan for p in pos], index=ms)
    j16 = ms >= START
    pre, rec, old = j16 & (ms < m.SPLIT), ms >= m.SPLIT, ms <= OLD1
    ks, krw, dxy = df["y_ks11"].dropna(), df["y_krw"].dropna(), df["y_dxy"].dropna()
    lks, lkrw, ldxy = np.log(ks), np.log(krw), np.log(dxy)
    M = {}
    for n in (1, 3, 6):
        loc = asof(lks, ms) - months_back(lks, ms, n)
        fx = -(asof(lkrw, ms) - months_back(lkrw, ms, n))
        M[f"① 달러 코스피 {n}개월"] = (np.exp(loc + fx) - 1) * 100
        M[f"① 주가 몫 {n}개월"] = (np.exp(loc) - 1) * 100
        M[f"① 환율 몫 {n}개월"] = (np.exp(fx) - 1) * 100
    wk = pd.DataFrame({"k": lkrw, "d": ldxy}).dropna().resample("W-FRI").last().diff().dropna()
    beta = pd.Series(np.nan, index=ms)
    for t in ms:
        w = wk[wk.index <= t].iloc[-104:]
        if len(w) > 52:
            beta[t] = float(np.polyfit(w.d, w.k, 1)[0])
    for n in (1, 3, 6):
        tot = -(asof(lkrw, ms) - months_back(lkrw, ms, n))
        usd = -beta * (asof(ldxy, ms) - months_back(ldxy, ms, n))
        M[f"② 원화 전체 {n}개월"] = (np.exp(tot) - 1) * 100
        M[f"② 달러 전체 몫 {n}개월"] = (np.exp(usd) - 1) * 100
        M[f"② 원화 고유 몫 {n}개월"] = (np.exp(tot - usd) - 1) * 100
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "foreign_amt", "kospi_close"], dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    f = pd.DataFrame({"amt": inv.foreign_amt.astype(float) * 1e6, "krw": krw.reindex(inv.index, method="ffill"), "kc": inv.kospi_close.astype(float)}).dropna()
    f["usd"] = f.amt / f.krw / 1e6
    for n in (5, 20, 60):
        cs = f.usd.rolling(n).sum()
        M[f"③ 외국인 {n}일 달러 누적"] = asof(cs.dropna(), ms).where(ms >= f.index.min() + pd.Timedelta(days=n * 1.5))
        M[f"③ 외국인 {n}일 ÷ 지수"] = asof((cs / f.kc).dropna(), ms).where(ms >= f.index.min() + pd.Timedelta(days=n * 1.5))
        rk = cs.rolling(756).apply(lambda w: (w <= w[-1]).mean(), raw=True)
        M[f"③ 외국인 {n}일 3년 순위"] = asof(rk.dropna(), ms).where(ms >= rk.first_valid_index() if rk.notna().any() else False)
    for a, b in (("y_ewy", "y_ewt"), ("y_ewy", "y_eem"), ("y_ewy", "y_spy")):
        r_ = np.log((df[a] / df[b]).dropna())
        for n in (1, 3, 6):
            M[f"④ {a[2:].upper()} ÷ {b[2:].upper()} {n}개월"] = (np.exp(asof(r_, ms) - months_back(r_, ms, n)) - 1) * 100
    print("measures", len(M), flush=True)
    rows = []
    for nm, v in M.items():
        v = v.astype(float)
        forms = {"V": v, "L3": v.rolling(36, min_periods=24).apply(lambda w: (w <= w[-1]).mean(), raw=True)}
        rp = {fm: spear(x[pre], Y[6][pre]) if x[pre].notna().sum() >= 36 else np.nan for fm, x in forms.items()}
        valid = {fm: r for fm, r in rp.items() if np.isfinite(r)}
        xc = {k: spear(v[j16], back6.shift(-k)[j16]) for k in range(-12, 13)}
        xv = {k: r for k, r in xc.items() if np.isfinite(r)}
        bk = max(xv, key=lambda k: abs(xv[k])) if xv else None
        k0, k6 = (xc[0] if np.isfinite(xc[0]) else None), (xc[6] if np.isfinite(xc[6]) else None)
        if k0 is not None and abs(k0) >= 0.4 and (k6 is None or abs(k6) < 0.2):
            kind = "동시 지표"
        elif bk is not None and bk < 0 and abs(xv[bk]) >= 0.3 and abs(xv[bk]) > abs(k0 or 0):
            kind = "역인과(시장이 앞섬)"
        elif bk is not None and bk > 0 and abs(xv[bk]) >= 0.3 and k6 is not None and abs(k6) >= 0.2:
            kind = f"앞섬(k {bk})"
        else:
            kind = "그 밖"
        row = {"측정": nm, "성격": kind, "교차상관": {"최대 k": bk, "최대 ρ": round(xv[bk], 3) if bk is not None else None, "k0": round(k0, 3) if k0 is not None else None,
                                                "k+6": round(k6, 3) if k6 is not None else None}}
        if not valid:
            rows.append({**row, "권고": "판단 불가(앞 표본)"})
            continue
        best = max(valid, key=lambda fm: abs(valid[fm]))
        dr = 1 if valid[best] < 0 else -1
        x = forms[best]
        conf = tert(dr * x, Y[6], rec, 6, rng)
        rr = spear(x[rec], Y[6][rec])
        same = bool(np.sign(rr) == np.sign(valid[best])) if np.isfinite(rr) else None
        rec_ = "확인" if conf["판정"] in ("검증됨", "최근경향", "약함") else ("판단 불가" if conf["판정"] == "표본 부족" else ("빼기" if same is False else "참고"))
        rows.append({**row, "고른 형태": best, "권하는 방향": "+" if dr > 0 else "−", "6개월 ρ 앞 · 최근": [round(valid[best], 3), round(rr, 3) if np.isfinite(rr) else None],
                     "1 · 3 · 12개월 ρ 최근": [round(spear(x[rec], Y[h][rec]), 3) if np.isfinite(spear(x[rec], Y[h][rec])) else None for h in (1, 3, 12)],
                     **{k: v_ for k, v_ in conf.items()}, "권고": rec_,
                     "2006 – 2015 ρ 6개월(서술)": round(spear(x[old], Y[6][old]), 3) if x[old].notna().sum() >= 24 else None})
    # ⑥ 극단 매도
    ext = []
    for n in (20, 60):
        rk = M[f"③ 외국인 {n}일 3년 순위"]
        ev = (rk <= 0.10)
        for h in (1, 3, 6):
            y = Y[h]
            ok = rk.notna() & y.notna()
            a, b = y[ok & ev], y[ok & ~ev]
            ar, br = a[a.index >= m.SPLIT], b[b.index >= m.SPLIT]
            c_ = {"칸": f"⑥ 외국인 {n}일 매도 극단(3년 하위 10%) − 나머지 · {h}개월", "해당 달 앞 · 최근": [int((a.index < m.SPLIT).sum()), len(ar)],
                  "앞 차이(서술)": round(float(a[a.index < m.SPLIT].mean() - b[b.index < m.SPLIT].mean()), 3) if (a.index < m.SPLIT).any() else None}
            if len(ar) < 6:
                ext.append({**c_, "판정": "판단 불가(표본)", "p": None})
                continue
            A = pd.DataFrame({"code": "K", "entry_date": ar.index, "R": ar.to_numpy()})
            B = pd.DataFrame({"code": "K", "entry_date": br.index, "R": br.to_numpy()})
            vb.BLOCK = BLK[h]
            j = judge_diff(A, B, rng)
            ext.append({**c_, "최근 차이": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)})
    fam = [r for r in rows if r.get("p") is not None] + [e for e in ext if e.get("p") is not None]
    for r_, q in zip(fam, bh([r["p"] for r in fam])):
        r_["q"] = q
    # ⑤ 4분면
    own3, f60 = M["② 원화 고유 몫 3개월"], M["③ 외국인 60일 달러 누적"]
    quad = {}
    for a_, am in (("원화 고유 강세", own3 > 0), ("원화 고유 약세", own3 <= 0)):
        for b_, bm in (("외국인 순매수", f60 > 0), ("외국인 순매도", f60 <= 0)):
            msk = am & bm & own3.notna() & f60.notna() & j16
            quad[f"{a_} ∧ {b_}"] = {"달": int(msk.sum()), "다음 6개월%": round(float(Y[6][msk].mean()), 2) if msk.any() else None,
                                    "다음 12개월%": round(float(Y[12][msk].mean()), 2) if msk.any() else None,
                                    "같은 달 6개월 수익%(동시)": round(float(back6[msk].mean()), 2) if msk.any() else None}
    res = {"측정": rows, "⑥ 매도 극단": ext, "⑤ 4분면(2016 – , 서술)": quad,
           "우연 기대": {"칸 수": len(fam), "기대": round(len(fam) * 0.05, 1), "실제 p < 0.05": int(sum(1 for r in fam if r["p"] < 0.05)), "q ≤ 0.10": int(sum(1 for r in fam if r["q"] <= 0.10))}}
    (results_dir() / "foreign_view.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["측정"], "|", r["성격"], r["교차상관"], "|", r.get("고른 형태"), r.get("권하는 방향"), r.get("6개월 ρ 앞 · 최근"), r.get("판정"), r.get("q") and round(r["q"], 3), "→", r["권고"], "| old", r.get("2006 – 2015 ρ 6개월(서술)"))
    print(json.dumps({"⑥": ext, "⑤": quad, "우연": res["우연 기대"]}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
