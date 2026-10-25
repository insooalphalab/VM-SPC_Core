"""9.339 VKOSPI — 점수 · 파생 · 급등 역발상 · 허브 유동성 모니터 경보 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_vkospi.py   → results/vkospi.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUBM = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
_sys.path.insert(0, str(HUBM))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import checklist as ck
import liquidity_monitor as lm
import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

START, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2015-12-31")
HZ = {1: 21, 3: 63, 6: 126, 12: 252}


def spear(a, b):
    z = pd.DataFrame({"a": a, "b": b}).dropna()
    return float(z.a.rank().corr(z.b.rank())) if len(z) >= 20 else np.nan


def r3(x):
    return round(float(x), 3) if x is not None and np.isfinite(x) else None


def asof(s, ms):
    j = s.index.searchsorted(ms, side="right") - 1
    return pd.Series(np.where(j >= 0, s.to_numpy(float)[np.maximum(j, 0)], np.nan), index=ms)


def rank_at(s, ms, n):
    v, idx = s.to_numpy(float), s.index
    out = np.full(len(ms), np.nan)
    for i, t in enumerate(ms):
        j = idx.searchsorted(t, side="right")
        w = v[max(0, j - n):j]
        if j and len(w) >= n * 0.5:
            out[i] = (w <= w[-1]).mean()
    return pd.Series(out, index=ms)


def zchg(x, k):
    ch = x - x.shift(k)
    return ch / ch.expanding(36).std()


def jd(good, bad, H, rng):
    good, bad = good.dropna(), bad.dropna()
    g, b = good[good.index >= m.SPLIT], bad[bad.index >= m.SPLIT]
    out = {"달 수 앞 · 최근(대상)": [int((good.index < m.SPLIT).sum()), len(g)],
           "앞 차이(서술)": r3(good[good.index < m.SPLIT].mean() - bad[bad.index < m.SPLIT].mean()) if (good.index < m.SPLIT).any() else None,
           "2006 – 2015 차이(서술)": r3(good[good.index <= OLD1].mean() - bad[bad.index <= OLD1].mean()) if (good.index <= OLD1).any() else None}
    if min(len(g), len(b)) < 6:
        return {**out, "판정": "판단 불가(표본)", "p": None}
    A = pd.DataFrame({"code": "K", "entry_date": g.index, "R": g.to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": b.index, "R": b.to_numpy()})
    vb.BLOCK = HZ[H]
    j = judge_diff(A, B, rng)
    return {**out, "최근 차이": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)}


def tert(val, y, H, rng):
    z = val.dropna()
    zr = z[z.index >= m.SPLIT]
    if len(zr) < 24:
        return {"판정": "표본 부족", "p": None}
    lo, hi = zr.quantile(1 / 3), zr.quantile(2 / 3)
    return jd(y[val <= lo], y[val >= hi], H, rng)


def select(forms: dict, y6, pre, rec, rng, need=36) -> dict:
    rp = {f: spear(x[pre], y6[pre]) if x[pre].notna().sum() >= need else np.nan for f, x in forms.items()}
    valid = {f: v for f, v in rp.items() if np.isfinite(v)}
    if not valid:
        return {"판정": "판단 불가(앞 표본)", "p": None}
    best = max(valid, key=lambda f: abs(valid[f]))
    dr = 1 if valid[best] < 0 else -1
    x = forms[best]
    conf = tert(dr * x, y6, 6, rng)
    rr = spear(x[rec], y6[rec])
    return {"고른 형태": best, "권하는 방향": "+" if dr > 0 else "−", "_dr": dr, "_x": x, "앞 ρ(형태별)": {f: r3(v) for f, v in valid.items()},
            "고른 형태 6개월 ρ 앞 · 최근": [r3(valid[best]), r3(rr)], **conf}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUBM / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    vk = pd.read_csv(HUBM.parent / "exchange" / "2_kr_market" / "vkospi.csv", index_col=0, parse_dates=True)["close"].dropna().sort_index()
    kodex = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    ms = pd.date_range("2006-01-01", kodex.index.max(), freq="ME")
    c = kodex.to_numpy(float)
    pos = kodex.index.searchsorted(ms, side="right") - 1
    Y = {h: pd.Series([(c[p + n] / c[p] - 1) * 100 if p >= 0 and p + n < len(c) else np.nan for p in pos], index=ms) for h, n in HZ.items()}
    DD = {h: pd.Series([(c[p + 1:p + n + 1].min() / c[p] - 1) * 100 if p >= 0 and p + n < len(c) else np.nan for p in pos], index=ms) for h, n in HZ.items()}
    back6 = pd.Series([(c[p] / c[p - 126] - 1) * 100 if p >= 126 else np.nan for p in pos], index=ms)
    j16 = ms >= START
    pre, rec, old = j16 & (ms < m.SPLIT), ms >= m.SPLIT, ms <= OLD1
    cells = []
    # ① 단독
    mv = asof(vk, ms)
    F = {f"L{w}": rank_at(vk, ms, 252 * w) for w in (1, 3, 5, 10)}
    for k_ in (1, 3, 6, 12):
        F[f"F{k_}"] = zchg(mv, k_)
    F["Q"] = ((F["L5"] >= 0.5).astype(float) + (mv - mv.shift(6) > 0).astype(float)).where(F["L5"].notna() & mv.shift(6).notna())
    s1 = select(F, Y[6], pre, rec, rng)
    x1, dr1 = s1.pop("_x"), s1.pop("_dr")
    xc = {k_: spear((mv - mv.shift(6))[j16], back6.shift(-k_)[j16]) for k_ in range(-12, 13)}
    xv = {k_: v for k_, v in xc.items() if np.isfinite(v)}
    bk = max(xv, key=lambda k_: abs(xv[k_]))
    s1.update({"칸": "① VKOSPI 단독(앞에서 고른 형태)", "ρ 1 · 3 · 12개월 앞 · 최근": {h: [r3(spear(x1[pre], Y[h][pre])), r3(spear(x1[rec], Y[h][rec]))] for h in (1, 3, 12)},
               "낙폭 ρ 6개월 앞 · 최근": [r3(spear(x1[pre], DD[6][pre])), r3(spear(x1[rec], DD[6][rec]))], "2006 – 2015 ρ 6개월(서술)": r3(spear(x1[old], Y[6][old])),
               "교차상관": {"최대 k": bk, "최대 ρ": r3(xv[bk]), "k0": r3(xc[0]), "k+6": r3(xc[6]), "k−6": r3(xc[-6])}})
    cells.append(s1)
    # ① 지금 점수 + VKOSPI
    form = s1["고른 형태"]
    sig_vk = (2 * x1 - 1) if form.startswith("L") else ((x1 / 2).clip(-1, 1) if form.startswith("F") else x1 - 1)
    sig_vk = dr1 * sig_vk
    cur, add = [], []
    for t in ms:
        sg = []
        for _, _, _, cs in ck.CARDS:
            for label, fn, fq, d, unit in cs:
                spec = ck.SPEC.get(label)
                if spec and spec[1] == "score":
                    s_, _ = ck.signal(df, fn, fq, d, spec[0], spec[2], t, lag=True)
                    if s_ is not None:
                        sg.append(s_)
        cur.append(np.mean(sg) * 50 + 50 if len(sg) >= 10 else np.nan)
        add.append(np.mean(sg + ([sig_vk[t]] if np.isfinite(sig_vk[t]) else [])) * 50 + 50 if len(sg) >= 10 else np.nan)
    cur, add = pd.Series(cur, index=ms), pd.Series(add, index=ms)
    desc = {"지금 점수 vs 더한 점수 스피어만(6 · 12개월 × 앞 · 최근 · 2006 – 2015)": {nm: {h: [r3(spear(b[p], Y[h][p])) for p in (pre, rec, old)] for h in (6, 12)}
                                                                         for nm, b in (("지금", cur), ("더한", add))}}
    for nm, b in (("지금 점수", cur), ("VKOSPI 더한 점수", add)):
        for h in (6, 12):
            cells.append({"칸": f"① {nm} 낮음 − 높음 1/3 · {h}개월", **tert(b, Y[h], h, rng)})
    # ② 파생
    ks = df["y_ks11"].dropna()
    rv = np.log(ks).diff().rolling(20).std() * np.sqrt(252) * 100
    vrp = (vk - rv.reindex(vk.index, method="ffill")).dropna()
    vix = df["y_vix"].dropna()
    ratio = (vk / vix.reindex(vk.index, method="ffill")).dropna()
    for nm, s in (("② 변동성 위험 프리미엄(VKOSPI − 실현)", vrp), ("② VKOSPI ÷ VIX", ratio)):
        v = asof(s, ms)
        r = select({"V": v, "L3": rank_at(s, ms, 756)}, Y[6], pre, rec, rng)
        r.pop("_x", None), r.pop("_dr", None)
        cells.append({"칸": nm, **r, "2006 – 2015 V ρ 6개월(서술)": r3(spear(v[old], Y[6][old]))})
    # 급등 사건(그 달 안)
    rk1 = vk.rolling(252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    up1m = vk / vk.shift(21) - 1
    per = vk.index.to_period("M")
    defs = {"1년 상위 10%": rk1 >= 0.9, "30 넘음": vk > 30, "40 넘음": vk > 40, "1개월 +50%": up1m >= 0.5}
    ev_counts = {}
    for nm, flag in defs.items():
        mo = flag.groupby(per).max()
        evm = pd.Series(mo.reindex(ms.to_period("M")).to_numpy(), index=ms).fillna(False).astype(bool)
        ev_counts[nm] = {"앞 · 최근 · 2006 – 2015 사건 달": [int((evm & pre).sum()), int((evm & rec).sum()), int((evm & old).sum())]}
        for h in (1, 3, 6):
            cells.append({"칸": f"② 급등 {nm} 달 − 나머지 · {h}개월(역발상 + 기대)", **jd(Y[h][evm], Y[h][~evm], h, rng),
                          "낙폭 차이 최근(서술)": r3(DD[h][evm & rec].mean() - DD[h][~evm & rec].mean())})
    # ③ 모니터 VKOSPI 경보(월말)
    m1 = vk - vk.reindex(vk.index - pd.DateOffset(months=1), method="ffill").to_numpy()
    alert = pd.Series(False, index=ms)
    for i, t in enumerate(ms):
        s = vk[vk.index <= t]
        if len(s) < 300:
            continue
        v, dt = s.iloc[-1], s.index[-1]
        y1 = s[s.index > dt - pd.DateOffset(years=1)]
        mm = m1[(m1.index <= dt) & (m1.index > dt - pd.DateOffset(years=3))]
        c1 = m1[m1.index <= dt].iloc[-1]
        alert[t] = bool((c1 > 0 and c1 >= 1.5 * mm.std()) or (y1 <= v).mean() >= 0.9 or v >= 30)
    for h in (1, 3, 6):
        cells.append({"칸": f"③ 모니터 VKOSPI 경보 달 − 나머지 · {h}개월", **jd(Y[h][alert], Y[h][~alert], h, rng)})
    # 보조: 모니터 12지표 경보 개수
    cnt, avail = pd.Series(np.nan, index=ms), pd.Series(0, index=ms)
    sers = {}
    for key, name, desc_, unit, rdir, absline, grp, fn in lm.ITEMS:
        try:
            s = fn(df).dropna() if key != "vkospi" else vk
        except Exception:
            s = pd.Series(dtype=float)
        s.index = pd.to_datetime(s.index)
        sers[key] = (s.sort_index(), rdir, absline)
    for t in ms[ms >= START]:
        n_al, n_av = 0, 0
        for key, (s, rdir, absline) in sers.items():
            s_ = s[s.index <= t]
            if len(s_) < 260 or (t - s_.index[-1]).days > 10:
                continue
            n_av += 1
            v, dt = s_.iloc[-1], s_.index[-1]
            y1 = s_[s_.index > dt - pd.DateOffset(years=1)]
            prev = s_[s_.index <= dt - pd.DateOffset(months=1)]
            c1 = v - prev.iloc[-1] if len(prev) else np.nan
            mm = (s_ - s_.reindex(s_.index - pd.DateOffset(months=1), method="ffill").to_numpy()).dropna()
            sd = mm[mm.index > dt - pd.DateOffset(years=3)].std()
            pct = (y1 <= v).mean()
            rp = pct if rdir > 0 else 1 - pct
            if (np.isfinite(c1) and sd > 0 and c1 * rdir > 0 and abs(c1) >= 1.5 * sd) or rp >= 0.9 or (absline is not None and v >= absline):
                n_al += 1
        cnt[t], avail[t] = n_al, n_av
    share = cnt / avail.replace(0, np.nan)
    aux = {"지표 수(값 있는) 2016 · 2020 · 2024 · 최근": [int(avail[ms[(ms >= START)][0]]), int(avail[pd.Timestamp("2020-01-31")]), int(avail[pd.Timestamp("2024-01-31")]), int(avail.iloc[-1])]}
    for lab, sel in (("2016 – ", j16), ("앞", pre), ("최근", rec)):
        z = share[sel].dropna()
        lo, hi = z.quantile(1 / 3), z.quantile(2 / 3)
        aux[lab] = {f"{h}개월 많은 1/3 · 적은 1/3": [r3(Y[h][sel & (share >= hi)].mean()), r3(Y[h][sel & (share <= lo)].mean())] for h in (1, 3, 6)}
        aux[lab]["스피어만 6개월"] = r3(spear(share[sel], Y[6][sel]))
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        c_["살아남음"] = bool(c_.get("판정") in ("검증됨", "최근경향", "약함") and c_.get("q") is not None and c_["q"] <= 0.10)
    res = {"칸": cells, "서술": desc, "급등 사건 수": ev_counts, "모니터 경보 개수(보조 서술)": aux,
           "우연 기대": {"칸 수(p 있는)": len(fam), "기대": round(len(fam) * 0.05, 1), "실제 p < 0.05": int(sum(1 for c_ in fam if c_["p"] < 0.05)),
                     "살아남음": int(sum(c_["살아남음"] for c_ in cells))}}
    (results_dir() / "vkospi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
