"""9.346 엘리엇 5파 — 세는 규칙 DOE(꺾임 기준 11 × 봉 3 × 엄격도 3 × 대상 2 × 방향 2 = 396조합) × 주장 3 × 기간 2 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_elliott_doe.py   → results/elliott_doe.json · elliott_doe_cells.csv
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
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan2 import judged
from validate_hub_themes2 import bh
import us_base as ub

START = pd.Timestamp("2016-01-01")
A_LEVELS = [("pct", 0.05), ("pct", 0.10), ("pct", 0.15), ("pct", 0.20), ("pct", 0.30), ("atr", 2), ("atr", 3), ("atr", 5), ("k", 5), ("k", 10), ("k", 20)]
BARS = ("일", "주", "월")
HS = (20, 60)
EXPECT = {("Q1", "up"): -1, ("Q1", "dn"): 1, ("Q2", "up"): 1, ("Q2", "dn"): -1, ("Q3", "up"): 1, ("Q3", "dn"): -1}


def resample(b: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule is None:
        return b
    per = b.index.to_period(rule)
    g = b.groupby(per)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last()})
    out.index = pd.DatetimeIndex(g.apply(lambda z: z.index[-1]).to_numpy())
    return out


def zigzag(h, l, c, mode, par) -> list:
    """[(꺾임 봉, 확정 봉, 가격, +1 고점 / −1 저점)] — 확정은 그 봉까지 자료로."""
    n = len(h)
    piv = []
    if mode == "k":
        k = int(par)
        cand = []
        for i in range(k, n - k):
            if h[i] == h[i - k:i + k + 1].max():
                cand.append((i + k, i, h[i], 1))
            if l[i] == l[i - k:i + k + 1].min():
                cand.append((i + k, i, l[i], -1))
        cand.sort()
        for conf, i, p, t in cand:
            if piv and piv[-1][3] == t:
                if (t == 1 and p > piv[-1][2]) or (t == -1 and p < piv[-1][2]):
                    piv[-1] = (i, conf, p, t)
                continue
            piv.append((i, conf, p, t))
        return piv
    if mode == "atr":
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
        atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy()
    d, hi, hi_i, lo, lo_i = 0, h[0], 0, l[0], 0
    for i in range(1, n):
        thr_dn = hi * par if mode == "pct" else par * atr[i]
        thr_up = lo * par if mode == "pct" else par * atr[i]
        if not np.isfinite(thr_dn):
            continue
        if d >= 0 and h[i] > hi:
            hi, hi_i = h[i], i
        if d <= 0 and l[i] < lo:
            lo, lo_i = l[i], i
        if d >= 0 and l[i] <= hi - thr_dn and hi_i < i:
            piv.append((hi_i, i, hi, 1))
            d, lo, lo_i = -1, l[i], i
        elif d <= 0 and h[i] >= lo + thr_up and lo_i < i:
            piv.append((lo_i, i, lo, -1))
            d, hi, hi_i = 1, h[i], i
    return piv


def rules(p, idx, up: bool) -> tuple[bool, bool, bool]:
    """p = 6 가격(0 – 5), idx = 6 봉 위치. 상승 기준으로 맞춰 계산(하락은 부호 뒤집어 넣음)."""
    w1, w3, w5 = p[1] - p[0], p[3] - p[2], p[5] - p[4]
    c1 = p[2] > p[0] and w3 > min(w1, w5) - 1e-12 and not (w3 < w1 and w3 < w5) and p[4] > p[1]
    if not c1 or w1 <= 0 or w3 <= 0:
        return c1, False, False
    r2, r4 = (p[1] - p[2]) / w1, (p[3] - p[4]) / w3
    c2 = w3 >= 1.618 * w1 and 0.382 <= r2 <= 0.786 and 0.236 <= r4 <= 0.5
    d2, d4 = max(1, idx[2] - idx[1]), max(1, idx[4] - idx[3])
    c3 = c2 and (abs(r2 - r4) >= 0.15 or max(d2, d4) / min(d2, d4) >= 1.5)
    return c1, c2, c3


def patterns(piv, dates) -> list:
    """사건 · 대조 기록: (주장, 방향, 확정 날짜, 크기, (C1, C2, C3 충족), 되돌림(Q1 서술), 5파 ÷ 1파, 5파 ÷ (0 → 3))."""
    out, seen = [], set()
    for j in range(len(piv)):
        tail = piv[:j + 1]
        last = tail[-1]
        conf_date = dates[last[1]]
        kinds = [t for _, _, _, t in tail[-9:]]
        for up in (True, False):
            s = 1 if up else -1
            # Q1 · Q4 — 6꺾임
            if len(tail) >= 6:
                six = tail[-6:]
                want = [-s, s, -s, s, -s, s]
                if [t for *_, t in six] == want:
                    p = [s * x[2] for x in six]
                    if p[5] > p[0]:
                        key = ("Q1", up, six[5][0])
                        if key not in seen:
                            seen.add(key)
                            f = rules(p, [x[0] for x in six], up)
                            w1, w5 = p[1] - p[0], p[5] - p[4]
                            out.append(("Q1", "up" if up else "dn", conf_date, abs(six[5][2] / six[0][2] - 1), f, j,
                                        w5 / w1 if w1 > 0 else np.nan, w5 / (p[3] - p[0]) if p[3] > p[0] else np.nan))
            # Q2 — 3꺾임
            if len(tail) >= 3:
                th = tail[-3:]
                if [t for *_, t in th] == [-s, s, -s]:
                    p = [s * x[2] for x in th]
                    key = ("Q2", up, th[2][0])
                    if key not in seen:
                        seen.add(key)
                        ok = p[2] > p[0]
                        out.append(("Q2", "up" if up else "dn", conf_date, abs(th[1][2] / th[0][2] - 1), (ok, ok, ok), j, np.nan, np.nan))
            # Q3 — 9꺾임
            if len(tail) >= 9:
                nine = tail[-9:]
                if [t for *_, t in nine] == [-s, s, -s, s, -s, s, -s, s, -s]:
                    p = [s * x[2] for x in nine]
                    if p[5] > p[0] and p[7] < p[5] and p[8] < p[6]:
                        key = ("Q3", up, nine[8][0])
                        if key not in seen:
                            seen.add(key)
                            f = rules(p[:6], [x[0] for x in nine[:6]], up)
                            out.append(("Q3", "up" if up else "dn", conf_date, abs(nine[5][2] / nine[0][2] - 1), f, j, np.nan, np.nan))
    return out


def market(D: str):
    if D == "국장":
        codes = sorted(p.stem for p in (data_dir() / "_investor_detail").glob("*.csv"))
        loader = lambda c: (lambda b: m.clean(b)[["open", "high", "low", "close"]] if b is not None and len(b) > 300 else None)(load_bars(LONG_HISTORY, c))
        bench = m.clean(load_bars(LONG_HISTORY, "069500"))
    else:
        codes = sorted(ub.universe()[0])
        loader = lambda c: (lambda b: b[["open", "high", "low", "close"]] if b is not None and len(b) > 300 else None)(ub.us_bars(c))
        bench = ub.us_bars("SPY")
    return codes, loader, bench


def outcomes(daily: pd.DataFrame, bench: pd.DataFrame, dates) -> dict:
    o, c = daily.open.to_numpy(), daily.close.to_numpy()
    bo, bc = bench.open.reindex(daily.index).to_numpy(), bench.close.reindex(daily.index).to_numpy()
    pos = daily.index.searchsorted(pd.DatetimeIndex(dates), side="right")
    res = {}
    for H in HS:
        r = np.full(len(pos), np.nan)
        ok = pos + H - 1 < len(c)
        p = pos[ok]
        r[ok] = ((c[p + H - 1] / o[p]) - (bc[p + H - 1] / bo[p])) * 100
        res[H] = r
    return res


def cell_eval(rec: pd.DataFrame, Cl: int, H: int, rng) -> dict:
    """rec = 한 조합 · 한 주장 · 한 방향 기록(사건 여부 = C 수준 충족)."""
    ev = rec[f"c{Cl}"]
    rec = rec.assign(ev=ev, y=rec[f"y{H}"], mon=rec.date.dt.to_period("M"))
    rec = rec.dropna(subset=["y"])
    rec = rec[rec.date >= START]
    if rec.ev.sum() < 10:
        return {"사건 수 앞 · 최근": [int(((rec.date < m.SPLIT) & rec.ev).sum()), int(((rec.date >= m.SPLIT) & rec.ev).sum())], "판정": "표본 부족", "p": None}
    rec["sz"] = pd.qcut(rec["size"].rank(method="first"), 3, labels=False)
    ctl = rec[~rec.ev].groupby(["mon", "sz"]).y.mean()
    e = rec[rec.ev]
    mc = ctl.reindex(list(zip(e.mon, e.sz))).to_numpy()
    d = pd.Series(e.y.to_numpy() - mc, index=e.date.to_numpy()).dropna()
    d = d.groupby(level=0).mean()
    d.index = pd.DatetimeIndex(d.index)
    n_ev = [int((e.date < m.SPLIT).sum()), int((e.date >= m.SPLIT).sum())]
    if (d.index >= m.SPLIT).sum() < 30:
        return {"사건 수 앞 · 최근": n_ev, "짝 맞춘 날 수": len(d), "판정": "표본 부족", "p": None}
    vb.BLOCK = max(21, H)
    j = judged(d, rng)
    return {"사건 수 앞 · 최근": n_ev, "대조 수": int((~rec.ev).sum()), "사건 − 짝 대조 앞/최근": j["계수 앞/최근"], "최근 CI": j["최근 CI"],
            "최근1/최근2": j["최근1/최근2"], "따라가기 판정": j["따라가기 판정"], "되돌림 판정": j["되돌림 판정"], "p": j["p"],
            "사건 원 초과 평균 최근": round(float(e[e.date >= m.SPLIT].y.mean()), 3)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    cells, q4, retr = [], {}, {}
    for D in ("국장", "미장"):
        codes, loader, bench = market(D)
        series = {}
        for c in codes:
            b = loader(c)
            if b is not None:
                series[c] = b
        print(D, len(series), flush=True)
        for B, rule in zip(BARS, (None, "W-FRI", "M")):
            bars = {c: resample(b, rule) for c, b in series.items()}
            for mode, par in A_LEVELS:
                recs = []
                for c, x in bars.items():
                    h, l, cl = x.high.to_numpy(), x.low.to_numpy(), x.close.to_numpy()
                    piv = zigzag(h, l, cl, mode, par)
                    if len(piv) < 3:
                        continue
                    pats = patterns(piv, x.index)
                    if not pats:
                        continue
                    df = pd.DataFrame(pats, columns=["q", "dir", "date", "size", "f", "j", "w5w1", "w5w03"])
                    df[["c1", "c2", "c3"]] = pd.DataFrame(df.f.tolist(), index=df.index)
                    out = outcomes(series[c], bench, df.date)
                    for H in HS:
                        df[f"y{H}"] = out[H]
                    df["code"] = c
                    recs.append(df.drop(columns=["f"]))
                R = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame()
                aname = f"{'되돌림' if mode == 'pct' else 'ATR' if mode == 'atr' else '날 수'} {par if mode != 'pct' else int(par * 100)}{'%' if mode == 'pct' else '배' if mode == 'atr' else '봉'}"
                for Q in ("Q1", "Q2", "Q3"):
                    for E in ("up", "dn"):
                        sub = R[(R.q == Q) & (R.dir == E)] if len(R) else R
                        for Cl in ((1, 2, 3) if Q != "Q2" else (1, 2, 3)):
                            for H in HS:
                                if Q == "Q2" and Cl > 1:
                                    res = {"판정": "Q2는 엄격도 무관(같은 칸)", "p": None, "같은 칸": True}
                                else:
                                    res = cell_eval(sub, Cl, H, rng) if len(sub) else {"판정": "표본 부족", "p": None}
                                cells.append({"대상": D, "봉": B, "꺾임": aname, "엄격도": f"C{Cl}", "방향": "상승 5파" if E == "up" else "하락 5파", "주장": Q, "기간": H,
                                              "기대 부호": EXPECT[(Q, E)], **res})
                        if Q == "Q1" and E == "up" and len(sub):
                            ev = sub[sub.c1]
                            if len(ev) >= 30:
                                band = lambda s, lo, hi: float(((s >= lo) & (s < hi)).mean())
                                q4[f"{D} · {B} · {aname}"] = {"규칙 충족 상승 5파 수": int(len(ev)),
                                                               "5파 ÷ 1파 0.9 – 1.1 비율 · 옆 띠(0.7 – 0.9, 1.1 – 1.3) 평균": [round(band(ev.w5w1, 0.9, 1.1), 3), round((band(ev.w5w1, 0.7, 0.9) + band(ev.w5w1, 1.1, 1.3)) / 2, 3)],
                                                               "5파 ÷ (0 → 3) 0.556 – 0.680 비율 · 옆 띠 평균": [round(band(ev.w5w03, 0.556, 0.68), 3), round((band(ev.w5w03, 0.432, 0.556) + band(ev.w5w03, 0.68, 0.804)) / 2, 3)]}
                print(D, B, aname, len(R), flush=True)
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        exp = c_["기대 부호"]
        good = "따라가기 판정" if exp > 0 else "되돌림 판정"
        bad = "되돌림 판정" if exp > 0 else "따라가기 판정"
        c_["기대 방향 판정"], c_["반대 방향 판정"] = c_.get(good), c_.get(bad)
        c_["살아남음(기대 방향)"] = bool(c_.get(good) in ("검증됨",) and c_.get("q") is not None and c_["q"] <= 0.10)
        c_["살아남음(반대 방향)"] = bool(c_.get(bad) in ("검증됨",) and c_.get("q") is not None and c_["q"] <= 0.10)
    t = pd.DataFrame(cells)
    tp = t[t.p.notna()].copy()
    tp["최근 기대 방향"] = [((v[1] if isinstance(v, list) else np.nan) * e > 0) for v, e in zip(tp["사건 − 짝 대조 앞/최근"], tp["기대 부호"])]
    tp["최근 차이(기대 부호 곱)"] = [(v[1] if isinstance(v, list) else np.nan) * e for v, e in zip(tp["사건 − 짝 대조 앞/최근"], tp["기대 부호"])]
    main_eff = {}
    for fac in ("대상", "봉", "꺾임", "엄격도", "방향", "주장", "기간"):
        main_eff[fac] = {str(k): {"칸": int(len(g)), "최근 기대 방향 비율": round(float(g["최근 기대 방향"].mean()), 3),
                                  "최근 차이 평균(기대 부호 곱)": round(float(g["최근 차이(기대 부호 곱)"].mean()), 3)} for k, g in tp.groupby(fac)}
    summ = {"칸": len(cells), "p 있는 칸": len(fam), "우연 기대": round(len(fam) * 0.05, 1), "살아남음(기대 방향)": int(t["살아남음(기대 방향)"].sum()),
            "살아남음(반대 방향)": int(t["살아남음(반대 방향)"].sum()), "표본 부족 칸": int((t["판정"] == "표본 부족").sum())}
    t.to_csv(results_dir() / "elliott_doe_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "elliott_doe.json").write_text(json.dumps({"요약": summ, "주효과(서술)": main_eff, "Q4 5파 끝 자리(서술)": q4,
                                                              "살아남은 칸": [c_ for c_ in cells if c_["살아남음(기대 방향)"] or c_["살아남음(반대 방향)"]]},
                                                             ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"요약": summ, "주효과": main_eff}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
