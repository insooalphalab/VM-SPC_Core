"""9.353 ADR · 수급(현물 · 선물)이 흔들림 크기 · 위험을 알려 주나 — 지금 변동성 + VKOSPI 기준선 잔차 — docs/검증/05_장세.md 사전 등록 그대로.

허브 파일(vkospi.csv · futures_investor.csv · retail_etf)은 읽기만.

  python research/validate_risk_flow.py   → results/risk_flow.json · risk_flow_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import validate_kr_flow_items as kf
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_credit_adr_trend import adr_lines
from validate_hub_themes2 import bh
from validate_spot_arbt import SPLIT, START, cell, frame, scale

HUB = kf.HUB
FUT = HUB / "2_kr_market" / "data" / "futures_investor.csv"
VK = HUB / "exchange" / "2_kr_market" / "vkospi.csv"
TRAIN0 = pd.Timestamp("2010-01-01")
HS = (20, 60)
WHO = {"외국인": ("foreign_amt", "frgn_amt"), "기관": ("inst_amt", "orgn_amt"), "개인": ("indiv_amt", "prsn_amt")}


def rank3(s: pd.Series, n=756) -> pd.Series:
    return s.rolling(n, min_periods=n // 2).rank(pct=True)


def outcomes(k: pd.Series) -> dict:
    lr = np.log(k).diff()
    out = {}
    for H in HS:
        fwd = pd.concat([k.shift(-i) for i in range(1, H + 1)], axis=1)
        full = fwd.notna().all(axis=1)
        out[f"RV{H}"] = (lr[::-1].rolling(H).std()[::-1].shift(-1) * np.sqrt(252) * 100).where(full)
        path = pd.concat([k] + [k.shift(-i) for i in range(1, H + 1)], axis=1)
        dd = (path / path.cummax(axis=1) - 1).min(axis=1) * -100
        out[f"MDD{H}"] = dd.where(full)
        out[f"닿음10 {H}"] = (fwd.min(axis=1) / k - 1 <= -0.10).astype(float).where(full)
    return out


def baseline(X: pd.DataFrame, y: pd.Series, H: int) -> pd.Series:
    idx = X.index
    pos = np.arange(len(idx))
    out = pd.Series(np.nan, index=idx)
    for ms in pd.date_range(START, idx[-1], freq="MS"):
        te = (idx >= ms) & (idx < ms + pd.offsets.MonthBegin(1))
        if not te.any():
            continue
        first = pos[te][0]
        tr = (idx >= TRAIN0) & (pos < first - H) & y.notna().to_numpy() & X.notna().all(axis=1).to_numpy()
        m = LinearRegression().fit(X[tr], y[tr])
        ok = te & X.notna().all(axis=1).to_numpy()
        out[ok] = m.predict(X[ok])
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna().astype(float)
    k.index = pd.to_datetime(k.index)
    idx = k.index
    lr = np.log(k).diff()
    vk = pd.read_csv(VK, parse_dates=["date"]).set_index("date").close.reindex(idx).ffill(limit=5)
    X = pd.DataFrame({"rv20": np.log(lr.rolling(20).std()), "rv60": np.log(lr.rolling(60).std()), "vk": np.log(vk)}, index=idx)
    O = outcomes(k)
    R, desc = {}, {}
    for nm, y in O.items():
        H = int(nm[-2:])
        p = baseline(X, y, H)
        R[nm] = (y - p).where(idx >= START)
        z = pd.DataFrame({"y": y, "p": p, "hm": y.shift(H).expanding(250).mean()}).dropna()
        z = z[z.index >= START]
        r2 = lambda s: round(float(1 - ((s.y - s.p) ** 2).sum() / ((s.y - s.hm) ** 2).sum()), 3)
        desc[f"기준선 {nm}"] = {"R²OS 앞": r2(z[z.index < SPLIT]), "R²OS 최근": r2(z[z.index >= SPLIT]),
                               "평소(2017 – )": round(float(y[idx >= START].mean()), 3)}

    # ── 측정
    M: dict[str, tuple[str, pd.Series, pd.Series | None]] = {}   # 이름 → (종류, 신호/값, 대조)
    A = adr_lines()
    adl, summ, adr20 = (A[c].reindex(idx) for c in ("adl", "summ", "adr20"))
    M["ADR · ADL 20일 기울기"] = ("연속", adl - adl.shift(20), None)
    M["ADR · 맥클렐런 합산"] = ("연속", summ, None)
    M["ADR · ADR 20일"] = ("연속", adr20, None)
    ra = rank3(adr20)
    M["ADR · ADR 20일 상위 10%"] = ("사건", ra >= 0.9, ra.notna())
    M["ADR · ADR 20일 하위 10%"] = ("사건", ra <= 0.1, ra.notna())
    kh = k.rolling(250, min_periods=200).max()
    div = (k >= 0.98 * kh) & (adl < adl.rolling(250, min_periods=200).max())
    M["ADR · 지수 신고가 근처 ∧ ADL 아님"] = ("사건", div, kh.notna() & adl.notna())

    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    fut = pd.read_csv(FUT)
    fut = fut[fut.source == "krx"]
    fut.index = pd.to_datetime(fut.date)
    spot = {w: scale(inv[c].astype(float)) for w, (c, _) in WHO.items()}
    futs = {w: scale(fut[c].astype(float)) for w, (_, c) in WHO.items()}
    cum = lambda s, w: s.rolling(w, min_periods=w).sum().reindex(idx)   # 자료 자기 거래일로 누적한 뒤 맞춤
    for W in (5, 20):
        for w in WHO:
            c = cum(spot[w], W)
            M[f"현물 · {w} {W}일 |누적|"] = ("연속", c.abs(), None)
            M[f"현물 · {w} {W}일 부호 +"] = ("사건", c > 0, c.notna() & (c != 0))
        allc = pd.concat([cum(spot[w], W) for w in WHO], axis=1)
        M[f"현물 · 주체 엇갈림 {W}일"] = ("연속", allc.max(axis=1) - allc.min(axis=1), None)
    for w in WHO:
        M[f"선물 · {w} 20일 |누적|"] = ("연속", cum(futs[w], 20).abs(), None)
    ff = cum(futs["외국인"], 20)
    rf = rank3(ff)
    M["선물 · 외국인 20일 상위 10%"] = ("사건", rf >= 0.9, rf.notna())
    M["선물 · 외국인 20일 하위 10%"] = ("사건", rf <= 0.1, rf.notna())
    M["선물 · 외국인 20일 부호 +"] = ("사건", ff > 0, ff.notna() & (ff != 0))

    tv = {c: (lambda d: d.close * d.volume)(kf.read_etf(c)) for c in ("122630", "114800", "252670")}
    T = pd.DataFrame(tv).sort_index()
    lev = np.log(T["122630"].rolling(20).mean() / (T["114800"].fillna(0) + T["252670"].fillna(0)).rolling(20).mean())
    lev = lev.where(T.index >= pd.Timestamp("2016-10-01")).reindex(idx)
    r1y = lev.rolling(250, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    M["9.344 · 레버리지 ÷ 인버스 20일"] = ("연속", lev, None)
    M["9.344 · 레버리지 쏠림 상위 10%"] = ("사건", r1y >= 0.9, r1y.notna())

    rows = []
    for mn, (kind, s, valid) in M.items():
        if kind == "연속":
            rk = rank3(s)
            valid = rk.notna()
            hi, other = valid & (rk >= 2 / 3), valid & (rk <= 1 / 3)
        else:
            valid = valid.fillna(False).astype(bool)
            hi, other = s.fillna(False).astype(bool) & valid, None
            other = valid & ~hi
        for on in O:
            H = int(on[-2:])
            for label, Yv in (("잔차", R[on]), ("원", O[on].where(idx >= START))):
                Ah, Bo = frame(hi, Yv, other)
                base = float(Yv[valid & (idx >= START)].mean())
                r = cell(Ah, Bo, H, base, rng)
                if label == "원":
                    rows[-1].update({"원 앞": r.get("앞"), "원 최근": r.get("최근"), "원 p": r.get("p"), "원 판정": r.get("판정")})
                    continue
                raw_rate = O[on][hi & (idx >= START)].mean()
                rows.append({"측정": mn, "종류": kind, "결과": on, "칸 원 평균": round(float(raw_rate), 3) if np.isfinite(raw_rate) else None,
                             "평소 원": desc[f"기준선 {on}"]["평소(2017 – )"], **r})

    q = bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = qq
    ps = [r["p"] for r in rows if r["p"] is not None]
    sign = [r for r in rows if r.get("최근") is not None]
    rawp = [r["원 p"] for r in rows if r.get("원 p") is not None]
    meta = {"칸": len(rows), "p 계산": len(ps), "p<0.05": sum(p < 0.05 for p in ps), "우연 기대 p<0.05": round(0.05 * len(ps), 1),
            "살아남음 q≤0.10": sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10),
            "앞 · 최근 부호 일치": round(float(np.mean([np.sign(r["앞"]) == np.sign(r["최근"]) for r in sign])), 3),
            "판정 수": pd.Series([r["판정"] for r in rows]).value_counts().to_dict(),
            "원(기준선 없이) p<0.05": sum(p < 0.05 for p in rawp),
            "원 BH 살아남음": sum(1 for qq in bh(rawp) if qq is not None and qq <= 0.10),
            "기준선": desc}

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "risk_flow_cells.csv", index=False, encoding="utf-8-sig")
    keep = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])[:25]
    (out / "risk_flow.json").write_text(json.dumps({"요약": meta, "상위 25칸": keep}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    for r in keep:
        print(r["측정"], r["결과"], "기대", r.get("기대"), "앞", r.get("앞"), "최근", r.get("최근"), "25뺌", r.get("최근 2025 – 뺌"),
              "칸원", r.get("칸 원 평균"), "평소", r.get("평소 원"), "날", r.get("칸 날"), r["판정"], "p", r["p"], "q", r["q"],
              "| 원 앞", r.get("원 앞"), "원 최근", r.get("원 최근"), "원 p", r.get("원 p"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
