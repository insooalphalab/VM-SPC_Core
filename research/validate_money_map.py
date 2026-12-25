"""9.357 거래대금 지도(대금 몰림 층 ① 이틀 · ② 한 주 · ③ 한 달) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

정의는 허브 2_kr_market/money_map.py compute()와 같게(그 시점까지 일봉으로). 패널 · 결과 · 판정은 9.320 – 9.355(flow_scan2 base, judged).

  python research/validate_money_map.py   → results/money_map.json · money_map_cells.csv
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

import validate_box as vb
import validate_fail_doe_market as m
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_flow_scan2 import CTRL, PARTS as PARTS2, judged
from validate_hub_themes2 import bh

MULT, MIN_TV, BASE_N = 2.0, 1e9, 20
CELLS = {(1, 1, 1): "세 층 모두", (1, 1, 0): "이틀 + 한 주", (1, 0, 0): "이틀만", (1, 0, 1): "이틀 + 한 달",
         (0, 1, 1): "한 주 + 한 달", (0, 1, 0): "한 주만", (0, 0, 1): "한 달만"}
Y2025 = pd.Timestamp("2025-01-01")
START = pd.Timestamp("2016-01-01")
vb.BLOCK = 63


def flags(P: pd.DataFrame) -> pd.DataFrame:
    f = results_dir() / "money_map_parts.pkl"
    if f.exists():
        return pd.read_pickle(f)
    k = load_bars(LONG_HISTORY, "069500").close.astype(float)
    k.index = pd.to_datetime(k.index)
    out = {c: np.full(len(P), np.nan) for c in ("l1", "l2", "l3", "cut", "tv5", "tv20p", "ok", "r18")}
    rows = P[P.wk | P.mo]
    for i, (code, g) in enumerate(rows.groupby("code", observed=True)):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)
        b.index = pd.to_datetime(b.index)
        c, o = b.close.astype(float), b.open.astype(float)
        tv = c * b.volume.astype(float)
        prior = tv.shift(1).rolling(BASE_N, min_periods=BASE_N).mean()
        ratio = tv / prior
        hit = (ratio >= MULT)
        b5 = tv.shift(5).rolling(BASE_N, min_periods=BASE_N).mean()       # 창 시작 전 20일(고정)
        b20 = tv.shift(20).rolling(BASE_N, min_periods=BASE_N).mean()
        n5 = sum((tv.shift(j) >= MULT * b5) for j in range(5))
        n20 = sum((tv.shift(j) >= MULT * b20) for j in range(20))
        prev2 = hit.shift(1, fill_value=False) & hit.shift(2, fill_value=False)
        ok = prior >= MIN_TV
        kk = k.reindex(c.index)
        r18 = (c.shift(-18) / o.shift(-1) - 1) - (kk.shift(-18) / kk - 1)
        ser = {"l1": (hit & hit.shift(1, fill_value=False)).astype(float), "l2": (n5 >= 3).astype(float), "l3": (n20 >= 5).astype(float),
               "cut": (prev2 & ~hit).astype(float), "tv5": tv.rolling(5).mean(), "tv20p": tv.shift(5).rolling(20).mean(),
               "ok": ok.astype(float), "r18": r18 * 100}
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        for kx, s in ser.items():
            out[kx][idx] = s.reindex(dts).to_numpy(float)
        if i % 200 == 0:
            print("flags", i, flush=True)
    F = pd.DataFrame(out, index=P.index)
    for kx in ("l1", "l2", "l3", "cut"):
        F[kx] = F[kx].where(F.ok == 1)
    F.to_pickle(f)
    return F


def spread(P, sel, a: pd.Series, b: pd.Series, H: int) -> pd.Series:
    """날짜별 (a 종목 평균 x) − (b 종목 평균 x), a · b는 0/1."""
    d = pd.DataFrame({"date": P.date, "x": P[f"x{H}"], "a": a, "b": b})[sel].dropna()
    ga = d[d.a > 0.5].groupby("date").x.agg(["mean", "size"])
    gb = d[d.b > 0.5].groupby("date").x.agg(["mean", "size"])
    j = ga.join(gb, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.size_a >= 5) & (j.size_b >= 5)]
    s = (j.mean_a - j.mean_b)
    s.index = pd.DatetimeIndex(s.index)
    return s


def row(group, name, H, s, rng) -> dict:
    if len(s) < 40:
        return {"묶음": group, "칸": name, "결과": H, "판정": "판단 불가", "p": None, "날 수": int(len(s))}
    j = judged(s, rng)
    r = s[s.index >= m.SPLIT]
    best = j["따라가기 판정"] if j["계수 앞/최근"][1] >= 0 else j["되돌림 판정"]
    return {"묶음": group, "칸": name, "결과": H, "방향(최근)": "좋음" if j["계수 앞/최근"][1] >= 0 else "약함(피하기)",
            "앞 · 최근": j["계수 앞/최근"], "최근 2025 – 뺌": round(float(r[r.index < Y2025].mean()), 3), "최근 CI": j["최근 CI"],
            "최근1/최근2": j["최근1/최근2"], "판정": best, "따라가기 판정": j["따라가기 판정"], "되돌림 판정": j["되돌림 판정"],
            "p": j["p"], "날 수 앞/최근": j["날 수 앞/최근"]}


def tiers() -> dict:
    from universe_all import all_common_stocks
    out, cnt = {}, {"kospi": 0, "kosdaq": 0}
    cut = {"kospi": (100, 300), "kosdaq": (100, 400)}
    for c, _, mk in all_common_stocks():
        cnt[mk] += 1
        a, b = cut[mk]
        out[c] = f"{'코스피' if mk == 'kospi' else '코스닥'} {'대형' if cnt[mk] <= a else '중형' if cnt[mk] <= b else '소형'}"
    return out


def fm(P, sel, flag: pd.Series, extra: dict, H: int) -> pd.Series:
    d = pd.DataFrame({"date": P.date, "ind": P.ind, "y": P[f"x{H}"], "v": flag, **{k: P[f"q_{k}"] for k in CTRL}, **extra})[sel].dropna()
    ex = list(extra)
    cols = ["y", "v"] + CTRL + ex
    d[cols] = d[cols] - d.groupby(["date", "ind"], observed=True)[cols].transform("mean")
    out = {}
    for dt, g in d.groupby("date"):
        if len(g) < 100 or g.v.abs().sum() < 1:
            continue
        X = g[["v"] + CTRL + ex].to_numpy(float)
        out[dt] = np.linalg.lstsq(X, g.y.to_numpy(float), rcond=None)[0][0]
    s = pd.Series(out)
    s.index = pd.DatetimeIndex(s.index)
    return s


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = pd.read_pickle(PARTS2 / "base.pkl")
    F = flags(P)
    print("flags ready", flush=True)
    rows = []
    for H in (5, 20, 60):
        sel = (P.wk if H == 5 else P.mo) & (P.date >= START) & (F.ok == 1)
        for k, nm in (("l1", "① 이틀"), ("l2", "② 한 주"), ("l3", "③ 한 달")):
            rows.append(row("A 층", nm, H, spread(P, sel, F[k], 1 - F[k], H), rng))
        none = ((F.l1 == 0) & (F.l2 == 0) & (F.l3 == 0)).astype(float)
        for key, nm in CELLS.items():
            mk = ((F.l1 == key[0]) & (F.l2 == key[1]) & (F.l3 == key[2])).astype(float)
            rows.append(row("A 7칸", nm, H, spread(P, sel, mk, none, H), rng))
        rows.append(row("A 끊김", "끊김(2일+ 연속 뒤 미달)", H, spread(P, sel, F.cut, 1 - F.cut, H), rng))
        all3 = ((F.l1 == 1) & (F.l2 == 1) & (F.l3 == 1)).astype(float)
        only1 = ((F.l1 == 1) & (F.l2 == 0) & (F.l3 == 0)).astype(float)
        rows.append(row("A 이어짐", "세 층 모두 − 이틀만", H, spread(P, sel, all3, only1, H), rng))
    # B 시장 × 규모
    T = tiers()
    seg = P.code.astype(str).map(T)
    for H in (5, 20, 60):
        sel = (P.wk if H == 5 else P.mo) & (P.date >= START) & (F.ok == 1) & seg.notna()
        d = pd.DataFrame({"date": P.date, "seg": seg, "tv5": F.tv5, "tv20p": F.tv20p, "x": P[f"x{H}"]})[sel].dropna()
        g = d.groupby(["date", "seg"]).agg(tv5=("tv5", "sum"), tv20p=("tv20p", "sum"), x=("x", "mean"), n=("x", "size")).reset_index()
        g = g[g.n >= 10]
        g["r"] = g.tv5 / g.tv20p
        top = g.loc[g.groupby("date").r.idxmax()].set_index("date")
        allm = d.groupby("date").x.mean()
        rest = (allm * d.groupby("date").size() - top.x * top.n) / (d.groupby("date").size() - top.n)
        s = (top.x - rest.reindex(top.index)).dropna()
        s.index = pd.DatetimeIndex(s.index)
        rows.append(row("B 시장 × 규모", "대금 쏠림 1위 칸 − 나머지", H, s, rng))
        if H == 20:
            seg_share = top.seg.value_counts(normalize=True).round(3).to_dict()
    # C 겹침 뺀 뒤(월말)
    X9, C9 = pd.read_pickle(results_dir() / "stock_combo_parts.pkl")
    mom = C9["9 12-1 모멘텀"]
    comp = C9.mean(axis=1)
    for H in (20, 60):
        sel = P.mo & (P.date >= START) & (F.ok == 1)
        for k, nm in (("l1", "① 이틀"), ("l2", "② 한 주"), ("l3", "③ 한 달")):
            s = fm(P, sel, F[k], {"mom": mom, "comp": comp}, H)
            rows.append(row("C 겹침 뺀 뒤", f"{nm} (CTRL + 모멘텀 + 9.355 합성)", H, s, rng))

    for r, q in zip(rows, bh([r["p"] for r in rows])):
        r["q"] = q
    ps = [r["p"] for r in rows if r["p"] is not None]
    desc = {"요약": {"칸": len(rows), "p 계산": len(ps), "p<0.05": sum(p < 0.05 for p in ps), "우연 기대": round(0.05 * len(ps), 1),
                    "살아남음 q≤0.10": sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10),
                    "판정 수": pd.Series([r["판정"] for r in rows]).value_counts().to_dict()}}
    selm = P.mo & (P.date >= START) & (F.ok == 1)
    d = pd.DataFrame({"l1": F.l1, "l2": F.l2, "l3": F.l3, "mom": mom, "r20": P.groupby("date").r20p.rank(pct=True), "comp": comp,
                      "date": P.date})[selm].dropna()
    d["comp_q"] = d.groupby("date").comp.rank(pct=True)
    over = {}
    for k in ("l1", "l2", "l3"):
        on = d[d[k] == 1]
        over[k] = {"켜진 비율": round(float(d[k].mean()), 3), "모멘텀 상위 1/3": round(float((on.mom > 1 / 6).mean()), 3),
                   "직전 20일 상위 1/3": round(float((on.r20 > 2 / 3).mean()), 3), "9.355 합성 하위 1/5": round(float((on.comp_q <= 0.2).mean()), 3)}
    over["평소(전 종목)"] = {"모멘텀 상위 1/3": round(float((d.mom > 1 / 6).mean()), 3), "직전 20일 상위 1/3": round(float((d.r20 > 2 / 3).mean()), 3),
                         "9.355 합성 하위 1/5": round(float((d.comp_q <= 0.2).mean()), 3)}
    desc["겹침(월말, 켜진 종목 중 비율 vs 평소)"] = over
    desc["B 쏠림 1위 칸 분포(월말)"] = seg_share
    w = pd.DataFrame({"date": P.date, "any": ((F.l1 == 1) | (F.l2 == 1) | (F.l3 == 1)).astype(float), "r18": F.r18})[P.wk & (P.date >= START) & (F.ok == 1)].dropna()
    hitr = lambda z: round(float((z.r18 > 0).mean()), 3)
    desc["머니맵 비교 — 다음 18일 KODEX 200 앞선 비율(주말)"] = {
        "층 켜짐": hitr(w[w["any"] == 1]), "전 종목": hitr(w), "층 켜짐 · 2025 – 뺌": hitr(w[(w["any"] == 1) & (w.date < Y2025)]),
        "전 종목 · 2025 – 뺌": hitr(w[w.date < Y2025]), "층 켜짐 주 · 종목 수": int((w["any"] == 1).sum()),
        "층 켜짐 평균 초과(%)": round(float(w[w["any"] == 1].r18.mean()), 2), "전 종목 평균 초과(%)": round(float(w.r18.mean()), 2)}
    for k in ("l1", "l2", "l3"):
        z = pd.DataFrame({"f": F[k], "r18": F.r18})[P.wk & (P.date >= START) & (F.ok == 1)].dropna()
        desc["머니맵 비교 — 다음 18일 KODEX 200 앞선 비율(주말)"][f"{k} 켜짐"] = hitr(z[z.f == 1])

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "money_map_cells.csv", index=False, encoding="utf-8-sig")
    (out / "money_map.json").write_text(json.dumps({"칸": rows, "서술": desc}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["묶음"], "|", r["칸"], "|", r["결과"], "|", r.get("방향(최근)"), r.get("앞 · 최근"), "25뺌", r.get("최근 2025 – 뺌"), r["판정"], "p", r["p"], "q", r["q"])
    print(json.dumps(desc, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
