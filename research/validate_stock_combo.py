"""9.355 종목 단위 신호 합성 점수 · 체크리스트 — 고정 목록 vs 걷는 앞 고르기 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

패널 · 측정은 9.320 – 9.332 캐시(flow_scan2 · flow_scan3 · wide_cross · ma_scan parts) 재사용.

  python research/validate_stock_combo.py   → results/stock_combo.json · stock_combo_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from fundamentals import quarterly
from rejudge_top_rules import judge
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import SUBJ, boot_p, wait_hub_window
from validate_flow_scan2 import PARTS as PARTS2
from validate_flow_scan3 import f_values, h_values, keeps
from validate_hub_themes2 import bh

START, WF0, Y2025 = pd.Timestamp("2016-01-01"), pd.Timestamp("2019-01-01"), pd.Timestamp("2025-01-01")
BLK = {20: 63, 60: 126}
ITEMS = ["1 연기금 연속 5일+", "2 기관 꾸준함", "3 양인 주체 수 상위", "4 공매도 비중 상위", "5 ROC20 ∧ 개인20", "6 실적 서프라이즈",
         "7 매물대 상위", "8 120일선 기울기 상위", "9 12-1 모멘텀", "10 외국인+기관 20일 상위", "11 개인 20일 상위"]


def surprise(P: pd.DataFrame) -> np.ndarray:
    """9.304 정의: 영업이익 YoY ÷ 매출, 발표일 = 잠정실적 먼저. 월말 행마다 직전 63거래일 안 마지막 발표 값."""
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    op, rv = quarterly(fin, "op"), quarterly(fin, "rev")
    df = op.merge(rv[["stock_code", "year", "q", "value"]].rename(columns={"value": "rev"}), on=["stock_code", "year", "q"])
    df["year"], df["q"] = df["year"].astype(int), df["q"].astype(int)
    prev = df[["stock_code", "year", "q", "value"]].assign(year=lambda z: z.year + 1).rename(columns={"value": "op_prev"})
    df = df.merge(prev, on=["stock_code", "year", "q"])
    df = df[df.rev > 0]
    df["sue"] = (df["value"] - df["op_prev"]) / df["rev"]
    df = df.dropna(subset=["sue"])
    qend = pd.to_datetime(df["year"].astype(str) + df["q"].map({1: "0331", 2: "0630", 3: "0930", 4: "1231"}), format="%Y%m%d")
    df["qend"], df["rep"] = qend.to_numpy(), pd.to_datetime(df["rcept_dt"], format="%Y%m%d")
    pre = pd.read_csv(data_dir() / "_dart" / "prelim.csv", dtype={"stock_code": str, "rcept_dt": str})
    pre["d"] = pd.to_datetime(pre["rcept_dt"], format="%Y%m%d")
    pre = pre.groupby("stock_code")["d"].apply(lambda s: np.sort(s.to_numpy()))
    ann = []
    for _, r in df.iterrows():
        a, ds = r.rep, pre.get(r.stock_code)
        if ds is not None:
            mm = ds[(ds > np.datetime64(r.qend)) & (ds <= np.datetime64(r.rep))]
            if len(mm):
                a = pd.Timestamp(mm[0])
        ann.append(a)
    df["ann"] = ann
    out = np.full(len(P), np.nan)
    cal = load_bars(LONG_HISTORY, "069500").index
    mo = P[P.mo]
    for code, g in mo.groupby("code", observed=True):
        e = df[df.stock_code == code].sort_values("ann")
        if e.empty:
            continue
        for i, d in zip(g.index, g.date):
            p = cal.searchsorted(d, side="right") - 1
            lo = cal[max(p - 63, 0)]
            w = e[(e.ann > lo) & (e.ann <= d)]
            if len(w):
                out[i] = w.sue.iloc[-1]
    return out


def mom12_1(P: pd.DataFrame) -> np.ndarray:
    out = np.full(len(P), np.nan)
    for code, g in P[P.mo].groupby("code", observed=True):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        c = m.clean(b).close.astype(float)
        pos = c.index.get_indexer(pd.DatetimeIndex(g.date), method="pad")
        cv = c.to_numpy()
        ok = pos >= 250
        r = np.full(len(pos), np.nan)
        r[ok] = cv[pos[ok] - 20] / cv[pos[ok] - 250] - 1
        out[g.index.to_numpy()] = r
    return out


def build(P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """항목 점수(+1 / −1 / 0)와 밑 값 방향 순위(합성용)."""
    f = results_dir() / "stock_combo_parts.pkl"
    if f.exists():
        return pd.read_pickle(f)
    mo = P.mo.to_numpy()
    date = P.date
    rk = lambda v: pd.Series(v, index=P.index).where(mo).groupby(date).rank(pct=True)
    W = pd.read_pickle(results_dir() / "wide_cross_parts" / "measures.pkl")
    MA = pd.read_pickle(results_dir() / "ma_scan_parts" / "measures.pkl")
    K = keeps()
    k2 = lambda subj, mm: pickle.load(open(PARTS2 / f"subj_{SUBJ.index(subj):02d}.pkl", "rb"))["keep"][mm]
    pen = k2("연기금", "m6")
    ind20, fi20 = k2("개인", "m4"), k2("외국인+기관", "m4")
    f3 = f_values(P, K)["f3"]
    ss = h_values(P)["h_ss20"]
    sue, mom = surprise(P), mom12_1(P)
    print("raw ready", flush=True)
    V = {"pen": pen, "inst": W["inst_15"].to_numpy(), "f3": f3, "ss": ss, "r20": P.r20p.to_numpy(), "ind20": ind20, "sue": sue,
         "oh": W["oh250_a020"].to_numpy(), "s120": MA["s120"].to_numpy(), "mom": mom, "fi20": fi20}
    R = {k: rk(v) for k, v in V.items()}
    top10 = lambda k: np.where(R[k].isna(), np.nan, (R[k] > 0.9).astype(float))
    terc = lambda k: np.where(R[k].isna(), np.nan, np.where(R[k] > 2 / 3, 1.0, np.where(R[k] <= 1 / 3, -1.0, 0.0)))
    flag = lambda v: np.where(np.isnan(v), np.nan, (v > 0.5).astype(float))
    X = pd.DataFrame(index=P.index)
    X[ITEMS[0]] = -flag(np.asarray(pen, float))
    X[ITEMS[1]] = -flag(V["inst"])
    X[ITEMS[2]] = -top10("f3")
    X[ITEMS[3]] = -top10("ss")
    X[ITEMS[4]] = np.where(R["r20"].isna() | R["ind20"].isna(), np.nan, ((R["r20"] > 2 / 3) & (R["ind20"] > 2 / 3)).astype(float))
    X[ITEMS[5]] = terc("sue")
    X[ITEMS[6]] = -top10("oh")
    X[ITEMS[7]] = top10("s120")
    X[ITEMS[8]] = terc("mom")
    X[ITEMS[9]] = -top10("fi20")
    X[ITEMS[10]] = top10("ind20")
    X.loc[~mo] = np.nan
    # 합성용 방향 순위(0.5 중심)
    C = pd.DataFrame(index=P.index)
    C[ITEMS[0]] = X[ITEMS[0]] * 0.5
    C[ITEMS[1]] = X[ITEMS[1]] * 0.5
    C[ITEMS[2]] = -(R["f3"] - 0.5)
    C[ITEMS[3]] = -(R["ss"] - 0.5)
    C[ITEMS[4]] = ((R["r20"] - 0.5) + (R["ind20"] - 0.5)) / 2
    C[ITEMS[5]] = R["sue"] - 0.5
    C[ITEMS[6]] = -(R["oh"] - 0.5)
    C[ITEMS[7]] = R["s120"] - 0.5
    C[ITEMS[8]] = R["mom"] - 0.5
    C[ITEMS[9]] = -(R["fi20"] - 0.5)
    C[ITEMS[10]] = R["ind20"] - 0.5
    C.loc[~mo] = np.nan
    pd.to_pickle((X, C), f)
    return X, C


def views(score: pd.Series, P: pd.DataFrame, sel: pd.Series, H: int) -> dict[str, pd.Series]:
    d = pd.DataFrame({"date": P.date, "s": score, "x": P[f"x{H}"]})[sel].dropna()
    q = d.groupby("date").s.rank(pct=True, method="first")
    top = d[q > 0.8].groupby("date").x.mean()
    bot = d[q <= 0.2].groupby("date").x.mean()
    return {"상위 사기": top, "하위 피하기": -bot, "상위 − 하위": top - bot}


def jser(s: pd.Series, H: int, seed: int) -> dict:
    s = s.dropna()
    vb.BLOCK = BLK[H]
    j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)}), np.random.default_rng(seed))
    r = s[s.index >= m.SPLIT]
    return {"달": int(len(s)), "앞": j.get("R 앞"), "최근": j.get("R 최근"), "최근 CI": j.get("최근 CI"), "최근1/최근2": [j.get("R 최근1"), j.get("R 최근2")],
            "최근 2025 – 뺌": round(float(r[r.index < Y2025].mean()), 3), "이긴 달": round(float((s > 0).mean()), 3),
            "판정": j["판정"], "p": boot_p(s, np.random.default_rng(seed + 1))}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    P = pd.read_pickle(PARTS2 / "base.pkl")
    wait_hub_window()
    X, C = build(P)
    print("items ready", flush=True)
    sel = P.mo & (P.date >= START)
    S = X.sum(axis=1, min_count=6)
    Cs = C.mean(axis=1)
    S_tb = S + 0.001 * Cs
    months = pd.DatetimeIndex(sorted(P.date[sel].unique()))

    # 항목별 월 차이(+1 − −1, 한쪽 항목은 켜짐 − 0), x60 · x20
    def item_diff(col: str, H: int) -> pd.Series:
        """+ 이면 원 방향대로 일함: +1 − −1(양쪽), +1 − 0(+1만), 0 − −1(−1만)."""
        d = pd.DataFrame({"date": P.date, "v": X[col], "x": P[f"x{H}"]})[sel].dropna()
        g = d.groupby(["date", "v"]).x.mean().unstack()
        has = lambda v: v in g.columns and g[v].notna().sum() > 12
        if has(1.0):
            return g[1.0] - (g[-1.0] if has(-1.0) else g[0.0])
        return g[0.0] - g[-1.0]
    D60 = {c: item_diff(c, 60) for c in ITEMS}
    D20 = {c: item_diff(c, 20) for c in ITEMS}

    # 걷는 앞 가중
    wts = pd.DataFrame(0.0, index=months[months >= WF0], columns=ITEMS)
    for t in wts.index:
        cut = t - pd.DateOffset(months=3)
        for c in ITEMS:
            z = D60[c][(D60[c].index >= START) & (D60[c].index <= cut)].dropna()
            if len(z) < 24:
                continue
            ts = z.mean() / (z.std() / np.sqrt(len(z) / 3))
            if abs(ts) >= 2:
                wts.at[t, c] = np.sign(z.mean())
    wrow = wts.reindex(P.date.where(sel)).to_numpy()
    xs = X.to_numpy(float)
    # item_diff가 + 이면 원 방향대로 일함 → 가중 +1을 항목 점수(+1 / −1)에 곱하면 방향이 맞음
    Wsc = pd.Series(np.nansum(np.where(np.isnan(xs), 0, xs) * np.nan_to_num(wrow), axis=1), index=P.index).where(sel & (P.date >= WF0))
    Wc = pd.Series(np.nansum(np.nan_to_num(C.to_numpy(float)) * np.nan_to_num(wrow), axis=1), index=P.index).where(sel & (P.date >= WF0))
    Wsc_tb = Wsc + 0.001 * Wc

    rows = []
    for H in (20, 60):
        for nm, sc, lo in (("A 고정 S", S_tb, START), ("A 고정 C", Cs, START), ("B 걷는 앞 W_S", Wsc_tb, WF0), ("B 걷는 앞 W_C", Wc, WF0)):
            for vn, ser in views(sc, P, sel & (P.date >= lo), H).items():
                rows.append({"칸": f"{nm} · {vn} · {H}일", "묶음": nm[0], **jser(ser, H, 11)})
        f5 = pd.DataFrame({"date": P.date, "f": X[ITEMS[4]], "x": P[f"x{H}"]})[sel].dropna()
        rows.append({"칸": f"기준 9.332 칸 켜짐 사기 · {H}일", "묶음": "기준", **jser(f5[f5.f == 1].groupby("date").x.mean(), H, 21)})
        f2 = pd.DataFrame({"date": P.date, "f": X[ITEMS[1]], "x": P[f"x{H}"]})[sel].dropna()
        rows.append({"칸": f"기준 기관 꾸준함 피하기 · {H}일", "묶음": "기준", **jser(-f2[f2.f == -1].groupby("date").x.mean(), H, 22)})
        un = (X[ITEMS[:4]] == -1).any(axis=1).where(X[ITEMS[:4]].notna().all(axis=1))
        fu = pd.DataFrame({"date": P.date, "f": un, "x": P[f"x{H}"]})[sel].dropna()
        rows.append({"칸": f"기준 9.325 합집합 피하기 · {H}일", "묶음": "기준", **jser(-fu[fu.f == 1].groupby("date").x.mean(), H, 23)})
        rows.append({"칸": f"기준 모멘텀만 상위 − 하위 · {H}일", "묶음": "기준", **jser(views(C[ITEMS[8]], P, sel, H)["상위 − 하위"], H, 24)})
    for r, q in zip(rows, bh([r["p"] for r in rows])):
        r["q"] = q
        if r["묶음"] == "A" and r["판정"] == "검증됨":
            r["판정"] = "최근경향"   # 사후 선택 목록 상한

    desc = {}
    f = lambda s: [round(float(s[s.index < m.SPLIT].mean()), 3), round(float(s[s.index >= m.SPLIT].mean()), 3),
                   round(float(s[(s.index >= m.SPLIT) & (s.index < Y2025)].mean()), 3)]
    desc["항목 단독 월 차이 x60(앞 · 최근 · 2025 – 뺀 최근; + = 원 방향대로 일함)"] = {c: f(D60[c]) for c in ITEMS}
    desc["항목 단독 월 차이 x20"] = {c: f(D20[c]) for c in ITEMS}
    xm = X[sel]
    corr = xm.corr()
    lam = np.linalg.eigvalsh(corr.fillna(0).to_numpy())
    desc["실효 항목 수"] = round(float(lam.sum() ** 2 / (lam ** 2).sum()), 2)
    desc["항목 간 상관(|ρ| ≥ 0.15)"] = {f"{a} ~ {b}": round(float(corr.loc[a, b]), 2) for i, a in enumerate(ITEMS) for b in ITEMS[i + 1:] if abs(corr.loc[a, b]) >= 0.15}
    desc["항목 켜진 비율(+1 · −1)"] = {c: [round(float((xm[c] == 1).mean()), 3), round(float((xm[c] == -1).mean()), 3)] for c in ITEMS}
    desc["걷는 앞 넣은 달 비율 · 마지막 부호"] = {c: [round(float((wts[c] != 0).mean()), 2), int(wts[c].iloc[-1])] for c in ITEMS}
    # 짝 차이: W_S 상위 1/5 − 9.332 칸 · 모멘텀 상위 1/5 (같은 달, x60)
    vW = views(Wsc_tb, P, sel & (P.date >= WF0), 60)["상위 사기"]
    v5 = pd.DataFrame({"date": P.date, "f": X[ITEMS[4]], "x": P.x60})[sel].dropna()
    v5 = v5[v5.f == 1].groupby("date").x.mean()
    vM = views(C[ITEMS[8]], P, sel, 60)["상위 사기"]
    desc["W_S 상위 1/5 − 9.332 칸 · − 모멘텀 상위 1/5 (x60, 2019 – 앞 · 최근 · 2025 – 뺌)"] = [f((vW - v5).dropna()), f((vW - vM).dropna())]
    # RS 70 대리 겹침 · 회전율
    d = pd.DataFrame({"date": P.date, "code": P.code, "w": Wsc_tb, "mom": C[ITEMS[8]] + 0.5})[sel & (P.date >= WF0)].dropna()
    d["top"] = d.groupby("date").w.rank(pct=True, method="first") > 0.8
    desc["W_S 상위 1/5 중 12-1 모멘텀 순위 ≥ 0.7 비율"] = round(float((d[d.top].mom >= 0.7).mean()), 3)
    sets = d[d.top].groupby("date").code.apply(set)
    desc["W_S 상위 1/5 월 회전율"] = round(float(np.mean([1 - len(a & b) / len(b) for a, b in zip(sets.iloc[:-1], sets.iloc[1:])])), 3)
    desc["달 수"] = {"전체": int(len(months)), "걷는 앞": int(len(wts))}

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "stock_combo_cells.csv", index=False, encoding="utf-8-sig")
    (out / "stock_combo.json").write_text(json.dumps({"칸": rows, "서술": desc}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["칸"], "| 앞", r["앞"], "최근", r["최근"], "25뺌", r["최근 2025 – 뺌"], "CI", r["최근 CI"], "이긴", r["이긴 달"], r["판정"], "p", r["p"], "q", r["q"])
    print(json.dumps(desc, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
