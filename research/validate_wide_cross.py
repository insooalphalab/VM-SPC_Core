"""9.332 중요 변수 넓은 교차 — 7가족 72변형 단일(B) · 2 · 3개 조합(C, 앞에서 고르고 최근 확인) · 전체 모형(D) · 2단계
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_wide_cross.py   → results/wide_cross.json · wide_cross_b_cells.csv · wide_cross_c_cells.csv
                                              (중간 results/wide_cross_parts/: measures.pkl · b.pkl · c_selected.json · c.pkl · d.pkl)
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
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge, judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_path250 import add_long_returns
from validate_flow_scan import SUBJ, boot_p, subject_flow, wait_hub_window
from validate_flow_scan2 import CTRL, PARTS as PARTS2, raw_series
from validate_flow_scan3 import BANS
from validate_hub_themes2 import bh
from validate_indicator_scan import c_series, tertiles
from validate_ma_scan import stage2_series, topflag
from validate_pension_why import fm
from validate_trendlines import diff_p
from validate_volume_scan import PARTS as VPARTS, stock_series

vb.BLOCK = 63
PARTS = results_dir() / "wide_cross_parts"
START = pd.Timestamp("2016-01-01")
RECENT3 = pd.Timestamp("2023-10-01")
HS = (20, 60, 120)
BASE = [f"q_{k}" for k in CTRL]
BASE_NO_ADV = [c for c in BASE if c != "q_ladv"]
FAM = {1: "거래대금", 2: "개인", 3: "고가 · 저가", 4: "공매도", 5: "매물대", 6: "연기금", 7: "기관합계"}


def meas_defs() -> dict:
    d = {}
    for n in (5, 20, 60, 120, 250):
        d[f"adv{n}"] = (1, f"평균 거래대금 {n}일", False)
    d["adv20_250"] = (1, "ADV20 ÷ ADV250", False)
    d["advrk60"] = (1, "ADV20 순위 60일 변화", False)
    for n in (5, 10, 20, 40, 60, 120, 250):
        d[f"ind_a{n}"] = (2, f"개인 {n}일 누적 ÷ ADV", False)
        d[f"ind_t{n}"] = (2, f"개인 {n}일 누적 ÷ 거래대금 합", False)
        d[f"ind_p{n}"] = (2, f"개인 {n}일 누적 자기 250일 백분위", False)
    for n in (3, 5, 10):
        d[f"ind_s{n}"] = (2, f"개인 연속 순매수 {n}일+", True)
    for n in (60, 120, 250, 500):
        d[f"hi{n}"] = (3, f"종가 ÷ {n}일 최고가", False)
        d[f"lo{n}"] = (3, f"종가 ÷ {n}일 최저가", False)
    d["dsh250"] = (3, "250일 최고가 뒤 지난 날 수", False)
    for n in (5, 20, 60, 120):
        d[f"ss{n}"] = (4, f"공매도 비중 {n}일 평균", False)
    d["ss20_120"] = (4, "공매도 비중 20일 − 120일", False)
    d["ssp"] = (4, "공매도 비중 20일 자기 250일 백분위", False)
    for W in (120, 250, 500):
        for b, nm in (("a010", "위 0 – 10%"), ("a020", "위 0 – 20%"), ("a030", "위 0 – 30%"), ("a1030", "위 10 – 30%"), ("b020", "아래 0 – 20%"), ("net", "위 0 – 20 − 아래 0 – 20")):
            d[f"oh{W}_{b}"] = (5, f"매물대 {W}일 {nm}", False)
    for n in (3, 5, 10):
        d[f"pen_s{n}"] = (6, f"연기금 연속 순매수 {n}일+", True)
    d["pen_a20"], d["pen_a60"] = (6, "연기금 20일 누적 ÷ ADV", False), (6, "연기금 60일 누적 ÷ ADV", False)
    d["inst_10"], d["inst_15"], d["inst_40"] = (7, "기관 20일 중 10일+ ∧ 누적 > 0", True), (7, "기관 20일 중 15일+ ∧ 누적 > 0", True), (7, "기관 60일 중 40일+ ∧ 누적 > 0", True)
    return d


DEFS = meas_defs()
SEEN = {"ind_a5": "9.320", "ind_a20": "9.320", "ind_a60": "9.320", "ind_s5": "9.320", "ind_a120": "9.321", "ind_s3": "9.321", "ind_s10": "9.321",
        "ind_a250": "9.324", "ind_t20": "9.324", "ind_t60": "9.324", "ind_p20": "9.324", "ind_p60": "9.324", "inst_15": "9.324",
        "pen_s5": "9.320", "pen_s3": "9.321", "pen_s10": "9.321", "pen_a20": "9.320", "pen_a60": "9.320", "oh250_a020": "9.328 · 9.329", "ss20": "9.324",
        "hi250": "9.299 · 9.331"}
WITHIN = {1: ("adv5", "adv250"), 2: ("ind_a20", "ind_a250"), 3: ("hi60", "hi500"), 4: ("ss5", "ss120"), 5: ("oh250_a020", "oh250_b020"),
          6: ("pen_s5", "pen_a60"), 7: ("inst_15", "inst_40")}


def streak(s: pd.Series) -> pd.Series:
    pos = s > 0
    return pos.groupby((~pos).cumsum()).cumsum()


def measures(P: pd.DataFrame) -> pd.DataFrame:
    f = PARTS / "measures.pkl"
    if f.exists():
        return pd.read_pickle(f)
    cal = load_bars(LONG_HISTORY, "069500").index
    out = {k: np.full(len(P), np.nan, np.float32) for k in DEFS}
    mo = P.mo.to_numpy()
    for i, (code, g) in enumerate(P[P.mo].groupby("code", observed=True)):
        x = stock_series(code)
        if x is None:
            continue
        h, l, c, v = (x[k].astype(float) for k in ("high", "low", "close", "volume"))
        tv = x.value.where(x.value > 0, c * v).astype(float)
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        adv = g.adv.to_numpy(float)
        put = lambda k, ser: out[k].__setitem__(idx, ser.replace([np.inf, -np.inf], np.nan).reindex(dts).to_numpy(np.float32))
        divadv = lambda ser: np.where(adv > 0, ser.reindex(dts).to_numpy(float) / adv, np.nan)
        for n in (5, 20, 60, 120, 250):
            put(f"adv{n}", tv.rolling(n).mean())
        put("adv20_250", tv.rolling(20).mean() / tv.rolling(250).mean())
        si = subject_flow(code, "개인")
        if si is not None:
            for n in (5, 10, 20, 40, 60, 120, 250):
                cs = si.rolling(n).sum()
                out[f"ind_a{n}"][idx] = divadv(cs).astype(np.float32)
                put(f"ind_t{n}", cs / tv.reindex(si.index).rolling(n).sum())
                put(f"ind_p{n}", cs.rolling(250).rank(pct=True))
            st = streak(si)
            for n in (3, 5, 10):
                put(f"ind_s{n}", (st >= n).astype(float))
        for n in (60, 120, 250, 500):
            put(f"hi{n}", c / h.rolling(n).max())
            put(f"lo{n}", c / l.rolling(n).min())
        ha = h.to_numpy()
        dsh = np.full(len(ha), np.nan)
        if len(ha) >= 250:
            dsh[249:] = 249 - swv(ha, 250).argmax(1)
        put("dsh250", pd.Series(dsh, index=h.index))
        sh = data_dir() / "_short" / f"{code}.csv"
        if sh.exists():
            d = pd.read_csv(sh, usecols=["date", "ssts_amt_pct"], dtype={"date": str})
            d.index = pd.to_datetime(d.date)
            d = d[~d.index.duplicated()].reindex(cal[(cal >= d.index.min()) & (cal <= d.index.max())]).ffill(limit=5)
            ss = d.ssts_amt_pct.astype(float)
            for a, b in BANS:
                ss[(ss.index >= a) & (ss.index <= b)] = np.nan
            r = {n: ss.rolling(n).mean() for n in (5, 20, 60, 120)}
            for n in r:
                put(f"ss{n}", r[n])
            put("ss20_120", r[20] - r[120])
            put("ssp", r[20].rolling(250).rank(pct=True))
        cv, vv = c.to_numpy(), v.to_numpy()
        pos = x.index.get_indexer(dts)
        res = {f"oh{W}_{b}": np.full(len(pos), np.nan) for W in (120, 250, 500) for b in ("a010", "a020", "a030", "a1030", "b020", "net")}
        for j, p in enumerate(pos):
            for W in (120, 250, 500):
                if p < W:
                    continue
                rel, wv = cv[p - W:p] / cv[p] - 1, vv[p - W:p]
                tot = wv.sum()
                if tot <= 0:
                    continue
                band = lambda lo_, hi_: wv[(rel > lo_) & (rel <= hi_)].sum() / tot
                a020, b020 = band(0, 0.2), wv[(rel >= -0.2) & (rel < 0)].sum() / tot
                res[f"oh{W}_a010"][j], res[f"oh{W}_a020"][j], res[f"oh{W}_a030"][j] = band(0, 0.1), a020, band(0, 0.3)
                res[f"oh{W}_a1030"][j], res[f"oh{W}_b020"][j], res[f"oh{W}_net"][j] = band(0.1, 0.3), b020, a020 - b020
        for k, arr in res.items():
            out[k][idx] = arr.astype(np.float32)
        sp = subject_flow(code, "연기금")
        if sp is not None:
            st = streak(sp)
            for n in (3, 5, 10):
                put(f"pen_s{n}", (st >= n).astype(float))
            out["pen_a20"][idx] = divadv(sp.rolling(20).sum()).astype(np.float32)
            out["pen_a60"][idx] = divadv(sp.rolling(60).sum()).astype(np.float32)
        sk = subject_flow(code, "기관합계")
        if sk is not None:
            p20, p60, s20, s60 = (sk > 0).rolling(20).sum(), (sk > 0).rolling(60).sum(), sk.rolling(20).sum(), sk.rolling(60).sum()
            put("inst_10", ((p20 >= 10) & (s20 > 0)).astype(float).where(s20.notna()))
            put("inst_15", ((p20 >= 15) & (s20 > 0)).astype(float).where(s20.notna()))
            put("inst_40", ((p60 >= 40) & (s60 > 0)).astype(float).where(s60.notna()))
        if i % 200 == 0:
            print("measures", i, flush=True)
    T = pd.read_pickle(VPARTS / "tv20_panel.pkl")
    R = T.rank(axis=1, pct=True)
    D = R - R.shift(60)
    for code, g in P[P.mo].groupby("code", observed=True):
        if code in D.columns:
            out["advrk60"][g.index.to_numpy()] = D[code].reindex(pd.DatetimeIndex(g.date)).to_numpy(np.float32)
    M = pd.DataFrame(out, index=P.index)
    M.loc[~mo] = np.nan
    PARTS.mkdir(parents=True, exist_ok=True)
    M.to_pickle(f)
    return M


def r2_ctrl(P, val, cond, ctrl) -> float:
    d = pd.DataFrame({"date": P.date, "v": val, **{k: P[k] for k in ctrl}})[P.mo].dropna()
    y = d.v.to_numpy(float) if cond else (d.groupby("date").v.rank(pct=True) - 0.5).to_numpy()
    X = np.c_[np.ones(len(d)), d[ctrl].to_numpy(float)]
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return round(float(1 - res.var() / y.var()), 3) if y.var() > 0 else np.nan


def jboth(s: pd.Series, rng) -> dict:
    df = pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)})
    jp, jn = judge(df, rng), judge(df.assign(R=-df.R), rng)
    e, r_ = s[s.index < m.SPLIT], s[s.index >= m.SPLIT]
    return {"날 수 앞/최근": [len(e), len(r_)], "계수 앞/최근": [round(float(e.mean()), 3), round(float(r_.mean()), 3)], "최근 CI": jp.get("최근 CI"),
            "최근1/최근2": [jp.get("R 최근1"), jp.get("R 최근2")], "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": boot_p(s, rng)}


def part_b(P, M, rng) -> tuple[list, dict]:
    f = PARTS / "b.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    mo = P.mo & (P.date >= START)
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells, series60 = [], {}
    for k, (fam, nm, cond) in DEFS.items():
        ctrl = BASE_NO_ADV if fam == 1 else BASE
        rr = r2_ctrl(P, M[k], cond, ctrl)
        for H in HS:
            s = fm(P, mo, M[k], H, cond, ctrl)
            if len(s) < 40:
                continue
            raw = raw_series(P, mo, M[k], H, cond)
            jr = jboth(raw, rng) if len(raw) >= 40 else {"따라가기 판정": "표본 부족", "되돌림 판정": "표본 부족"}
            cells.append({"가족": FAM[fam], "키": k, "측정": nm, "기간": H, "조건형": cond, **jboth(s, rng), "통제 R²": rr,
                          "원 스프레드 앞/최근": mm(raw), "원 판정(따라가기 / 되돌림)": [jr["따라가기 판정"], jr["되돌림 판정"]],
                          "이미 본 칸": SEEN.get(k, ""), "통제에서 거래대금 뺌": fam == 1})
            if H == 60:
                series60[k] = s
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기(+)" if c_["따라가기 판정"] == "검증됨" else "되돌림(−)" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
        c_["통제 겹침 — 해석 보류"] = bool(c_["살아남음"] and (c_["통제 R²"] or 0) >= 0.9)
    pickle.dump((cells, series60), open(f, "wb"))
    return cells, series60


def c3_series(date, x, la, lb, lc, ea, eb, ec) -> pd.DataFrame:
    ok = (la >= 0) & (lb >= 0) & (lc >= 0) & np.isfinite(x)
    d = pd.DataFrame({"date": date[ok], "x": x[ok], "pair": (la[ok] == ea) & (lb[ok] == eb), "c": lc[ok] == ec})
    pm = d[d.pair].groupby("date").x.mean()
    cm = d[d.c].groupby("date").x.mean()
    tri = d[d.pair & d.c].groupby("date").x.agg(["mean", "size"])
    tri["mean"] = tri["mean"] - pm.reindex(tri.index) - cm.reindex(tri.index)
    return tri.dropna().reset_index()


def tstat(z: pd.Series) -> float:
    return float(z.mean() / (z.std(ddof=1) / np.sqrt(len(z)))) if len(z) > 2 and z.std(ddof=1) > 0 else 0.0


def part_c(P, M, series60, rng) -> tuple[list, dict]:
    f = PARTS / "c.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    mo = P.mo & (P.date >= START)
    selfile = PARTS / "c_selected.json"
    cond = {k: v[2] for k, v in DEFS.items()}
    hi = lambda k: 1 if cond[k] else 2
    date = P.date.to_numpy()
    if not selfile.exists():
        rep = {}
        for fam in FAM:
            ts = {k: abs(tstat(series60[k][series60[k].index < m.SPLIT])) for k, v in DEFS.items() if v[0] == fam and k in series60}
            rep[fam] = max(ts, key=ts.get)
        need = set(rep.values()) | {k for ab in WITHIN.values() for k in ab}
        lab = tertiles(P, M[list(need)], cond, mo)
        pre = mo & (P.date < m.SPLIT)
        stats = []

        def add(kind, keys, exts, H, g):
            g = g[g["size"] >= 5]
            if len(g) < 40 or g["size"].mean() < 15:
                return
            mu = float(g["mean"].mean())
            stats.append({"종류": kind, "변수": list(keys), "극단": [int(e) for e in exts], "H": H, "앞 평균": mu, "앞 t": tstat(g["mean"]),
                          "앞 달 수": int(len(g)), "칸 종목 수 평균": float(g["size"].mean()), "크기 하한 통과": abs(mu) >= 0.5 * H / 60})

        for H in HS:
            x = np.where(pre, P[f"x{H}"].to_numpy(float), np.nan)
            pairs = [("교차", a, b) for a, b in combinations([rep[f_] for f_ in FAM], 2)] + [("가족 안", *WITHIN[f_]) for f_ in FAM]
            for kind, a, b in pairs:
                g = c_series(date, x, lab[a], lab[b], (0, hi(a)), (0, hi(b)))
                for (ea, eb), z in g.groupby(["a", "b"]):
                    add(kind, (a, b), (ea, eb), H, z)
        S = pd.DataFrame(stats)
        cross60 = S[(S["종류"] == "교차") & (S.H == 60)].assign(at=lambda z: z["앞 t"].abs()).sort_values("at", ascending=False).head(10)
        x = np.where(pre, P["x60"].to_numpy(float), np.nan)
        fam_of = {k: v[0] for k, v in DEFS.items()}
        for _, r in cross60.iterrows():
            a, b = r["변수"]
            for f_ in FAM:
                cvar = rep[f_]
                if f_ in (fam_of[a], fam_of[b]):
                    continue
                for ec in (0, hi(cvar)):
                    g = c3_series(date, x, lab[a], lab[b], lab[cvar], r["극단"][0], r["극단"][1], ec)
                    add("3개", (a, b, cvar), (r["극단"][0], r["극단"][1], ec), 60, g)
        S = pd.DataFrame(stats)
        ok = S[S["크기 하한 통과"]].assign(at=lambda z: z["앞 t"].abs()).sort_values("at", ascending=False).head(40)
        selfile.write_text(json.dumps({"고른 때": pd.Timestamp.now().isoformat(), "가족 대표(앞 60일 |t| 최대)": {FAM[f_]: k for f_, k in rep.items()},
                                       "계산 칸(표본 하한 통과)": int(len(S)), "크기 하한까지 통과": int(S["크기 하한 통과"].sum()),
                                       "고른 칸": ok.drop(columns="at").to_dict("records")}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("C selected saved", len(S), int(S["크기 하한 통과"].sum()), len(ok), flush=True)
    sel = json.loads(selfile.read_text(encoding="utf-8"))
    keys = {k for s_ in sel["고른 칸"] for k in s_["변수"]}
    lab = tertiles(P, M[list(keys)], cond, mo)
    cells = []
    for s_ in sel["고른 칸"]:
        H, ks, ex = s_["H"], s_["변수"], s_["극단"]
        x = np.where(mo, P[f"x{H}"].to_numpy(float), np.nan)
        if len(ks) == 2:
            g = c_series(date, x, lab[ks[0]], lab[ks[1]], (ex[0],), (ex[1],))
        else:
            g = c3_series(date, x, lab[ks[0]], lab[ks[1]], lab[ks[2]], *ex)
        g = g[g["size"] >= 5]
        s = pd.Series(g["mean"].to_numpy(), index=pd.DatetimeIndex(g.date))
        sg = 1 if s_["앞 평균"] > 0 else -1
        j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": sg * s.to_numpy()}), rng)
        lv = lambda k, e: ("상" if e == hi(k) else "하")
        cells.append({"칸": " × ".join(f"{DEFS[k][1]} {lv(k, e)}" for k, e in zip(ks, ex)), "종류": s_["종류"], "변수": ks, "극단": ex, "기간": H,
                      "앞 t(고를 때)": round(s_["앞 t"], 2), "교차 효과 앞/최근": [round(float(s[s.index < m.SPLIT].mean()), 3), round(float(s[s.index >= m.SPLIT].mean()), 3)],
                      "최근 3년": round(float(s[s.index >= RECENT3].mean()), 3), "칸 종목 수 평균": round(float(g["size"].mean()), 1),
                      "최근 CI(앞 부호 맞춘)": j.get("최근 CI"), "최근1/최근2(앞 부호 맞춘)": [j.get("R 최근1"), j.get("R 최근2")], "판정": j["판정"],
                      "p": boot_p(s, rng), "앞 부호": sg})
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] == "검증됨" and q is not None and q <= 0.10)
    pickle.dump((cells, sel), open(f, "wb"))
    return cells, sel


def part_d(P, M) -> dict:
    f = PARTS / "d.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    import lightgbm as lgb
    mo = P.mo & (P.date >= START)
    D = P.loc[mo, ["date", "x20", "x60"] + BASE].copy()
    feats = list(BASE)
    for k, (_, _, cnd) in DEFS.items():
        v = M.loc[mo, k]
        D[f"f_{k}"] = v.astype(np.float32) if cnd else (v.groupby(D.date).rank(pct=True) - 0.5).astype(np.float32)
        feats.append(f"f_{k}")
    for H in (20, 60):
        D[f"y{H}"] = (D[f"x{H}"].groupby(D.date).rank(pct=True) - 0.5).astype(np.float32)
    months = np.sort(D.date.unique())
    params = dict(num_leaves=31, learning_rate=0.05, n_estimators=300, min_child_samples=500, colsample_bytree=0.8, random_state=0, n_jobs=8, verbose=-1)
    preds, last = {}, {}
    for H, gap in ((20, 35), (60, 100)):
        gb, lin = pd.Series(np.nan, index=D.index), pd.Series(np.nan, index=D.index)
        for t in months:
            t = pd.Timestamp(t)
            if t < pd.Timestamp("2019-01-01"):
                continue
            tr = D[(D.date <= t - pd.Timedelta(days=gap)) & D[f"y{H}"].notna()]
            te = D.date == t
            mdl = lgb.LGBMRegressor(**params).fit(tr[feats], tr[f"y{H}"])
            gb[te] = mdl.predict(D.loc[te, feats])
            beta = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr[feats].fillna(0).to_numpy(float)], tr[f"y{H}"].to_numpy(float), rcond=None)[0]
            lin[te] = np.c_[np.ones(te.sum()), D.loc[te, feats].fillna(0).to_numpy(float)] @ beta
            last[H] = mdl
        preds[H] = {"gb": gb, "lin": lin}
        print("D done", H, flush=True)
    series = {}
    for H in (20, 60):
        for kind in ("gb", "lin"):
            z = D.assign(p=preds[H][kind]).dropna(subset=["p", f"x{H}"])
            r = z.groupby("date").p.rank(pct=True)
            s = (z[r > 0.9].groupby("date")[f"x{H}"].mean() - z[r <= 0.1].groupby("date")[f"x{H}"].mean()).dropna()
            s.index = pd.DatetimeIndex(s.index)
            series[(H, kind)] = s
    imp = {}
    for H in (20, 60):
        mdl = last[H]
        smp = D[feats].sample(min(20000, len(D)), random_state=0)
        contrib = mdl.predict(smp, pred_contrib=True)[:, :-1]
        mabs = pd.Series(np.abs(contrib).mean(0), index=feats).sort_values(ascending=False)
        pairs = {}
        for tree in mdl.booster_.dump_model()["tree_info"]:
            def walk(node, parent):
                if "split_feature" not in node:
                    return
                fn = feats[node["split_feature"]]
                if parent is not None and parent != fn:
                    kk = tuple(sorted((parent, fn)))
                    pairs[kk] = pairs.get(kk, 0.0) + node["split_gain"]
                walk(node["left_child"], fn)
                walk(node["right_child"], fn)
            walk(tree["tree_structure"], None)
        imp[H] = {"기여도 평균 절댓값 상위 10": {k: round(float(v), 5) for k, v in mabs.head(10).items()},
                  "분할 쌍 이득 상위 5": [{"쌍": list(k), "이득": round(float(v), 1)} for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:5]]}
    out = {"series": series, "imp": imp, "pred60": preds[60]["gb"]}
    pickle.dump(out, open(f, "wb"))
    return out


def judge_d(Dres, rng) -> list:
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells = []
    for (H, kind), s in Dres["series"].items():
        j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy()}), rng)
        cells.append({"칸": f"D {'부스팅' if kind == 'gb' else '선형'} 상위 − 하위 10% · {H}일", "기간": H, "종류": kind, "스프레드 앞/최근": mm(s),
                      "최근 3년": round(float(s[s.index >= RECENT3].mean()), 3), "최근 CI": j.get("최근 CI"), "최근1/최근2": [j.get("R 최근1"), j.get("R 최근2")],
                      "이긴 달": round(float((s > 0).mean()), 3), "판정": j["판정"], "p": boot_p(s, rng)})
    for H in (20, 60):
        a, b = Dres["series"][(H, "gb")], Dres["series"][(H, "lin")]
        A, B = (pd.DataFrame({"code": "X", "entry_date": z.index, "R": z.to_numpy()}) for z in (a, b))
        j = judge_diff(A, B, rng)
        cells.append({"칸": f"D 부스팅 − 선형 · {H}일", "기간": H, "종류": "diff", "차이": {k: v for k, v in j.items() if k != "판정"},
                      "짝 차이 앞/최근": mm((a - b).dropna()), "판정": j["판정"], "p": diff_p(A, B, rng)})
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] == "검증됨" and q is not None and q <= 0.10)
    return cells


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    wait_hub_window()
    M = measures(P)
    print("measures ready", flush=True)
    cb, s60 = part_b(P, M, rng)
    print("B done", sum(c_["살아남음"] for c_ in cb), flush=True)
    wait_hub_window()
    cc, sel = part_c(P, M, s60, rng)
    print("C done", sum(c_["살아남음"] for c_ in cc), flush=True)
    wait_hub_window()
    Dres = part_d(P, M)
    cd = judge_d(Dres, rng)
    print("D done", sum(c_["살아남음"] for c_ in cd), flush=True)
    # 2단계
    mo = P.mo & (P.date >= START)
    allrows = pd.Series(True, index=P.index)
    cond = {k: v[2] for k, v in DEFS.items()}
    hi = lambda k: 1 if cond[k] else 2
    cand = []
    for c_ in cb:
        if c_["살아남음"] and c_["기간"] == 60 and not c_["통제 겹침 — 해석 보류"]:
            eff = abs(c_["계수 앞/최근"][1]) - 0.5
            fl, flb = topflag(P, M[c_["키"]], c_["조건형"], allrows), topflag(P, M[c_["키"]], c_["조건형"], P.basket)
            cand.append((eff, f"B {c_['측정']} · 60일", "빼기" if c_["방향"].startswith("되돌림") else "사기", fl, flb, ""))
    keys = {k for c_ in cc for k in c_["변수"]}
    lab_all, lab_bsk = tertiles(P, M[list(keys)], cond, mo), tertiles(P, M[list(keys)], cond, mo & P.basket)
    for c_ in cc:
        if c_["살아남음"] and c_["기간"] == 60:
            eff = abs(c_["교차 효과 앞/최근"][1]) - 0.25

            def mk(L, c_=c_):
                ks, ex = c_["변수"], c_["극단"]
                bad = np.zeros(len(P), bool)
                f_ = np.ones(len(P), bool)
                for k, e in zip(ks, ex):
                    bad |= L[k] < 0
                    f_ &= L[k] == e
                return np.where(bad, np.nan, f_.astype(float))
            cand.append((eff, f"C {c_['칸']} · 60일", "사기" if c_["앞 부호"] > 0 else "빼기", mk(lab_all), mk(lab_bsk), ""))
    for c_ in cd:
        if c_["살아남음"] and c_["기간"] == 60 and c_["종류"] == "gb":
            pr = Dres["pred60"].reindex(P.index).to_numpy()
            cand.append((c_["스프레드 앞/최근"][1] - 0.5, "D 부스팅 예측 상위 10% · 60일", "사기", topflag(P, pr, False, allrows), topflag(P, pr, False, P.basket), ""))
    keep_ind = pickle.load(open(PARTS2 / f"subj_{SUBJ.index('개인'):02d}.pkl", "rb"))["keep"]["m4"]
    V2 = pd.DataFrame({"roc20": P.r20p.where(mo), "ind20": pd.Series(keep_ind, index=P.index).where(mo)})
    l2a, l2b = tertiles(P, V2, {"roc20": False, "ind20": False}, mo), tertiles(P, V2, {"roc20": False, "ind20": False}, mo & P.basket)
    mk2 = lambda L: np.where((L["roc20"] < 0) | (L["ind20"] < 0), np.nan, ((L["roc20"] == 2) & (L["ind20"] == 2)).astype(float))
    picked = []
    for z in sorted(cand, key=lambda z: -z[0]):
        d_ = pd.DataFrame({"date": P.date, "f": z[3]})[mo].dropna()
        if z[0] > 0 and d_.groupby("date").f.sum().mean() >= 15:
            picked.append(z)
        if len(picked) == 3:
            break
    picked.append((None, "ROC 20 상위 1/3 ∧ 개인 20일 누적 ÷ ADV 상위 1/3 · 60일", "사기", mk2(l2a), mk2(l2b), "9.331 결과를 본 뒤 고른 칸"))
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    stage2 = []
    for eff, nm, mode, fl, flb, note in picked:
        x = stage2_series(P, fl, mode, "ret20", mo)
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), np.random.default_rng(7))
        xb = stage2_series(P, flb, mode, "ret20", mo & P.basket)
        jb = judge(pd.DataFrame({"code": "X", "entry_date": xb.index, "R": xb.to_numpy(float)}), np.random.default_rng(8)) if len(xb) >= 40 else {"판정": "표본 부족"}
        hold = {}
        for Hh in (60, 250):
            xh = stage2_series(P, fl, mode, f"x{Hh}", mo)
            hold[f"{Hh}일 보유 차이 앞/최근 · 최근 3년 · 이긴 달"] = mm(xh) + [round(float(xh[xh.index >= RECENT3].mean()), 3), round(float((xh > 0).mean()), 3)]
        d_ = pd.DataFrame({"date": P.date, "f": fl})[mo].dropna()
        stage2.append({"칸": f"{nm} → {mode}", "표시": note, "1단계 최근 효과 − 비용": None if eff is None else round(eff, 3),
                       "매달 해당 종목 수 · 비율": [round(float(d_.groupby("date").f.sum().mean()), 1), round(float(d_.groupby("date").f.mean().mean()), 3)],
                       "모집단 대비 월 차이 앞/최근": mm(x), "최근 3년": round(float(x[x.index >= RECENT3].mean()), 3), "이긴 달": round(float((x > 0).mean()), 3),
                       "판정 세부": {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근")},
                       "판정": j["판정"], "p": boot_p(x, np.random.default_rng(9)),
                       "바스켓 안": {"차이 앞/최근": mm(xb) if len(xb) else None, "판정": jb["판정"], "최근 CI": jb.get("최근 CI")}, **hold})
    for c2, q in zip(stage2, bh([z["p"] for z in stage2])):
        c2["q"] = q
    out = results_dir()
    pd.DataFrame(cb).to_csv(out / "wide_cross_b_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cc).to_csv(out / "wide_cross_c_cells.csv", index=False, encoding="utf-8-sig")
    tb = pd.DataFrame(cb)
    summ = {"B 칸": len(cb), "B 살아남음": int(tb["살아남음"].sum()), "B 가족별 살아남음": tb[tb["살아남음"]].groupby("가족").size().to_dict(),
            "B 통제 겹침 보류": int(tb["통제 겹침 — 해석 보류"].sum()), "C 가족 대표": sel["가족 대표(앞 60일 |t| 최대)"],
            "C 계산 칸(표본 하한)": sel["계산 칸(표본 하한 통과)"], "C 크기 하한까지": sel["크기 하한까지 통과"], "C 고른 칸": len(cc),
            "C 살아남음": int(sum(c_["살아남음"] for c_ in cc)), "D 살아남음": int(sum(c_["살아남음"] for c_ in cd)), "2단계 칸": len(stage2)}
    res = {"요약": summ, "B 살아남은 칸": [c_ for c_ in cb if c_["살아남음"]], "C 칸": cc, "D 칸": cd, "D 중요도": Dres["imp"], "2단계": stage2}
    (out / "wide_cross.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
