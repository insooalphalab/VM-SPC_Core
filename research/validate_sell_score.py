"""9.341 보유 종목 "매도 점수"(6점수) — 만들기 · 걷는 앞 검증 · 재료 가족 빼기 · 오늘 예시 — docs/검증/06_보유판단.md 사전 등록(+ 보충) 그대로.

  python research/validate_sell_score.py   → results/sell_score_validation.json
                                              (중간 results/sell_score_parts/: dataset.pkl · walk_*.pkl · burden.pkl)

재료는 종목 자기 시계열 · 시장 값만(허브가 보유 · 관심 종목만으로 매일 계산할 수 있게). 매일 실행용 scenario/sell_score.py는 보류(사용자 결정 전).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUBM = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
_sys.path.insert(0, str(HUBM))

import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import boot_p
from validate_flow_scan2 import PARTS as PARTS2
from validate_flow_scan3 import BANS
from validate_hub_themes2 import bh

PARTS = results_dir() / "sell_score_parts"
HS = (10, 20, 60)
COST = 0.25
FAM = {"가격": ["r5", "r20", "r60", "r120", "d5", "d20", "d60", "d120", "d250", "hi52", "vol20", "vr", "don20", "don60"],
       "Core 규칙": ["rs"], "수급": ["pen5", "inst15", "indiv20", "for20", "ss20", "overhang"], "시장": ["regime", "burden", "vk", "vk_rank"]}
FEATS = [f for v in FAM.values() for f in v]
LABELS = [(H, k) for H in HS for k in ("abs", "rel")]


def streak(s: pd.Series) -> pd.Series:
    pos = s > 0
    return pos.groupby((~pos).cumsum()).cumsum()


def stock_features(bars: pd.DataFrame, inv: pd.DataFrame | None, short: pd.DataFrame | None, dates) -> pd.DataFrame:
    """그날 종가까지 아는 재료(자기 시계열) — dates 시점 값."""
    b = bars[(bars[["open", "high", "low", "close", "volume"]] > 0).all(1)]
    c, h, l, v = (b[k].astype(float) for k in ("close", "high", "low", "volume"))
    ma = lambda n: c.rolling(n).mean()
    r = lambda k: c / c.shift(k) - 1
    adv = (c * v).rolling(20).mean().shift(1)
    f = pd.DataFrame({"r5": r(5), "r20": r(20), "r60": r(60), "r120": r(120),
                      **{f"d{n}": c / ma(n) - 1 for n in (5, 20, 60, 120, 250)},
                      "hi52": c / h.rolling(250).max() - 1, "vol20": np.log(c).diff().rolling(20).std(),
                      "vr": v.rolling(20).mean() / v.rolling(250).mean(),
                      "don20": (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()),
                      "don60": (c - l.rolling(60).min()) / (h.rolling(60).max() - l.rolling(60).min()),
                      "rs": 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)}, index=c.index)
    if inv is not None and len(inv) > 30:
        iv = inv.reindex(c.index)
        f["pen5"] = (streak(iv["연기금"].fillna(0)) >= 5).astype(float).where(iv["연기금"].notna())
        k20 = iv["기관합계"].rolling(20).sum()
        f["inst15"] = (((iv["기관합계"] > 0).rolling(20).sum() >= 15) & (k20 > 0)).astype(float).where(k20.notna())
        f["indiv20"] = iv["개인"].rolling(20).sum() * 1e6 / adv
        f["for20"] = iv["외국인"].rolling(20).sum() * 1e6 / adv
    else:
        f["pen5"] = f["inst15"] = f["indiv20"] = f["for20"] = np.nan
    if short is not None and len(short) > 30:
        ss = short.reindex(c.index).ffill(limit=5)
        for a, z in BANS:
            ss[(ss.index >= a) & (ss.index <= z)] = np.nan
        f["ss20"] = ss.rolling(20).mean()
    else:
        f["ss20"] = np.nan
    f = f.replace([np.inf, -np.inf], np.nan)
    dts = pd.DatetimeIndex(dates)
    out = f.reindex(dts, method="ffill") if len(dts) else f.iloc[:0]
    cv, vv, idx = c.to_numpy(), v.to_numpy(), c.index
    oh = []
    for t in dts:
        p = idx.searchsorted(t, side="right") - 1
        if p < 250:
            oh.append(np.nan)
            continue
        rel, wv = cv[p - 250:p] / cv[p] - 1, vv[p - 250:p]
        oh.append(wv[(rel > 0) & (rel <= 0.2)].sum() / wv.sum() if wv.sum() > 0 else np.nan)
    out["overhang"] = oh
    return out


def load_inv(code):
    p = data_dir() / "_investor_detail" / f"{code}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"date": str})
    d.index = pd.to_datetime(d.date, format="%Y%m%d")
    return d[~d.index.duplicated(keep="last")].sort_index()


def load_short(code):
    p = data_dir() / "_short" / f"{code}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=["date", "ssts_amt_pct"], dtype={"date": str})
    d.index = pd.to_datetime(d.date, format="%Y%m%d")
    return d[~d.index.duplicated(keep="last")].ssts_amt_pct.astype(float).sort_index()


def market_frame(dates) -> pd.DataFrame:
    import checklist as ck
    PARTS.mkdir(parents=True, exist_ok=True)
    f = PARTS / "burden.pkl"
    if f.exists():
        bur = pd.read_pickle(f)
    else:
        df = pd.read_csv(HUBM / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
        ms = pd.date_range("2015-06-01", pd.Timestamp.today(), freq="ME")
        bur = pd.Series([ck.burden_at(df, t, lag=True) for t in ms], index=ms, dtype=float)
        bur.to_pickle(f)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    ma60 = k.rolling(60).mean()
    reg = pd.Series(np.where((k > ma60) & (ma60 > ma60.shift(20)), 1, np.where((k < ma60) & (ma60 < ma60.shift(20)), -1, 0)), index=k.index)
    vk = pd.read_csv(HUBM.parent / "exchange" / "2_kr_market" / "vkospi.csv", index_col=0, parse_dates=True)["close"].dropna().sort_index()
    vkr = vk.rolling(252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    dts = pd.DatetimeIndex(dates)
    b_ = bur.dropna()
    j = b_.index.searchsorted(dts, side="right") - 1
    return pd.DataFrame({"regime": reg.reindex(dts, method="ffill").to_numpy(), "burden": np.where(j >= 0, b_.to_numpy()[np.maximum(j, 0)], np.nan),
                         "vk": vk.reindex(dts, method="ffill").to_numpy(), "vk_rank": vkr.reindex(dts, method="ffill").to_numpy()}, index=dts)


def dataset() -> pd.DataFrame:
    f = PARTS / "dataset.pkl"
    if f.exists():
        return pd.read_pickle(f)
    P = pd.read_pickle(PARTS2 / "base.pkl")
    P = P[P.wk & (P.date >= pd.Timestamp("2016-01-01"))]
    kc = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    rows = []
    for i, (code, g) in enumerate(P.groupby("code", observed=True)):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)
        dts = pd.DatetimeIndex(g.date)
        F = stock_features(b, load_inv(code), load_short(code), dts)
        c = b.close.astype(float)
        pos = c.index.get_indexer(dts)
        for H in HS:
            fr = np.full(len(dts), np.nan)
            ok = (pos >= 0) & (pos + H < len(c))
            fr[ok] = (c.to_numpy()[pos[ok] + H] / c.to_numpy()[pos[ok]] - 1) * 100
            F[f"y{H}"] = fr
            kp = kc.index.get_indexer(dts)
            kr = np.full(len(dts), np.nan)
            okk = (kp >= 0) & (kp + H < len(kc))
            kr[okk] = (kc.to_numpy()[kp[okk] + H] / kc.to_numpy()[kp[okk]] - 1) * 100
            F[f"k{H}"] = kr
        F["code"] = code
        rows.append(F.reset_index().rename(columns={"index": "date"}))
        if i % 200 == 0:
            print("dataset", i, flush=True)
    D = pd.concat(rows, ignore_index=True)
    M = market_frame(D.date.unique())
    D = D.join(M, on="date")
    PARTS.mkdir(parents=True, exist_ok=True)
    D.to_pickle(f)
    return D


def label(D, H, kind, cost=0.0):
    y = D[f"y{H}"] if kind == "abs" else D[f"y{H}"] - D[f"k{H}"]
    return (y < -cost).astype(float).where(y.notna())


def fit_predict(kind_model, Xtr, ytr, Xca, yca, Xte):
    from sklearn.isotonic import IsotonicRegression
    if kind_model == "lgb":
        import lightgbm as lgb
        mdl = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.05, n_estimators=200, min_child_samples=1000, colsample_bytree=0.8,
                                 random_state=0, n_jobs=8, verbose=-1).fit(Xtr, ytr)
        pr = lambda X: mdl.predict_proba(X)[:, 1]
    else:
        from sklearn.linear_model import LogisticRegression
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        z = lambda X: ((X - mu) / sd).fillna(0).clip(-5, 5)
        mdl = LogisticRegression(max_iter=300).fit(z(Xtr), ytr)
        pr = lambda X: mdl.predict_proba(z(X))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pr(Xca), yca)
    return iso.predict(pr(Xte)), (mdl, iso, pr)


def walk(D, H, kind, model, feats, tag):
    f = PARTS / f"walk_{tag}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    y = label(D, H, kind)
    out = pd.Series(np.nan, index=D.index)
    qs = pd.date_range("2019-01-01", D.date.max(), freq="QS")
    gap = pd.Timedelta(days=int(H * 1.5) + 7)
    for q in qs:
        te = (D.date >= q) & (D.date < q + pd.offsets.QuarterBegin(1))
        if not te.any():
            continue
        avail = (D.date <= q - gap) & y.notna()
        ca = avail & (D.date > q - gap - pd.DateOffset(months=12))
        tr = avail & ~ca
        p, _ = fit_predict(model, D.loc[tr, feats], y[tr], D.loc[ca, feats], y[ca], D.loc[te, feats])
        out[te] = p
    out.to_pickle(f)
    print("walk", tag, flush=True)
    return out


def auc(s, y):
    z = pd.DataFrame({"s": s, "y": y}).dropna()
    if z.y.nunique() < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(z.y, z.s)), 3)


def use_series(D, p, H, kind, th, extra=None, base=None):
    """주마다 (전략 − 보유) 평균: 판 행은 절대 = 현금 −비용, 시장 대비 = KODEX − 비용."""
    r = D[f"y{H}"]
    alt = (0.0 if kind == "abs" else D[f"k{H}"]) - COST
    sold = (p >= th) if extra is None else ((p >= th) | extra)
    gain = np.where(sold & r.notna() & p.notna(), alt - r, 0.0)
    if base is not None:
        gain = gain - np.where(base & r.notna() & p.notna(), alt - r, 0.0)
    z = pd.DataFrame({"date": D.date, "g": gain, "ok": r.notna() & p.notna()})
    z = z[z.ok]
    return z.groupby("date").g.mean(), float((sold & r.notna() & p.notna()).sum() / max(1, (r.notna() & p.notna()).sum()))


def jser(s, H, rng):
    vb.BLOCK = 21 if H <= 20 else 63
    j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)}), rng)
    r_, e_ = s[s.index >= m.SPLIT], s[s.index < m.SPLIT]
    return {"주 평균 앞 · 최근(%p)": [round(float(e_.mean()), 3), round(float(r_.mean()), 3)], "최근 CI": j.get("최근 CI"),
            "최근1/최근2": [j.get("R 최근1"), j.get("R 최근2")], "판정": j["판정"], "p": boot_p(s, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    D = dataset()
    print("dataset", D.shape, flush=True)
    # Core 보유 판단 규칙(평가용, 같은 날 표본 안 백분위)
    pc = D.groupby("date")[["d60", "d120", "hi52", "rs"]].rank(pct=True)
    trend, ma60p = pc.mean(1), pc["d60"]
    core = ((D.regime == -1) & (trend >= 0.8)) | ((D.regime == 0) & (ma60p >= 0.8)) | ((D.regime == 1) & (trend <= 0.2))
    oos = D.date >= pd.Timestamp("2019-01-01")
    pre, rec = oos & (D.date < m.SPLIT), D.date >= m.SPLIT
    preds = {}
    for H, kind in LABELS:
        for model in ("logit", "lgb"):
            preds[(H, kind, model)] = walk(D, H, kind, model, FEATS, f"{H}_{kind}_{model}")
    abl = {}
    for H, kind in LABELS:
        for fam, cols in FAM.items():
            feats = [c_ for c_ in FEATS if c_ not in cols]
            abl[(H, kind, fam)] = walk(D, H, kind, "lgb", feats, f"{H}_{kind}_lgb_no{list(FAM).index(fam)}")
    table, use_cells, calib = [], [], {}
    for H, kind in LABELS:
        y = label(D, H, kind)
        yc = label(D, H, kind, COST)
        for model in ("logit", "lgb"):
            p = preds[(H, kind, model)]
            row = {"점수": f"{H}일 · {'절대' if kind == 'abs' else '시장 대비'} · {model}", "기저율 최근(비용 없음 · 비용)": [round(float(y[rec].mean()), 3), round(float(yc[rec].mean()), 3)],
                   "AUC 앞 · 최근": [auc(p[pre], y[pre]), auc(p[rec], y[rec])]}
            z = pd.DataFrame({"p": p[rec], "y": y[rec]}).dropna()
            z["dec"] = pd.qcut(z.p.rank(method="first"), 10, labels=False)
            row["최근 10분위별 실제 비율"] = [round(float(v), 3) for v in z.groupby("dec").y.mean()]
            bins = pd.cut(z.p * 100, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100.01], right=False)
            calib[row["점수"]] = {str(k): [int(len(g)), round(float(g.y.mean()), 3) if len(g) else None] for k, g in z.groupby(bins)}
            row["점수 분포 최근(10 · 50 · 90 백분위)"] = [round(float(z.p.quantile(q) * 100), 1) for q in (0.1, 0.5, 0.9)]
            row["점수 ≥ 60 · 70 · 80 비율(최근)"] = [round(float((z.p >= t).mean()), 3) for t in (0.6, 0.7, 0.8)]
            row["점수 ≥ 80 실제 비율(최근)"] = round(float(z[z.p >= 0.8].y.mean()), 3) if (z.p >= 0.8).any() else None
            if H in (20, 60):
                for th in (0.6, 0.7, 0.8):
                    s, share = use_series(D[oos], p[oos], H, kind, th)
                    js = jser(s, H, rng)
                    cell = {"칸": f"③ 쓸모 {row['점수']} · 문턱 {int(th * 100)}", "판 비율": round(share, 3), **js}
                    if th == 0.7:
                        use_cells.append(cell)
                    else:
                        cell["서술"] = True
                        use_cells.append(cell)
                    if th == 0.7:
                        s2, _ = use_series(D[oos], p[oos], H, kind, th, extra=core[oos], base=core[oos])
                        use_cells.append({"칸": f"④ 점수가 더하는가(Core ∨ 점수 ≥ 70 − Core) {row['점수']}", **jser(s2, H, rng)})
            table.append(row)
        if H in (20, 60):
            s, share = use_series(D[oos], pd.Series(np.where(core[oos], 1.0, 0.0), index=D[oos].index), H, kind, 0.5)
            use_cells.append({"칸": f"④ Core 보유 판단 문구만 · {H}일 · {'절대' if kind == 'abs' else '시장 대비'}", "판 비율": round(share, 3), **jser(s, H, rng)})
    fam_cells = [c_ for c_ in use_cells if not c_.get("서술")]
    for c_, q in zip(fam_cells, bh([c_["p"] for c_ in fam_cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] in ("검증됨", "최근경향", "약함") and q is not None and q <= 0.10)
    ablation = {}
    for H, kind in LABELS:
        y = label(D, H, kind)
        full = auc(preds[(H, kind, "lgb")][rec], y[rec])
        ablation[f"{H}일 · {'절대' if kind == 'abs' else '시장 대비'}"] = {"전체 AUC": full, **{f"{fam} 빼면": auc(abl[(H, kind, fam)][rec], y[rec]) for fam in FAM}}
    # 마지막 모형(전체 자료) — 중요도 · 오늘 예시
    import lightgbm as lgb
    imp, final = {}, {}
    for H, kind in LABELS:
        y = label(D, H, kind)
        last = D.date.max() - pd.Timedelta(days=int(H * 1.5) + 7)
        avail = (D.date <= last) & y.notna()
        ca = avail & (D.date > last - pd.DateOffset(months=12))
        tr = avail & ~ca
        _, (mdl, iso, pr) = fit_predict("lgb", D.loc[tr, FEATS], y[tr], D.loc[ca, FEATS], y[ca], D.loc[ca, FEATS].iloc[:5])
        final[(H, kind)] = (mdl, iso, pr)
        smp = D.loc[tr, FEATS].sample(20000, random_state=0)
        contrib = mdl.predict_proba(smp, pred_contrib=True)[:, :-1] if False else mdl.booster_.predict(smp, pred_contrib=True)[:, :-1]
        imp[f"{H}일 · {'절대' if kind == 'abs' else '시장 대비'}"] = {k: round(float(v), 4) for k, v in pd.Series(np.abs(contrib).mean(0), index=FEATS).sort_values(ascending=False).head(10).items()}
    examples = []
    try:
        import render_risk as rr
        tg = json.loads((_ROOT / "scenario_targets.json").read_text(encoding="utf-8"))["stocks"]
        mk_today = None
        for s_ in tg[:12]:
            code = s_["code"]
            try:
                name, bars = rr.load_stock(code)
            except Exception as e:
                examples.append({"코드": code, "메모": s_.get("memo"), "오류": str(e)})
                continue
            t = bars.index[-1]
            Fx = stock_features(bars, load_inv(code), load_short(code), [t])
            Mx = market_frame([t])
            X = pd.concat([Fx, Mx], axis=1)[FEATS]
            sc = {}
            for (H, kind), (mdl, iso, pr) in final.items():
                sc[f"{H}일 · {'절대' if kind == 'abs' else '시장 대비'}"] = round(float(iso.predict(pr(X))[0]) * 100)
            ct = final[(20, "rel")][0].booster_.predict(X, pred_contrib=True)[0][:-1]
            top = pd.Series(ct, index=FEATS).sort_values(ascending=False)
            comp = rr.trend_components(bars)
            pcx = rr.xs_pct(comp)
            state = {1: "상승장", 0: "횡보·전환", -1: "하락장"}[int(Mx.regime.iloc[0])]
            rule = rr.HOLD_RULE.get(state)
            ph = "중립"
            if rule and pcx:
                key, hi_w, lo_w, _ = rule
                v = pcx.get(key)
                if v is not None and v >= 0.8:
                    ph = hi_w
                elif lo_w and v is not None and v <= 0.2:
                    ph = lo_w
            examples.append({"코드": code, "메모": s_.get("memo"), "보유": bool(s_.get("hold")), "날짜": str(t.date()), "점수": sc,
                             "20일 시장 대비 점수 올린 재료 3": [f"{k} {X[k].iloc[0]:.3g}" for k in top.index[:3]],
                             "Core 보유 판단 문구(오늘 장세 " + state + ")": ph,
                             "투자자별 마지막 날": str(load_inv(code).index[-1].date()) if load_inv(code) is not None else None})
    except Exception as e:
        examples.append({"오류": repr(e)})
    res = {"표본": {"행": int(len(D)), "표본 밖 행(2019 – )": int(oos.sum()), "최근 행": int(rec.sum())}, "6점수 · 2모형 표": table, "보정 표(최근, 점수 구간: [행, 실제 비율])": calib,
           "쓸모 · 기준선 칸": use_cells, "재료 가족 빼기(최근 AUC, LightGBM)": ablation, "기여도 상위 10(마지막 모형)": imp, "오늘 예시": examples,
           "우연 기대": {"판정 칸": len(fam_cells), "기대": round(len(fam_cells) * 0.05, 1), "살아남음": int(sum(c_["살아남음"] for c_ in fam_cells))}}
    (results_dir() / "sell_score_validation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k_: v for k_, v in res.items() if k_ not in ("보정 표(최근, 점수 구간: [행, 실제 비율])",)}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
