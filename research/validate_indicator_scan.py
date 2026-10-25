"""9.331 알려진 기술 지표 전수(B) + 2개 조합 교차(C, 앞에서 고르고 최근에서 확인) + 전체 모형(D, 걷는 앞 학습) + 2단계 쓸모
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_indicator_scan.py   → results/indicator_scan.json · indicator_scan_b_cells.csv · indicator_scan_c_cells.csv
                                                  (중간 results/indicator_scan_parts/: indicators.pkl · b.pkl · c_selected.json · c.pkl · d.pkl)

9.321 base · 통제(fm_series) · 판정(judged) · 원 스프레드(raw_series), 9.328 일봉 읽기(stock_series), 9.330 R² · 2단계 함수를 그대로 쓴다.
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
from v2_config import results_dir
from validate_flow_path250 import add_long_returns
from validate_flow_scan import SUBJ, boot_p, wait_hub_window
from validate_flow_scan2 import CTRL, PARTS as PARTS2, fm_series, judged, raw_series
from validate_flow_scan3 import h_values, measures as flow_measures
from validate_hub_themes2 import bh
from validate_ma_scan import r2, stage2_series, topflag
from validate_volume_scan import PARTS as VPARTS, stock_series

vb.BLOCK = 63
PARTS = results_dir() / "indicator_scan_parts"
START = pd.Timestamp("2016-01-01")
RECENT3 = pd.Timestamp("2023-10-01")
IND = {"① RSI(14)": ("rsi", False), "② 스토캐스틱 %K(14,3)": ("stoch", False), "③ 윌리엄스 %R(14)": ("willr", False), "④ CCI(20)": ("cci", False),
       "⑤ MACD 히스토그램 ÷ 종가": ("macdh", False), "⑥ MACD 시그널 상향 전환(5일 안)": ("macdx", True), "⑦ 볼린저 %B": ("bbp", False),
       "⑧ 볼린저 밴드폭": ("bbw", False), "⑨ 켈트너 위치": ("kelt", False), "⑩ 돈치안 20일 위치": ("donch", False), "⑪ ADX(14)": ("adx", False),
       "⑫ +DI − −DI": ("dmi", False), "⑬ 아룬 오실레이터(25)": ("aroon", False), "⑭ 파라볼릭 SAR 위(종가 > SAR)": ("psar", True), "⑮ TRIX(15)": ("trix", False),
       "⑯ ROC 10": ("roc10", False), "⑰ ROC 20": ("roc20", False), "⑱ 얼티밋 오실레이터": ("uo", False), "⑲ CMO(14)": ("cmo", False),
       "⑳ 투자심리선(10일)": ("psy", False), "㉑ VR(20)": ("vr", False), "㉒ 이격도 20": ("disp20", False), "㉓ ATR(14) ÷ 종가": ("atrp", False),
       "㉔ 52주 고가 근접": ("hi52", False), "㉕ 12-1 모멘텀": ("mom", False), "㉖ 엘더 불 파워": ("bull", False), "㉗ 엘더 베어 파워": ("bear", False),
       "㉘ 일목 구름 위치": ("ichi", False), "㉙ MFI(14)": ("mfi", False), "㉚ OBV 20일 기울기": ("obv", False), "㉛ 이격도 5": ("disp5", False)}
SEEN = {"㉔": "9.299 횡단면", "㉕": "9.299 횡단면", "㉒": "9.330", "㉛": "9.330", "㉚": "9.328 ⑩", "①": "9.317 사건형", "㉙": "9.317 사건형", "㉘": "9.312 사건형"}
FLOW = {"연기금 연속 순매수 5일+": ("pen", True), "기관합계 꾸준함": ("inst", True), "개인 20일 누적 ÷ ADV": ("indiv", False),
        "매물대 비중": ("overhang", False), "공매도 거래대금 비중 20일": ("ss20", False)}


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def psar(h: np.ndarray, l: np.ndarray, step=0.02, mx=0.2) -> np.ndarray:
    n = len(h)
    out = np.full(n, np.nan)
    if n < 3:
        return out
    up, af, ep, sar = True, step, h[0], l[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, mx)
        out[i] = sar
    return out


def stock_indicators(x: pd.DataFrame) -> dict:
    o, h, l, c, v = (x[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    pc = c.shift(1)
    d = c.diff()
    rs = wilder(d.clip(lower=0), 14) / wilder(-d.clip(upper=0), 14)
    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    fastk = 100 * (c - ll14) / (hh14 - ll14)
    tp = (h + l + c) / 3
    tpa = tp.to_numpy()
    mad = np.full(len(tpa), np.nan)
    if len(tpa) >= 20:
        w = swv(tpa, 20)
        mad[19:] = np.abs(w - w.mean(1, keepdims=True)).mean(1)
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr14, atr10 = wilder(tr, 14), wilder(tr, 10)
    e20 = ema(c, 20)
    hh20, ll20 = h.rolling(20).max(), l.rolling(20).min()
    upm, dnm = h.diff(), -l.diff()
    pdm = upm.where((upm > dnm) & (upm > 0), 0.0)
    ndm = dnm.where((dnm > upm) & (dnm > 0), 0.0)
    pdi, ndi = 100 * wilder(pdm, 14) / atr14, 100 * wilder(ndm, 14) / atr14
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    ha, la = h.to_numpy(), l.to_numpy()
    aro = np.full(len(ha), np.nan)
    if len(ha) >= 26:
        wh, wl = swv(ha, 26), swv(la, 26)
        aro[25:] = 100 * (wh.argmax(1) - wl.argmin(1)) / 25
    t3 = ema(ema(ema(c, 15), 15), 15)
    bp = c - pd.concat([l, pc], axis=1).min(axis=1)
    trr = pd.concat([h, pc], axis=1).max(axis=1) - pd.concat([l, pc], axis=1).min(axis=1)
    av = lambda n: bp.rolling(n).sum() / trr.rolling(n).sum()
    su, sdn = d.clip(lower=0).rolling(14).sum(), (-d.clip(upper=0)).rolling(14).sum()
    uv, dv, fv = (v * (d > 0)).rolling(20).sum(), (v * (d < 0)).rolling(20).sum(), (v * (d == 0)).rolling(20).sum()
    e13 = ema(c, 13)
    ten = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kij = (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa, sb = ((ten + kij) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = pd.concat([sa, sb], axis=1).max(axis=1), pd.concat([sa, sb], axis=1).min(axis=1)
    ichi = pd.Series(np.where(c > top, (c - top) / c, np.where(c < bot, (c - bot) / c, 0.0)), index=c.index).where(sb.notna())
    mf = tp * v
    pmf, nmf = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum(), mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    sar = pd.Series(psar(ha, la), index=c.index)
    return {"rsi": 100 - 100 / (1 + rs), "stoch": fastk.rolling(3).mean(), "willr": -100 * (hh14 - c) / (hh14 - ll14),
            "cci": (tp - tp.rolling(20).mean()) / (0.015 * pd.Series(mad, index=c.index)), "macdh": (macd - sig) / c,
            "macdx": ((macd > sig) & (macd.shift(1) <= sig.shift(1))).astype(float).rolling(5).max().where(sig.shift(30).notna()),
            "bbp": (c - (mid - 2 * sd)) / (4 * sd), "bbw": 4 * sd / mid, "kelt": (c - (e20 - 2 * atr10)) / (4 * atr10),
            "donch": (c - ll20) / (hh20 - ll20), "adx": wilder(dx, 14).where(c.shift(40).notna()), "dmi": (pdi - ndi).where(c.shift(28).notna()),
            "aroon": pd.Series(aro, index=c.index), "psar": (c > sar).astype(float).where(sar.notna() & c.shift(20).notna()),
            "trix": (t3.pct_change() * 100).where(c.shift(60).notna()), "roc10": c / c.shift(10) - 1, "roc20": c / c.shift(20) - 1,
            "uo": 100 * (4 * av(7) + 2 * av(14) + av(28)) / 7, "cmo": 100 * (su - sdn) / (su + sdn), "psy": (d > 0).astype(float).rolling(10).mean(),
            "vr": (uv + fv / 2) / (dv + fv / 2), "disp20": c / mid - 1, "atrp": (atr14 / c).where(c.shift(28).notna()),
            "hi52": c / h.rolling(250).max(), "mom": c.shift(21) / c.shift(250) - 1,
            "bull": ((h - e13) / c).where(c.shift(26).notna()), "bear": ((l - e13) / c).where(c.shift(26).notna()), "ichi": ichi,
            "mfi": 100 - 100 / (1 + pmf / nmf), "obv": (np.sign(d) * v).rolling(20).sum() / v.rolling(20).sum(), "disp5": c / c.rolling(5).mean() - 1}


def indicators(P: pd.DataFrame) -> pd.DataFrame:
    f = PARTS / "indicators.pkl"
    if f.exists():
        return pd.read_pickle(f)
    keys = [k for k, _ in IND.values()]
    out = {k: np.full(len(P), np.nan, np.float32) for k in keys}
    for i, (code, g) in enumerate(P.groupby("code", observed=True)):
        x = stock_series(code)
        if x is None:
            continue
        s = stock_indicators(x)
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        for k in keys:
            out[k][idx] = s[k].replace([np.inf, -np.inf], np.nan).reindex(dts).to_numpy(np.float32)
        if i % 200 == 0:
            print("indicators", i, flush=True)
    M = pd.DataFrame(out, index=P.index)
    PARTS.mkdir(parents=True, exist_ok=True)
    M.to_pickle(f)
    return M


def flow_vars(P: pd.DataFrame) -> pd.DataFrame:
    f = PARTS / "flow.pkl"
    if f.exists():
        return pd.read_pickle(f)
    keep = {s: pickle.load(open(PARTS2 / f"subj_{SUBJ.index(s):02d}.pkl", "rb"))["keep"] for s in ("연기금", "개인")}
    F = pd.DataFrame({"pen": keep["연기금"]["m6"], "inst": flow_measures(P, "기관합계")["c1"], "indiv": keep["개인"]["m4"],
                      "overhang": pd.read_pickle(VPARTS / "measures.pkl")["overhang"].to_numpy(), "ss20": h_values(P)["h_ss20"]}, index=P.index)
    F.to_pickle(f)
    return F


# ---------------- B ----------------
def part_b(P, M, rng) -> list:
    f = PARTS / "b.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells = []
    for nm, (k, cond) in IND.items():
        rr = r2(P, M[k], cond)
        for H in (5, 20, 60):
            sel = P.wk if H == 5 else P.mo
            s = fm_series(P, sel, M[k], H, cond)
            if len(s) < 40:
                continue
            raw = raw_series(P, sel, M[k], H, cond)
            jr = judged(raw, rng)
            cells.append({"측정": nm, "키": k, "기간": H, "조건형": cond, **judged(s, rng), "통제 R²": rr, "원 스프레드 앞/최근": mm(raw),
                          "원 스프레드 판정(따라가기 / 되돌림)": [jr["따라가기 판정"], jr["되돌림 판정"]],
                          "이미 본 것": SEEN.get(nm[0], ""), "최근 3년 계수": round(float(s[s.index >= RECENT3].mean()), 3)})
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기(+)" if c_["따라가기 판정"] == "검증됨" else "되돌림(−)" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
        c_["통제 겹침 — 해석 보류"] = bool(c_["살아남음"] and (c_["통제 R²"] or 0) >= 0.9)
    pickle.dump(cells, open(f, "wb"))
    return cells


# ---------------- C ----------------
def tertiles(P, V: pd.DataFrame, cond: dict, sel) -> dict:
    lab = {}
    for k in V.columns:
        v = V[k].where(sel)
        if cond[k]:
            lab[k] = np.where(v.isna(), -1, (v > 0.5).astype(int)).astype(np.int8)
        else:
            r = v.groupby(P.date).rank(pct=True)
            lab[k] = np.where(r.isna(), -1, np.where(r <= 1 / 3, 0, np.where(r <= 2 / 3, 1, 2))).astype(np.int8)
    return lab


def c_series(date, x, la, lb, ext_a, ext_b) -> pd.DataFrame:
    """조합 4칸의 날짜별 교차 효과 = 칸 평균(x − 분위 a 평균 − 분위 b 평균) · 칸 종목 수."""
    ok = (la >= 0) & (lb >= 0) & np.isfinite(x)
    d = pd.DataFrame({"date": date[ok], "x": x[ok], "a": la[ok], "b": lb[ok]})
    d["ma"] = d.groupby(["date", "a"]).x.transform("mean")
    d["mb"] = d.groupby(["date", "b"]).x.transform("mean")
    d["res"] = d.x - d.ma - d.mb
    d = d[d.a.isin(ext_a) & d.b.isin(ext_b)]
    return d.groupby(["date", "a", "b"]).res.agg(["mean", "size"]).reset_index()


def part_c(P, V, cond, names, rng) -> list:
    f = PARTS / "c.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    mo = P.mo & (P.date >= START)
    selfile = PARTS / "c_selected.json"
    hi = lambda k: 1 if cond[k] else 2
    if not selfile.exists():
        pre = mo & (P.date < m.SPLIT)
        lab = tertiles(P, V, cond, pre)
        date = P.date.to_numpy()
        stats = []
        for H in (20, 60):
            x = np.where(pre, P[f"x{H}"].to_numpy(float), np.nan)
            for a, b in combinations(V.columns, 2):
                g = c_series(date, x, lab[a], lab[b], (0, hi(a)), (0, hi(b)))
                g = g[g["size"] >= 5]
                for (ea, eb), z in g.groupby(["a", "b"]):
                    if len(z) < 40 or z["size"].mean() < 15:
                        continue
                    t = z["mean"].mean() / (z["mean"].std(ddof=1) / np.sqrt(len(z)))
                    stats.append({"a": a, "b": b, "ea": int(ea), "eb": int(eb), "H": H, "앞 평균": float(z["mean"].mean()), "앞 t": float(t),
                                  "앞 달 수": int(len(z)), "칸 종목 수 평균": float(z["size"].mean())})
            print("C pre done", H, len(stats), flush=True)
        S = pd.DataFrame(stats)
        S["abs_t"] = S["앞 t"].abs()
        top = S.sort_values("abs_t", ascending=False).head(30)
        sel_list = top.drop(columns="abs_t").to_dict("records")
        selfile.write_text(json.dumps({"고른 날": pd.Timestamp.now().isoformat(), "후보 칸 수(표본 하한 통과)": int(len(S)),
                                       "고른 30칸": sel_list}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("C selected saved", len(S), flush=True)
    sel_list = json.loads(selfile.read_text(encoding="utf-8"))["고른 30칸"]
    lab = tertiles(P, V, cond, mo)
    date = P.date.to_numpy()
    lev = lambda k, e: ("상" if e == hi(k) else "하")
    cells = []
    for s_ in sel_list:
        a, b, ea, eb, H = s_["a"], s_["b"], s_["ea"], s_["eb"], s_["H"]
        x = np.where(mo, P[f"x{H}"].to_numpy(float), np.nan)
        g = c_series(date, x, lab[a], lab[b], (ea,), (eb,))
        g = g[g["size"] >= 5]
        s = pd.Series(g["mean"].to_numpy(), index=pd.DatetimeIndex(g.date))
        sg = 1 if s_["앞 평균"] > 0 else -1
        j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": sg * s.to_numpy()}), rng)
        cells.append({"칸": f"{names[a]} {lev(a, ea)} × {names[b]} {lev(b, eb)}", "a": a, "b": b, "ea": ea, "eb": eb, "기간": H,
                      "앞 t(고를 때)": round(s_["앞 t"], 2), "교차 효과 앞/최근": [round(float(s[s.index < m.SPLIT].mean()), 3), round(float(s[s.index >= m.SPLIT].mean()), 3)],
                      "최근 3년": round(float(s[s.index >= RECENT3].mean()), 3), "칸 종목 수 평균": round(float(g["size"].mean()), 1),
                      "최근 CI(앞 부호 맞춘)": j.get("최근 CI"), "최근1/최근2(앞 부호 맞춘)": [j.get("R 최근1"), j.get("R 최근2")],
                      "판정": j["판정"], "p": boot_p(s, rng), "앞 부호": sg})
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] == "검증됨" and q is not None and q <= 0.10)
    pickle.dump(cells, open(f, "wb"))
    return cells


# ---------------- D ----------------
def part_d(P, M, F, rng) -> dict:
    f = PARTS / "d.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    import lightgbm as lgb
    mo = P.mo & (P.date >= START)
    D = P.loc[mo, ["date", "code", "x20", "x60"] + [f"q_{k}" for k in CTRL]].copy()
    feats = [f"q_{k}" for k in CTRL]
    for k, cnd in [*IND.values(), *FLOW.values()]:
        src = M[k] if k in M else F[k]
        v = src[mo]
        D[f"f_{k}"] = v.astype(np.float32) if cnd else (v.groupby(D.date).rank(pct=True) - 0.5).astype(np.float32)
        feats.append(f"f_{k}")
    for H in (20, 60):
        D[f"y{H}"] = (D[f"x{H}"].groupby(D.date).rank(pct=True) - 0.5).astype(np.float32)
    months = np.sort(D.date.unique())
    preds = {H: {"gb": pd.Series(np.nan, index=D.index), "lin": pd.Series(np.nan, index=D.index)} for H in (20, 60)}
    params = dict(num_leaves=31, learning_rate=0.05, n_estimators=300, min_child_samples=500, colsample_bytree=0.8, random_state=0, n_jobs=8, verbose=-1)
    last_model = {}
    for H, gap in ((20, 35), (60, 100)):
        for t in months:
            t = pd.Timestamp(t)
            if t < pd.Timestamp("2019-01-01"):
                continue
            tr = D[(D.date <= t - pd.Timedelta(days=gap)) & D[f"y{H}"].notna()]
            te = D.date == t
            gbm = lgb.LGBMRegressor(**params).fit(tr[feats], tr[f"y{H}"])
            preds[H]["gb"][te] = gbm.predict(D.loc[te, feats])
            Xtr = np.c_[np.ones(len(tr)), tr[feats].fillna(0).to_numpy(float)]
            beta = np.linalg.lstsq(Xtr, tr[f"y{H}"].to_numpy(float), rcond=None)[0]
            preds[H]["lin"][te] = np.c_[np.ones(te.sum()), D.loc[te, feats].fillna(0).to_numpy(float)] @ beta
            last_model[H] = gbm
        print("D done", H, flush=True)
    res, series = {}, {}
    for H in (20, 60):
        for kind in ("gb", "lin"):
            p = preds[H][kind]
            z = D.assign(p=p).dropna(subset=["p", f"x{H}"])
            r = z.groupby("date").p.rank(pct=True)
            s = (z[r > 0.9].groupby("date")[f"x{H}"].mean() - z[r <= 0.1].groupby("date")[f"x{H}"].mean()).dropna()
            s.index = pd.DatetimeIndex(s.index)
            series[(H, kind)] = s
    # 중요도 · 상호작용(마지막 모형)
    imp = {}
    for H in (20, 60):
        gbm = last_model[H]
        smp = D[feats].sample(min(20000, len(D)), random_state=0)
        contrib = gbm.predict(smp, pred_contrib=True)[:, :-1]
        mabs = pd.Series(np.abs(contrib).mean(0), index=feats).sort_values(ascending=False)
        gain = pd.Series(gbm.booster_.feature_importance("gain"), index=feats)
        pairs = {}
        for tree in gbm.booster_.dump_model()["tree_info"]:
            def walk(node, parent):
                if "split_feature" not in node:
                    return
                fname = feats[node["split_feature"]]
                if parent is not None and parent != fname:
                    key = tuple(sorted((parent, fname)))
                    pairs[key] = pairs.get(key, 0.0) + node["split_gain"]
                walk(node["left_child"], fname)
                walk(node["right_child"], fname)
            walk(tree["tree_structure"], None)
        top_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:5]
        imp[H] = {"기여도 평균 절댓값 상위 10": {k: round(float(v), 5) for k, v in mabs.head(10).items()},
                  "이득 상위 10": {k: round(float(v), 1) for k, v in gain.sort_values(ascending=False).head(10).items()},
                  "부모 − 자식 분할 쌍 이득 상위 5": [{"쌍": list(k), "이득": round(float(v), 1)} for k, v in top_pairs]}
    out = {"series": series, "imp": imp, "preds": {H: preds[H]["gb"].to_numpy() for H in (20, 60)}, "index": D.index.to_numpy()}
    pickle.dump(out, open(f, "wb"))
    return out


def judge_d(Dres, rng) -> list:
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells = []
    for (H, kind), s in Dres["series"].items():
        jp, jn = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy()}), rng), judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": -s.to_numpy()}), rng)
        cells.append({"칸": f"D {'부스팅' if kind == 'gb' else '선형'} 예측 상위 − 하위 10% · {H}일", "기간": H, "종류": kind, "달 수 앞/최근": [int((s.index < m.SPLIT).sum()), int((s.index >= m.SPLIT).sum())],
                      "스프레드 앞/최근": mm(s), "최근 3년": round(float(s[s.index >= RECENT3].mean()), 3), "최근 CI": jp.get("최근 CI"),
                      "최근1/최근2": [jp.get("R 최근1"), jp.get("R 최근2")], "이긴 달": round(float((s > 0).mean()), 3),
                      "판정": jp["판정"], "반대 방향 판정": jn["판정"], "p": boot_p(s, rng)})
    for H in (20, 60):
        a, b = Dres["series"][(H, "gb")], Dres["series"][(H, "lin")]
        A = pd.DataFrame({"code": "X", "entry_date": a.index, "R": a.to_numpy()})
        B = pd.DataFrame({"code": "X", "entry_date": b.index, "R": b.to_numpy()})
        j = judge_diff(A, B, rng)
        pair = (a - b).dropna()
        from validate_trendlines import diff_p
        cells.append({"칸": f"D 부스팅 − 선형 · {H}일", "기간": H, "종류": "diff", "차이": {k: v for k, v in j.items() if k != "판정"},
                      "짝 차이 앞/최근 · 이긴 달": mm(pair) + [round(float((pair > 0).mean()), 3)], "판정": j["판정"], "p": diff_p(A, B, rng)})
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
    M = indicators(P)
    F = flow_vars(P)
    print("inputs ready", flush=True)
    cb = part_b(P, M, rng)
    print("B done", sum(c_["살아남음"] for c_ in cb), flush=True)
    wait_hub_window()
    V = pd.concat([M, F], axis=1)
    cond = {**{k: c for k, c in IND.values()}, **{k: c for k, c in FLOW.values()}}
    names = {**{k: nm for nm, (k, _) in IND.items()}, **{k: nm for nm, (k, _) in FLOW.items()}}
    cc = part_c(P, V, cond, names, rng)
    print("C done", sum(c_["살아남음"] for c_ in cc), flush=True)
    wait_hub_window()
    Dres = part_d(P, M, F, rng)
    cd = judge_d(Dres, rng)
    print("D done", sum(c_["살아남음"] for c_ in cd), flush=True)
    # 2단계
    cand = []
    for c_ in cb:
        if c_["살아남음"] and c_["기간"] == 60 and not c_["통제 겹침 — 해석 보류"]:
            fl = topflag(P, M[c_["키"]], c_["조건형"], pd.Series(True, index=P.index))
            flb = topflag(P, M[c_["키"]], c_["조건형"], P.basket)
            cand.append((c_["q"], f"B {c_['측정']} · 60일", "빼기" if c_["방향"].startswith("되돌림") else "사기", fl, flb))
    lab_all = tertiles(P, V, cond, P.mo)
    lab_bsk = tertiles(P, V, cond, P.mo & P.basket)
    for c_ in cc:
        if c_["살아남음"] and c_["기간"] == 60:
            mk = lambda L: np.where((L[c_["a"]] < 0) | (L[c_["b"]] < 0), np.nan, ((L[c_["a"]] == c_["ea"]) & (L[c_["b"]] == c_["eb"])).astype(float))
            cand.append((c_["q"], f"C {c_['칸']} · 60일", "사기" if c_["앞 부호"] > 0 else "빼기", mk(lab_all), mk(lab_bsk)))
    for c_ in cd:
        if c_["살아남음"] and c_["기간"] == 60 and c_["종류"] == "gb":
            pr = pd.Series(np.nan, index=P.index)
            pr.loc[Dres["index"]] = Dres["preds"][60]
            fl = topflag(P, pr.to_numpy(), False, pd.Series(True, index=P.index))
            flb = topflag(P, pr.to_numpy(), False, P.basket)
            cand.append((c_["q"], "D 부스팅 예측 상위 10% · 60일", "사기", fl, flb))
    cand = sorted(cand, key=lambda z: z[0])[:3]
    mo = P.mo & (P.date >= START)
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    stage2 = []
    for q0, nm, mode, fl, flb in cand:
        x = stage2_series(P, fl, mode, "ret20", mo)
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), np.random.default_rng(7))
        xb = stage2_series(P, flb, mode, "ret20", mo & P.basket)
        jb = judge(pd.DataFrame({"code": "X", "entry_date": xb.index, "R": xb.to_numpy(float)}), np.random.default_rng(8))
        hold = {}
        for Hh in (60, 250):
            xh = stage2_series(P, fl, mode, f"x{Hh}", mo)
            hold[f"{Hh}일 보유 차이 앞/최근 · 최근 3년 · 이긴 달"] = mm(xh) + [round(float(xh[xh.index >= RECENT3].mean()), 3), round(float((xh > 0).mean()), 3)]
        d = pd.DataFrame({"date": P.date, "f": fl})[mo].dropna()
        stage2.append({"칸": f"{nm} → {mode}", "1단계 q": q0, "매달 해당 비율": round(float(d.groupby("date").f.mean().mean()), 3),
                       "모집단 대비 월 차이 앞/최근": mm(x), "최근 3년": round(float(x[x.index >= RECENT3].mean()), 3), "이긴 달": round(float((x > 0).mean()), 3),
                       "판정 세부": {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근")},
                       "판정": j["판정"], "p": boot_p(x, np.random.default_rng(9)),
                       "바스켓 안": {"차이 앞/최근": mm(xb), "이긴 달": round(float((xb > 0).mean()), 3), "판정": jb["판정"], "최근 CI": jb.get("최근 CI")}, **hold})
    for c2, q in zip(stage2, bh([z["p"] for z in stage2])):
        c2["q"] = q
    out = results_dir()
    pd.DataFrame(cb).to_csv(out / "indicator_scan_b_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cc).to_csv(out / "indicator_scan_c_cells.csv", index=False, encoding="utf-8-sig")
    sel = json.loads((PARTS / "c_selected.json").read_text(encoding="utf-8"))
    summ = {"B 칸": len(cb), "B 살아남음": int(sum(c_["살아남음"] for c_ in cb)), "B 통제 겹침 보류": int(sum(c_["통제 겹침 — 해석 보류"] for c_ in cb)),
            "C 후보(표본 하한 통과)": sel["후보 칸 수(표본 하한 통과)"], "C 고른 칸": len(cc), "C 살아남음": int(sum(c_["살아남음"] for c_ in cc)),
            "D 칸": len(cd), "D 살아남음": int(sum(c_["살아남음"] for c_ in cd)), "2단계 칸": len(stage2)}
    res = {"요약": summ, "B 살아남은 칸": [c_ for c_ in cb if c_["살아남음"]], "C 칸": cc, "D 칸": cd, "D 중요도 · 상호작용": Dres["imp"], "2단계": stage2}
    (out / "indicator_scan.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
