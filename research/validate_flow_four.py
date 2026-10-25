"""9.352 수급 "넷 엮기" — 현물 대금 · 현물 수량(단가 쏠림) · 선물 대금 상태 조합 + 걷는 앞 결합 모형 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

정의 · 판정 함수는 9.350 validate_spot_arbt.py와 같음. 허브 futures_investor.csv는 읽기만.

  python research/validate_flow_four.py   → results/flow_four.json · flow_four_cells.csv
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

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import validate_box as vb
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_spot_arbt import BLK, HS, SPLIT, START, Y2025, cell, ctrl, frame, scale
from validate_trendlines import diff_p

FUT = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\2_kr_market\data\futures_investor.csv")
WHO = {"외국인": ("foreign", "frgn_amt"), "기관": ("inst", "orgn_amt"), "개인": ("indiv", "prsn_amt")}
OOS0 = pd.Timestamp("2019-01-01")
LGB = dict(num_leaves=15, learning_rate=0.05, n_estimators=200, min_child_samples=100, colsample_bytree=0.8, random_state=0, verbose=-1)


def market_price(idx: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    amt, vol = pd.Series(0.0, index=idx), pd.Series(0.0, index=idx)
    for p in (data_dir() / LONG_HISTORY).glob("*.csv"):
        if p.stem in ("069500", "229200"):
            continue
        b = load_bars(LONG_HISTORY, p.stem)
        b.index = pd.to_datetime(b.index)
        b = b.reindex(idx)
        amt = amt.add((b.close * b.volume).fillna(0), fill_value=0)
        vol = vol.add(b.volume.fillna(0), fill_value=0)
    return amt, vol


def rank3(s: pd.Series) -> pd.Series:
    return s.rolling(756, min_periods=378).rank(pct=True)


def tilt(a: pd.Series, q: pd.Series, mamt: pd.Series, mvol: pd.Series, W: int) -> pd.Series:
    ca, cq = a.rolling(W).sum(), q.rolling(W).sum()
    small = cq.abs() < 0.2 * cq.abs().rolling(250, min_periods=200).mean().shift(1)
    unit = (ca / cq).where((np.sign(ca) == np.sign(cq)) & ~small & (cq != 0))
    mkt = mamt.rolling(W).sum() / mvol.rolling(W).sum()
    return np.log(unit / mkt)


def walk(X: pd.DataFrame, y: pd.Series, H: int, model: str) -> pd.Series:
    idx = X.index
    out = pd.Series(np.nan, index=idx)
    months = pd.date_range(OOS0, idx[-1], freq="MS")
    pos = pd.Series(np.arange(len(idx)), index=idx)
    for ms in months:
        test = idx[(idx >= ms) & (idx < ms + pd.offsets.MonthBegin(1))]
        if not len(test):
            continue
        first = pos[test[0]]
        tr = idx[(idx >= START) & (pos.to_numpy() < first - H)]
        tr = tr[y.reindex(tr).notna().to_numpy()]
        if len(tr) < 250:
            continue
        Xtr = X.loc[tr]
        med = Xtr.median()
        Xtr, Xte = Xtr.fillna(med).fillna(0), X.loc[test].fillna(med).fillna(0)  # 아직 값이 하나도 없는 변수는 0
        if model == "lgb":
            m = lgb.LGBMRegressor(**LGB).fit(Xtr, y.loc[tr])
            out.loc[test] = m.predict(Xte)
        else:
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
            m = Ridge(alpha=10.0).fit((Xtr - mu) / sd, y.loc[tr])
            out.loc[test] = m.predict((Xte - mu) / sd)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    fut = pd.read_csv(FUT)
    fut = fut[fut.source == "krx"]
    fut.index = pd.to_datetime(fut.date)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    k.index = pd.to_datetime(k.index)
    idx = inv.index.intersection(fut.index).intersection(k.index)
    kk = k.reindex(idx)
    Y = {H: (kk.shift(-H) / kk - 1) * 100 for H in HS}
    past = {w: (kk / kk.shift(w) - 1) * 100 for w in (20, 60, 250)}
    mamt, mvol = market_price(idx)
    cum = lambda s, w: s.rolling(w, min_periods=w).sum()

    spot = {w: scale(inv[f"{c}_amt"].reindex(idx).astype(float)) for w, (c, _) in WHO.items()}
    futs = {w: scale(fut[c].reindex(idx).astype(float)) for w, (_, c) in WHO.items()}
    tl = {(w, W): tilt(inv[f"{c}_amt"].reindex(idx).astype(float), inv[f"{c}_qty"].reindex(idx).astype(float), mamt, mvol, W)
          for w, (c, _) in WHO.items() for W in (5, 20, 60)}
    tr20 = {w: rank3(tl[(w, 20)]) for w in WHO}

    rows, meta = [], {}

    def add(group, who, name, mk, other, valid, H, with_ctrl=True):
        A, B = frame(mk, Y[H], other)
        base = float(Y[H][valid & (Y[H].index >= START)].mean())
        r = cell(A, B, H, base, rng)
        if with_ctrl:
            r["직전20일 통제 최근"] = ctrl(mk[valid], Y[H][valid], past[20][valid])
        rows.append({"묶음": group, "주체": who, "칸": name, "결과": H, "평소": round(base, 3), **r})

    # A 단가 쏠림 단독
    for who in WHO:
        rk = tr20[who]
        valid = rk.notna()
        meta[f"쏠림 값 있는 날 {who}"] = int(valid[idx >= START].sum())
        for H in HS:
            add("A 쏠림", who, "쏠림 상위 1/3 − 하위 1/3", valid & (rk >= 2 / 3), valid & (rk <= 1 / 3), valid, H, False)
    # B 넷 상태
    for who in WHO:
        s20, f20, rk = cum(spot[who], 20), cum(futs[who], 20), tr20[who]
        valid = s20.notna() & f20.notna() & rk.notna()
        for ss in (1, -1):
            for fs in (1, -1):
                for big in (True, False):
                    mk = valid & (np.sign(s20) == ss) & (np.sign(f20) == fs) & ((rk >= 0.5) if big else (rk < 0.5))
                    nm = f"현{'+' if ss > 0 else '−'} 선{'+' if fs > 0 else '−'} {'대형' if big else '중소형'}"
                    for H in HS:
                        add("B 넷 상태", who, nm, mk, valid & ~mk, valid, H)

    # C 결합 모형
    feats = {}
    for who in WHO:
        for W in (5, 20, 60):
            feats[f"{who} 현물 {W}"] = cum(spot[who], W)
            feats[f"{who} 선물 {W}"] = cum(futs[who], W)
            feats[f"{who} 쏠림 {W}"] = rank3(tl[(who, W)])
    for w in (20, 60, 250):
        feats[f"KOSPI 직전 {w}"] = past[w]
    X = pd.DataFrame(feats, index=idx).replace([np.inf, -np.inf], np.nan)
    mom = [f"KOSPI 직전 {w}" for w in (20, 60, 250)]
    preds, model_desc = {}, {}
    for H in (20, 60):
        y = Y[H]
        for nm, cols, kind in (("릿지 전체", list(X.columns), "ridge"), ("LightGBM 전체", list(X.columns), "lgb"), ("모멘텀만 릿지", mom, "ridge")):
            p = walk(X[cols], y, H, kind)
            preds[(nm, H)] = p
            z = pd.DataFrame({"p": p, "y": y}).dropna()
            lo, hi = z.p.quantile(1 / 3), z.p.quantile(2 / 3)
            A = pd.DataFrame({"code": "K", "entry_date": z.index[z.p >= hi], "R": z.y[z.p >= hi].to_numpy()})
            B = pd.DataFrame({"code": "K", "entry_date": z.index[z.p <= lo], "R": z.y[z.p <= lo].to_numpy()})
            vb.BLOCK = BLK[H]
            j = judge_diff(A, B, rng)
            # 표본 밖 R²: 과거 평균(확장, 결과 다 나온 날만) 대비
            hm = y.shift(H).expanding(250).mean().reindex(z.index)
            r2 = lambda s: round(float(1 - ((s.y - s.p) ** 2).sum() / ((s.y - s.hm) ** 2).sum()), 4)
            zz = z.assign(hm=hm).dropna()
            ic = lambda s: round(float(s.p.corr(s.y, method="spearman")), 3)
            model_desc[f"{nm} {H}일"] = {
                "IC 앞(2019 – 2021-05)": ic(z[z.index < SPLIT]), "IC 최근": ic(z[z.index >= SPLIT]),
                "IC 최근 2025 – 뺌": ic(z[(z.index >= SPLIT) & (z.index < Y2025)]),
                "R²OS 앞": r2(zz[zz.index < SPLIT]), "R²OS 최근": r2(zz[zz.index >= SPLIT]),
                "상위 − 하위 1/3 앞": j["앞"], "최근": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]]}
            rows.append({"묶음": "C 모형", "주체": "전체", "칸": nm, "결과": H, "기대": "좋음", "앞": j["앞"], "최근": j["최근"],
                         "최근 CI(기대 방향)": j["최근 CI"], "최근1/최근2(기대 방향)": [j["최근1"], j["최근2"]],
                         "칸 날": int(len(A)), "판정": j["판정"], "p": diff_p(A, B, rng)})
        tr = X.index[(X.index >= START) & y.notna().to_numpy()]
        Xtr = X.loc[tr].fillna(X.loc[tr].median()).fillna(0)
        m = lgb.LGBMRegressor(**LGB).fit(Xtr, y.loc[tr])
        contrib = np.abs(m.predict(Xtr, pred_contrib=True)[:, :-1]).mean(0)
        model_desc[f"LightGBM 기여도 상위 {H}일(전체 기간 학습, 서술)"] = dict(sorted(zip(X.columns, np.round(contrib, 3)), key=lambda t: -t[1])[:8])
    meta["모형"] = model_desc

    q = bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = qq
    ps = [r["p"] for r in rows if r["p"] is not None]
    sign = [r for r in rows if r.get("최근") is not None and r["묶음"] != "C 모형"]
    meta.update({"칸": len(rows), "p 계산": len(ps), "p<0.05": sum(p < 0.05 for p in ps), "우연 기대 p<0.05": round(0.05 * len(ps), 1),
                 "살아남음 q≤0.10": sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10),
                 "앞 · 최근 부호 일치(A · B)": round(float(np.mean([np.sign(r["앞"]) == np.sign(r["최근"]) for r in sign])), 3),
                 "판정 수": pd.Series([r["판정"] for r in rows]).value_counts().to_dict(),
                 "묶음별 p<0.05": pd.Series([r["묶음"] for r in rows if r["p"] is not None and r["p"] < 0.05]).value_counts().to_dict()})

    # D 9.351 단서 + 쏠림(서술): B 기관 현+ 선+ 대형 / 중소형 60일과 쏠림 없이(9.351 같은 칸)
    s20, f20 = cum(spot["기관"], 20), cum(futs["기관"], 20)
    both = (s20 > 0) & (f20 > 0)
    d = {}
    for nm, mk, valid in (("쏠림 없이(9.351)", both, s20.notna() & f20.notna()),
                          ("대형", both & (tr20["기관"] >= 0.5), s20.notna() & f20.notna() & tr20["기관"].notna()),
                          ("중소형", both & (tr20["기관"] < 0.5), s20.notna() & f20.notna() & tr20["기관"].notna())):
        y = Y[60][valid & (idx >= START)]
        m_ = mk.reindex(y.index)
        sub = lambda lo, hi: round(float(y[m_ & (y.index >= lo) & (y.index < hi)].mean() - y[~m_ & (y.index >= lo) & (y.index < hi)].mean()), 3)
        d[nm] = {"날": int(m_.sum()), "앞": sub(START, SPLIT), "최근": sub(SPLIT, pd.Timestamp("2100-01-01")), "최근 2025 – 뺌": sub(SPLIT, Y2025)}
    meta["D 기관 현+ 선+ × 쏠림 → 60일(서술)"] = d
    # 쏠림 시계열 점검: 2018-05 액면 분할 전후 평균(서술)
    meta["쏠림 20일 평균 2018-01 – 04 / 2018-06 – 09"] = {w: [round(float(tl[(w, 20)]["2018-01":"2018-04"].mean()), 3),
                                                         round(float(tl[(w, 20)]["2018-06":"2018-09"].mean()), 3)] for w in WHO}

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "flow_four_cells.csv", index=False, encoding="utf-8-sig")
    keep = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])[:20]
    (out / "flow_four.json").write_text(json.dumps({"요약": meta, "상위 20칸": keep, "C 모형 칸": [r for r in rows if r["묶음"] == "C 모형"]},
                                                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    for r in keep + [r for r in rows if r["묶음"] in ("A 쏠림", "C 모형")]:
        print(r["묶음"], r["주체"], r["칸"], r["결과"], "기대", r.get("기대"), "앞", r.get("앞"), "최근", r.get("최근"),
              "25뺌", r.get("최근 2025 – 뺌"), "통제", r.get("직전20일 통제 최근"), "−평소", r.get("칸 평균 − 평소"),
              "날", r.get("칸 날"), r["판정"], "p", r["p"], "q", r["q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
