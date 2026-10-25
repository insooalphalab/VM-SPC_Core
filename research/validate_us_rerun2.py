"""9.345 (2부) 미국에서 다시 — 9.331 C(2개 교차, 앞에서 고르고 최근 확인) · D(LightGBM vs 선형 걷는 앞 학습) · 9.341 매도 점수(가격 + VIX · SPY 장세 · 매크로 부담)
— docs/검증/07_수급_외부자료.md 사전 등록 그대로. 국장 함수에 미국 자료를 바꿔 끼움.

  python research/validate_us_rerun2.py   → results/us_rerun2.json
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

import validate_fail_doe_market as m
from v2_config import results_dir
from validate_hub_themes2 import bh
import us_base as ub

PARTS = ub.PARTS
HUBM = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")


def part_cd(rng) -> dict:
    import validate_indicator_scan as ins
    ins.stock_series, ins.PARTS = ub.us_series, PARTS / "indicators"
    P = ub.us_base()
    M = ins.indicators(P)
    # C: 지표 31개끼리(미국엔 수급 · 공매도 · 매물대 변수 없음 — 매물대는 9.328 미국 측정에서 가져옴)
    vm = pd.read_pickle(PARTS / "volume" / "measures.pkl")
    V = M.copy()
    V["overhang"] = vm["overhang"]
    cond = {**{k: c for k, c in ins.IND.values()}, "overhang": False}
    names = {**{k: nm for nm, (k, _) in ins.IND.items()}, "overhang": "매물대 비중"}
    cc = ins.part_c(P, V, cond, names, rng)
    F = pd.DataFrame({"pen": np.nan, "inst": np.nan, "indiv": np.nan, "overhang": vm["overhang"], "ss20": np.nan}, index=P.index)
    Dres = ins.part_d(P, M, F, rng)
    cd = ins.judge_d(Dres, rng)
    sel = json.loads((PARTS / "indicators" / "c_selected.json").read_text(encoding="utf-8"))
    return {"C 후보(표본 하한)": sel["후보 칸 수(표본 하한 통과)"], "C 칸": cc, "C 살아남음": int(sum(c_["살아남음"] for c_ in cc)),
            "D 칸": cd, "D 살아남음": int(sum(c_["살아남음"] for c_ in cd)), "D 중요도": Dres["imp"]}


def part_sell(rng) -> dict:
    import validate_sell_score as ss
    ss.PARTS = PARTS / "sell"
    ss.PARTS.mkdir(parents=True, exist_ok=True)
    f = ss.PARTS / "dataset.pkl"
    if f.exists():
        D = pd.read_pickle(f)
    else:
        P = ub.us_base()
        P = P[P.wk]
        spy = ub.us_bars("SPY").close
        rows = []
        for code, g in P.groupby("code", observed=True):
            b = ub.us_bars(code)
            dts = pd.DatetimeIndex(g.date)
            F_ = ss.stock_features(b, None, None, dts)
            c = b.close
            pos, kp = c.index.get_indexer(dts), spy.index.get_indexer(dts)
            for H in ss.HS:
                fr, kr = np.full(len(dts), np.nan), np.full(len(dts), np.nan)
                ok, okk = (pos >= 0) & (pos + H < len(c)), (kp >= 0) & (kp + H < len(spy))
                fr[ok] = (c.to_numpy()[pos[ok] + H] / c.to_numpy()[pos[ok]] - 1) * 100
                kr[okk] = (spy.to_numpy()[kp[okk] + H] / spy.to_numpy()[kp[okk]] - 1) * 100
                F_[f"y{H}"], F_[f"k{H}"] = fr, kr
            F_["code"] = code
            rows.append(F_.reset_index().rename(columns={"index": "date"}))
        D = pd.concat(rows, ignore_index=True)
        ma60 = spy.rolling(60).mean()
        reg = pd.Series(np.where((spy > ma60) & (ma60 > ma60.shift(20)), 1, np.where((spy < ma60) & (ma60 < ma60.shift(20)), -1, 0)), index=spy.index)
        mx = pd.read_csv(HUBM / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
        vix = mx["y_vix"].dropna()
        vr = vix.rolling(252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
        bur = pd.read_pickle(results_dir() / "sell_score_parts" / "burden.pkl").dropna()
        dts = pd.DatetimeIndex(D.date.unique())
        j = bur.index.searchsorted(dts, side="right") - 1
        Mk = pd.DataFrame({"regime": reg.reindex(dts, method="ffill").to_numpy(), "burden": np.where(j >= 0, bur.to_numpy()[np.maximum(j, 0)], np.nan),
                           "vk": vix.reindex(dts, method="ffill").to_numpy(), "vk_rank": vr.reindex(dts, method="ffill").to_numpy()}, index=dts)
        D = D.join(Mk, on="date")
        D.to_pickle(f)
    oos = D.date >= pd.Timestamp("2019-01-01")
    pre, rec = oos & (D.date < m.SPLIT), D.date >= m.SPLIT
    feats = [x for x in ss.FEATS if x not in ss.FAM["수급"]] + ["overhang"]
    table, cells = [], []
    for H, kind in ss.LABELS:
        y = ss.label(D, H, kind)
        for model in ("logit", "lgb"):
            p = ss.walk(D, H, kind, model, feats, f"us_{H}_{kind}_{model}")
            row = {"점수": f"{H}일 · {'절대' if kind == 'abs' else '시장(SPY) 대비'} · {model}", "기저율 최근": round(float(y[rec].mean()), 3),
                   "AUC 앞 · 최근": [ss.auc(p[pre], y[pre]), ss.auc(p[rec], y[rec])]}
            z = pd.DataFrame({"p": p[rec], "y": y[rec]}).dropna()
            z["dec"] = pd.qcut(z.p.rank(method="first"), 10, labels=False)
            row["최근 10분위별 실제 비율"] = [round(float(v), 3) for v in z.groupby("dec").y.mean()]
            row["점수 ≥ 60 · 70 비율"] = [round(float((z.p >= t).mean()), 3) for t in (0.6, 0.7)]
            table.append(row)
            if H in (20, 60):
                ss.COST = 0.1
                s, share = ss.use_series(D[oos], p[oos], H, kind, 0.7)
                cells.append({"칸": f"쓸모 {row['점수']} · 문턱 70", "판 비율": round(share, 3), **ss.jser(s, H, rng)})
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] in ("검증됨", "최근경향", "약함") and q is not None and q <= 0.10)
    return {"표": table, "쓸모 칸": cells}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    res = {"9.331 C · D(미국)": part_cd(rng)}
    print("cd done", flush=True)
    res["9.341 매도 점수(미국)"] = part_sell(rng)
    (results_dir() / "us_rerun2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
