"""9.293 – 9.298 매크로 분기 단위 → 다음 분기 국장(VM-Hub 요청 6) — docs/검증/05_장세.md 사전 등록 그대로.

  매월 말 관측, 특징 = 직전 63일 평균 − 그 앞 63일 평균(금리류 %p, 가격류 %), 그때까지 분포의 상 · 하위 1/3 · 부호.
  결과 = 다음날 시가 → 63거래일 종가: KODEX 200(비용 0.25) · 테마 묶음 상대. 블록 = 63거래일.

  python research/validate_hub_quarter.py   → results/hub_quarter.json · hub_quarter_cells.csv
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
import validate_hub_themes2 as v2
from rejudge_top_rules import judge_diff
from validate_compression_regime import regime
from validate_hub_themes import HUB
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

vb.BLOCK = 63            # 겹치는 3개월 결과 — 블록 ≥ 3개월(이 스크립트에서만)
v2.HS = (63,)
H, COST = 63, 0.25
START = pd.Timestamp("2016-01-01")
GROWTH = ["반도체", "인터넷", "바이오", "게임"]
VALUE = ["금융(은행 · 보험)", "철강", "에너지화학", "건설"]
EXPORT = ["반도체", "반도체 소부장", "자동차", "조선", "2차전지"]
DOMESTIC = ["금융(은행 · 보험)", "필수소비재", "건설", "인터넷", "엔터"]
CYCL = ["철강", "조선", "에너지화학", "반도체"]
DEF = ["필수소비재", "금융(은행 · 보험)"]


def macro(cal) -> pd.DataFrame:
    m = pd.read_csv(HUB / "4_macro" / "data" / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    hy = pd.read_csv(data_dir() / "_market" / "hyg_ief_yahoo.csv", parse_dates=["date"]).set_index("date").sort_index()
    m["CU_AU"] = m["COPPER"] / m["GOLD"]
    m = m.join((hy["HYG"] / hy["IEF"]).rename("HYG_IEF"), how="outer")
    return m.ffill().reindex(cal, method="pad")


def feature(s: pd.Series, kind: str) -> pd.Series:
    a = s.rolling(63, min_periods=50).mean()
    return a - a.shift(63) if kind == "diff" else (a / a.shift(63) - 1) * 100


def level_pct(s: pd.Series) -> pd.Series:
    a = s.rolling(63, min_periods=50).mean()
    return a.rolling(1260, min_periods=1200).apply(lambda w: (w <= w[-1]).mean(), raw=True)


def terciles(f: pd.Series, months: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    v = f.reindex(months)
    hi, lo = pd.Series(False, index=months), pd.Series(False, index=months)
    for i, t in enumerate(months):
        hist = v.iloc[: i + 1].dropna()
        if len(hist) >= 12 and pd.notna(v.iloc[i]):
            hi.iloc[i] = v.iloc[i] >= hist.quantile(2 / 3)
            lo.iloc[i] = v.iloc[i] <= hist.quantile(1 / 3)
    return hi, lo


def need_years(x: pd.DataFrame) -> float | None:
    r = x.R.dropna()
    if len(r) < 6 or r.mean() == 0:
        return None
    q_need = (1.96 * r.std() / abs(r.mean())) ** 2          # 독립 분기 수(대략)
    return round(max(0.0, (q_need - len(r) / 3) / 4), 1)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    v2.CELLS.clear()
    v2.DIFFS.clear()
    K = v2.kr_panels(cal)
    FO = K["FO"][H]
    relFO = v2.rel(FO)
    k2 = load_bars(LONG_HISTORY, "069500")
    k2 = k2[k2.open > 0].reindex(cal)
    kospi = ((k2.close.shift(-(H - 1)) / k2.open - 1) * 100 - COST)
    outs = {"KODEX 200": kospi, "성장 − 가치": FO[GROWTH].mean(1) - FO[VALUE].mean(1),
            "금융 − 다른 테마": relFO["금융(은행 · 보험)"], "수출 − 내수": FO[EXPORT].mean(1) - FO[DOMESTIC].mean(1),
            "에너지화학 − 다른 테마": relFO["에너지화학"], "운송 − 다른 테마": relFO["운송"],
            "경기민감 − 방어": FO[CYCL].mean(1) - FO[DEF].mean(1)}
    s = pd.Series(range(len(cal)), index=cal)
    me = s.groupby(cal.to_period("M")).max()
    months = pd.DatetimeIndex([cal[i] for i in me.to_numpy() if i + H < len(cal)])
    months_all = pd.DatetimeIndex([cal[i] for i in me.to_numpy()])
    feat_months = months_all[months_all >= pd.Timestamp("2015-07-01")]
    entry = {t: cal[cal.get_loc(t) + 1] for t in months}
    M = macro(cal)
    F = {"US_10Y": feature(M["US_10Y"], "diff"), "10Y-2Y": feature(M["INVERT_10Y2Y"], "diff"), "10Y-3M": feature(M["INVERT_10Y3M"], "diff"),
         "DXY": feature(M["DXY"], "pct"), "USDKRW": feature(M["USDKRW"], "pct"), "WTI": feature(M["WTI"], "pct"),
         "구리 ÷ 금": feature(M["CU_AU"], "pct"), "HYG ÷ IEF": feature(M["HYG_IEF"], "pct"),
         "VIX 63일 평균 수준": M["VIX"].rolling(63, min_periods=50).mean()}
    L = {"US_10Y 5년 백분위": level_pct(M["US_10Y"]), "10Y-2Y 5년 백분위": level_pct(M["INVERT_10Y2Y"])}
    spec = [("9.293 Q1", ["US_10Y"], ["US_10Y 5년 백분위"], ["KODEX 200", "성장 − 가치"]),
            ("9.294 Q2", ["10Y-2Y", "10Y-3M"], ["10Y-2Y 5년 백분위"], ["KODEX 200", "금융 − 다른 테마"]),
            ("9.295 Q3", ["DXY", "USDKRW"], [], ["KODEX 200", "수출 − 내수"]),
            ("9.296 Q4", ["WTI"], [], ["에너지화학 − 다른 테마", "운송 − 다른 테마", "KODEX 200"]),
            ("9.297 Q5", ["구리 ÷ 금"], [], ["경기민감 − 방어", "KODEX 200"]),
            ("9.298 Q6", ["HYG ÷ IEF", "VIX 63일 평균 수준"], [], ["KODEX 200"])]
    res = {}
    base = {o: pd.Series([outs[o].get(entry[t]) for t in months], index=months).loc[START:].dropna() for o in outs}

    allm = [t for t in months if t >= START]

    def frame(ds, o):
        return pd.DataFrame({"code": o, "entry_date": ds, "R": [outs[o].get(entry[t]) for t in ds],
                             "reg": [reg.get(t) for t in ds]}).dropna(subset=["R"])

    def diff_p(a, b) -> float | None:
        x = pd.concat([a.assign(hi=True), b.assign(hi=False)])
        x = x[x.entry_date >= v2.SPLIT]
        if x.hi.sum() < 5 or (~x.hi).sum() < 5:
            return None
        blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
        agg = np.array([(y.loc[y.hi, "R"].sum(), y.hi.sum(), y.loc[~y.hi, "R"].sum(), (~y.hi).sum()) for _, y in x.assign(b=blk).groupby("b")], float)
        s = agg[v2.RNG.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
        with np.errstate(all="ignore"):
            m = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
        m = m[~np.isnan(m)]
        return float(max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1 / vb.N_BOOT))

    def run(qn, sigs, o):
        """판정 = 신호 달 − 나머지 달(judge_diff, 요청 설계 "상 · 하위 1/3 vs 나머지"). 신호 달 20개 미만 또는 최근 10개 미만 = 판단 불가."""
        for sn, mask in sigs.items():
            d = [t for t in allm if bool(mask.get(t, False))]
            a, b = frame(d, o), frame([t for t in allm if t not in set(d)], o)
            key = f"{qn} {sn} → {o}"
            nr = int((a.entry_date >= v2.SPLIT).sum())
            c = {"칸": key, "n": int(len(a)), "n 최근": nr, "신호 평균": round(float(a.R.mean()), 3) if len(a) else None,
                 "나머지 평균": round(float(b.R.mean()), 3), "신호 승률": round(float((a.R > 0).mean()), 3) if len(a) else None,
                 "나머지 승률": round(float((b.R > 0).mean()), 3), "유효 표본(분기)": round(len(a) / 3, 1), "us": False}
            if len(a) < 20 or nr < 10:
                per_year = nr / ((cal[-1] - v2.SPLIT).days / 365.25)
                c.update({"판정": "판단 불가", "반대 방향 판정": "판단 불가", "p": None,
                          "판정 가능까지(해, 최근 10개 · 전체 20개 기준)": round(max((10 - nr) / per_year if per_year else np.inf,
                                                                          (20 - len(a)) / (len(a) / ((cal[-1] - START).days / 365.25)) if len(a) else np.inf, 0), 1)})
            else:
                j, jo = judge_diff(a[["code", "entry_date", "R"]], b[["code", "entry_date", "R"]], v2.RNG), judge_diff(
                    b[["code", "entry_date", "R"]], a[["code", "entry_date", "R"]], v2.RNG)
                c.update({"차이 앞": j["앞"], "차이 최근1": j["최근1"], "차이 최근2": j["최근2"], "차이 최근": j["최근"], "최근 CI": j["최근 CI"],
                          "상위1% 뺀": j["상위1% 뺀 최근"], "상위1주 뺀": j["상위1주 뺀 최근"], "판정": j["판정"], "반대 방향 판정": jo["판정"],
                          "p": diff_p(a, b), "CI 0 넘는 데 더 필요한 해(대략)": need_years(a.assign(R=a.R - b.R.mean()))})
            if o == "KODEX 200":
                c["장세"] = {rg: (int((a.reg == rg).sum()), round(float(a[a.reg == rg].R.mean()), 2) if (a.reg == rg).any() else None,
                                round(float(b[b.reg == rg].R.mean()), 2) if (b.reg == rg).any() else None) for rg in ("상승장", "횡보·전환", "하락장")}
            v2.CELLS.append(c)
            res.setdefault(qn, {})[key] = c

    for qn, feats, levels, os_ in spec:
        for fn in feats:
            hi, lo = terciles(F[fn], feat_months)
            fv = F[fn].reindex(months)
            if fn == "VIX 63일 평균 수준":
                sigs = {f"{fn} 상위 1/3": hi, f"{fn} 하위 1/3": lo}
            else:
                sigs = {f"{fn} 분기 변화 상위 1/3": hi, f"{fn} 분기 변화 하위 1/3": lo, f"{fn} 분기 변화 +": fv > 0, f"{fn} 분기 변화 −": fv < 0}
            for o in os_:
                run(qn, sigs, o)
        for ln in levels:
            p = L[ln].reindex(months)
            for o in os_:
                run(qn, {f"{ln} 상위 1/3": p >= 2 / 3, f"{ln} 하위 1/3": p <= 1 / 3}, o)
        if qn == "9.294 Q2":
            sp = M["INVERT_10Y2Y"]
            mn = sp.reindex(months_all)
            res_m = pd.Series([bool(mn.get(t, np.nan) > 0 and (mn.loc[:t].iloc[-13:-1] < 0).any()) for t in months], index=months)
            for o in os_:
                run(qn, {"10Y-2Y 역전 해소 뒤 12개월": res_m}, o)
    qs = v2.bh([c["p"] for c in v2.CELLS])
    GOOD = ("검증됨", "최근경향")
    for c, q in zip(v2.CELLS, qs):
        c["q"] = q
        c["살아남음"] = bool(q is not None and q <= 0.10 and (c["판정"] in GOOD or c["반대 방향 판정"] in GOOD))
    pd.DataFrame(v2.CELLS).to_csv(results_dir() / "hub_quarter_cells.csv", index=False, encoding="utf-8-sig")
    res["살아남은 칸"] = [c for c in v2.CELLS if c["살아남음"]]
    (results_dir() / "hub_quarter.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(v2.CELLS), "살아남음", sum(c["살아남음"] for c in v2.CELLS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
