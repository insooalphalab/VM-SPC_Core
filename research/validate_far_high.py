"""9.360 상승장에서 52주 고가와 먼 종목 피하기(허브 탐색 A5 재확인) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_far_high.py P0            # 표본 P0 · P1 · P2, in = 정리매매 포함 · ex = 제외
  python research/validate_far_high.py P1 in
  python research/validate_far_high.py report        # → results/far_high.json · far_high_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_delisted as vd
import validate_fail_doe_market as m
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_delisted_flow import jcell
from validate_flow_scan import codes as flow_codes
from validate_flow_scan2 import CTRL, basket_codes, fm_series
from validate_hub_themes2 import bh
from validate_industry_action import sectors

HS, FIXED = (20, 60), (30, 40, 50, 60)


def stock_rows(S: vd.Src, code: str, days: pd.DatetimeIndex) -> pd.DataFrame | None:
    """한 종목의 주말(週末) 신호일 값과 이후 수익. 신호는 실제 거래일만, 수익은 멈추면 다음 거래 가격 · 끝나면 마지막 가격."""
    b = S.bars(200)(LONG_HISTORY, code)
    if b is None:
        return None
    dead = code in S.dead
    b = m.clean(b[~b.index.duplicated()])
    real = b[b.index <= S.last[code]] if dead else b
    x = real.reindex(vd.CAL)
    c, n = x.close, len(vd.CAL)
    traded = c.notna()
    held = c.ffill()                                            # 지표용: 멈춘 날은 직전 종가
    end = c.bfill().ffill().to_numpy(float)                      # 청산용: 멈춘 날은 다음 거래 가격
    adv = (c * x.volume).rolling(20, min_periods=15).mean()
    d = pd.DataFrame({"adv": adv, "far": held / x.high.rolling(250, min_periods=200).max() - 1, "hi52": held / x.high.rolling(252, min_periods=200).max() - 1,
                      "ma60": held / held.rolling(60).mean() - 1, "ma120": held / held.rolling(120).mean() - 1,
                      "rs": sum(w * (held / held.shift(k) - 1) for w, k in ((0.4, 63), (0.2, 126), (0.2, 189), (0.2, 252))),
                      "r5p": held / held.shift(5) - 1, "r20p": held / held.shift(20) - 1, "r60p": held / held.shift(60) - 1,
                      "vol20": held.pct_change().rolling(20).std()}, index=vd.CAL)
    o = x.open.to_numpy(float)
    for H in HS:
        r = np.full(n, np.nan)
        r[:n - H] = (end[H:] / np.r_[o[1:], np.nan][:n - H] - 1) * 100      # 다음 거래일에 거래가 없으면 NaN
        d[f"ret{H}"] = r
    ok = traded & traded.shift(-1, fill_value=False) & (adv >= 5e8) & (traded.rolling(250).sum() >= 200)
    if dead and S.sample == "P2":
        ok &= S.ok[code].reindex(vd.CAL).fillna(False).astype(bool)
    d = d[ok & vd.CAL.isin(days)]
    return d.assign(code=code, dead=dead).rename_axis("date").reset_index() if len(d) else None


def panel(S: vd.Src) -> pd.DataFrame:
    w = pd.Series(vd.CAL, index=vd.CAL).groupby(vd.CAL.to_period("W")).max()
    mo = pd.Series(vd.CAL, index=vd.CAL).groupby(vd.CAL.to_period("M")).max()
    days = pd.DatetimeIndex(sorted(set(w) | set(mo)))
    reg = regime()
    days = days[(days >= m.START) & (reg.reindex(days) == "상승장").to_numpy()]
    codes = S.codes(sorted(set(validation_codes()) | set(flow_codes())))
    P = pd.concat([d for d in (stock_rows(S, c, days) for c in codes) if d is not None], ignore_index=True).dropna(subset=["far"])
    P["wk"], P["mo"] = P.date.isin(set(w)), P.date.isin(set(mo))
    g = P.groupby("date")
    P["low10"] = (g.far.rank(pct=True) <= 0.10).astype(float)
    parts = [g[k].rank(pct=True) for k in ("ma60", "ma120", "hi52", "rs")]
    P["trend"] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
    P["weak"] = (P.trend <= 0.20).astype(float).where(P.trend.notna())
    P["weak20"] = (P.trend.groupby(P.date).rank(pct=True) <= 0.20).astype(float).where(P.trend.notna())
    P["ladv"] = np.log(P.adv)
    for k in CTRL + ["trend"]:
        P[f"q_{k}"] = P.groupby("date")[k].rank(pct=True) - 0.5
    for H in HS:
        P[f"x{H}"] = P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")
    sec, info, bsk = sectors(), S.info.set_index("code").mket_id_cd, basket_codes()
    P["ind"] = P.code.map(lambda c: ("kospi" if info[c] == "STK" else "kosdaq") if c in S.dead else sec.get(c, "기타:").split(":")[0])
    P["basket"] = P.code.isin(bsk)
    return P


def gap(P: pd.DataFrame, on: pd.Series, base: pd.Series, H: int, least: int = 5) -> pd.Series:
    """신호 평균 − 대상 평균(같은 날), 신호 least 종목 이상인 날만."""
    y = P[f"ret{H}"]
    a, b = y[on & base].groupby(P.date).agg(["mean", "size"]), y[base].groupby(P.date).mean()
    a = a[y[on & base].groupby(P.date).count() >= least]
    return (a["mean"] - b).dropna()


def cells(P: pd.DataFrame) -> dict:
    W = P[P.wk]
    low, weak, not_weak, every = W.low10 == 1, W.weak == 1, W.weak == 0, pd.Series(True, index=W.index)
    J = lambda s: jcell(s, 63, -1)
    size = lambda on: round(float(on.groupby(W.date).sum().mean()), 1)
    out = {}
    for H in HS:
        out[f"1 하위 10% {H}일"] = {**J(gap(W, low, every, H)), "한 주 종목": size(low)}
    for nm, base in (("3 약세 아닌 종목 안 하위 10%", not_weak), ("5 약세 종목 안 하위 10%", weak)):
        for H in HS:
            out[f"{nm} {H}일"] = {**J(gap(W, low, base, H)), "한 주 종목": size(low & base)}
    for H in HS:
        out[f"7 통제 후 계수 {H}일"] = J(fm_series(W, every, W.low10, H, True))
    for x in FIXED:
        on = W.far <= -x / 100
        for H in HS:
            out[f"9 고가 대비 −{x}% 이하 {H}일"] = {**J(gap(W, on, every, H)), "한 주 종목": size(on), "비율": round(float(on.groupby(W.date).mean().mean()), 3)}
    return out


def mm(z: pd.Series) -> list:
    return [round(float(z[z.index < m.SPLIT].mean()), 2), round(float(z[z.index >= m.SPLIT].mean()), 2)]


def extras(P: pd.DataFrame) -> dict:
    W, M = P[P.wk], P[P.mo]
    low, every = W.low10 == 1, pd.Series(True, index=W.index)
    J = lambda s: {k: v for k, v in jcell(s, 63, -1).items() if k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "달 수")}
    out = {"상승장 주 수": int(W.date.nunique()), "한 주 대상 · 신호 종목": [round(len(W) / W.date.nunique()), round(float(low.sum() / W.date.nunique()), 1)],
           "신호 중 폐지 종목 비율 앞/최근": mm(W[low].groupby("date").dead.mean()),
           "겹침": {"하위 10% 중 약세(평균 ≤ 0.20)": round(float((W.weak[low] == 1).mean()), 3), "약세 중 하위 10%": round(float(W.low10[W.weak == 1].mean()), 3),
                  "하위 10% 중 추세 순위 하위 20%": round(float((W.weak20[low] == 1).mean()), 3), "약세 비율": round(float((W.weak == 1).mean()), 3)},
           "하위 10% 경계(고가 대비) 25 · 50 · 75%": [round(float(v), 3) for v in W[low].groupby("date").far.max().quantile([0.25, 0.5, 0.75])]}
    alive = ~W.dead
    for H in HS:
        out[f"약세(평균 ≤ 0.20) 자체 {H}일"] = J(gap(W, W.weak == 1, every, H))
        CTRL.append("trend")
        out[f"통제 + 추세 강도 계수 {H}일"] = J(fm_series(W, every, W.low10, H, True))
        CTRL.remove("trend")
        out[f"P1 순위 · 폐지 종목 뺌 {H}일"] = J(gap(W, low, alive, H))
        z = gap(M, M.low10 == 1, pd.Series(True, index=M.index), H)
        out[f"월 1회 {H}일"] = {"앞/최근": mm(z), "달 수 앞/최근": [int((z.index < m.SPLIT).sum()), int((z.index >= m.SPLIT).sum())], **J(z)}
        s, step = gap(W, low, every, H), {20: 4, 60: 12}[H]
        k = pd.Series(vd.CAL.searchsorted(s.index) // 5, index=s.index)
        z = [mm(s[k % step == i]) for i in range(step)]
        out[f"겹치지 않게 {H}일 앞/최근 평균 · 음수인 시작 주"] = [np.nanmean(z, axis=0).round(2).tolist(), [int(sum(a[j] < 0 for a in z)) for j in (0, 1)], step]
        out[f"바스켓 안 {H}일"] = J(gap(W, low, W.basket, H, 3))
        y = s.groupby(s.index.year).agg(["mean", "size"])
        out[f"해마다 {H}일(값, 주)"] = {int(i): [round(float(r["mean"]), 2), int(r["size"])] for i, r in y.iterrows()}
        kx = load_bars(LONG_HISTORY, "069500")
        kr = pd.Series((kx.close.shift(-H) / kx.open.shift(-1) - 1) * 100)
        a = W[low].groupby("date")[f"ret{H}"].mean()
        out[f"절대 {H}일 앞/최근"] = {"신호": mm(a), "대상 전체": mm(W.groupby("date")[f"ret{H}"].mean()), "KODEX 200": mm(kr.reindex(a.dropna().index)),
                                 "오른 종목 비율 신호 · 전체": [round(float((W[f"ret{H}"][w].dropna() > 0).mean()), 3) for w in (low, every)]}
    return out


def run(sample: str, mode: str) -> None:
    P = panel(vd.Src(sample, mode))
    P.to_pickle(vd.PARTS / f"far_{sample}_{mode}.pkl")
    out = {"칸": cells(P), "보조": extras(P)}
    (vd.PARTS / f"far_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in out.items():
        print("==", k)
        for a, b in v.items():
            print("  ", a, b)


def report() -> None:
    res, rows = {}, []
    for key in ("P0_in", "P1_in", "P1_ex", "P2_in", "P2_ex"):
        r = json.loads((vd.PARTS / f"far_{key}.json").read_text(encoding="utf-8"))
        for (c, v), q in zip(r["칸"].items(), bh([v["p"] for v in r["칸"].values()])):
            v["q"] = q
            rows.append({"칸": c, "표본": key, **{k: v.get(k) for k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "q", "한 주 종목", "비율")}})
        res[key] = r
    d = pd.DataFrame(rows).sort_values("칸", kind="stable")
    d.to_csv(results_dir() / "far_high_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "far_high.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
