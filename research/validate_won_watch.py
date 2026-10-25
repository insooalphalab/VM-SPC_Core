"""9.340 허브 "외국인 시선" 6단계 감시 조건(원화 고유 몫 급약세 전환) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_won_watch.py   → results/won_watch.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
START, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2015-12-31")
HW = {1: 5, 4: 20, 13: 65}
BLK = {1: 21, 4: 21, 13: 63}


def r3(x):
    return round(float(x), 3) if x is not None and np.isfinite(x) else None


def dedupe(flag: pd.Series, gap=4) -> pd.Series:
    out, last = pd.Series(False, index=flag.index), -99
    for i, f in enumerate(flag.to_numpy()):
        if f and i - last > gap:
            out.iloc[i], last = True, i
        if f:
            last = max(last, i) if out.iloc[i] else last
    return out


def jd(ev: pd.Series, y: pd.Series, H, rng) -> dict:
    ok = y.notna() & ev.notna()
    a, b = y[ok & ev], y[ok & ~ev]
    ar, br = a[a.index >= m.SPLIT], b[b.index >= m.SPLIT]
    out = {"사건 주 앞 · 최근 · 2006 – 2015": [int(((a.index >= START) & (a.index < m.SPLIT)).sum()), len(ar), int((a.index <= OLD1).sum())],
           "앞 사건 − 나머지(서술)": r3(a[(a.index >= START) & (a.index < m.SPLIT)].mean() - b[(b.index >= START) & (b.index < m.SPLIT)].mean()),
           "2006 – 2015 사건 − 나머지(서술)": r3(a[a.index <= OLD1].mean() - b[b.index <= OLD1].mean()) if (a.index <= OLD1).any() else None,
           "최근 사건 − 나머지": r3(ar.mean() - br.mean()) if len(ar) else None}
    if len(ar) < 6:
        return {**out, "판정(사건이 나쁨 = 조심)": "판단 불가(표본)", "판정(사건이 좋음)": "판단 불가(표본)", "p": None}
    A = pd.DataFrame({"code": "K", "entry_date": ar.index, "R": ar.to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": br.index, "R": br.to_numpy()})
    vb.BLOCK = BLK[H]
    jw, jg = judge_diff(B, A, rng), judge_diff(A, B, rng)
    return {**out, "최근 CI(나머지 − 사건)": jw["최근 CI"], "최근1/최근2(나머지 − 사건)": [jw["최근1"], jw["최근2"]],
            "판정(사건이 나쁨 = 조심)": jw["판정"], "판정(사건이 좋음)": jg["판정"], "p": diff_p(A, B, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    krw, dxy = df["y_krw"].dropna(), df["y_dxy"].dropna()
    wk = pd.DataFrame({"k": np.log(krw), "d": np.log(dxy)}).dropna().resample("W-FRI").last().dropna()
    dw = wk.diff().dropna()
    beta, own, sd = pd.Series(np.nan, index=dw.index), pd.Series(np.nan, index=dw.index), pd.Series(np.nan, index=dw.index)
    for i in range(len(dw)):
        w = dw.iloc[max(0, i - 104):i]
        if len(w) > 52:
            b = float(np.polyfit(w.d, w.k, 1)[0])
            beta.iloc[i] = b
            own.iloc[i] = -(dw.k.iloc[i] - b * dw.d.iloc[i]) * 100
    for i in range(len(dw)):
        prev = own.iloc[max(0, i - 104):i].dropna()
        if len(prev) > 52:
            sd.iloc[i] = prev.std()
    kodex = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    c = kodex.to_numpy(float)
    pos = kodex.index.searchsorted(own.index, side="right") - 1
    Y = {h: pd.Series([(c[p + n] / c[p] - 1) * 100 if p >= 0 and p + n < len(c) else np.nan for p in pos], index=own.index) for h, n in HW.items()}
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "foreign_amt"], dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    f = (inv.foreign_amt.astype(float) * 1e6 / krw.reindex(inv.index, method="ffill")).dropna()
    f20 = f.rolling(20).sum()
    rk = f20.rolling(756).apply(lambda w: (w <= w[-1]).mean(), raw=True).dropna()
    j = rk.index.searchsorted(own.index, side="right") - 1
    rkw = pd.Series(np.where(j >= 0, rk.to_numpy()[np.maximum(j, 0)], np.nan), index=own.index).where(own.index >= rk.index.min())
    heavy = (rkw <= 0.20).where(rkw.notna())
    own13 = own.rolling(13).sum()
    gap = (heavy.astype(float) * (own13 > 0)).where(heavy.notna())
    valid = sd.notna() & own.notna()
    cells, desc = [], {}

    def trig(th, sign=-1):
        return dedupe(((own * sign) >= th * sd) & valid)

    T15 = trig(1.5)
    defs = {"① 발동(−1.5σ)": T15,
            "② 발동 ∧ 외국인 대량 매도": dedupe(((-own) >= 1.5 * sd) & valid & (heavy > 0.5)).where(heavy.notna()).fillna(False).astype(bool),
            "② 발동 ∧ 직전 주 괴리": dedupe(((-own) >= 1.5 * sd) & valid & (gap.shift(1) > 0.5)).where(gap.shift(1).notna()).fillna(False).astype(bool),
            "③ 원화 고유 급강세(+1.5σ)": trig(1.5, +1),
            "③ 발동 없는 외국인 대량 매도 시작": dedupe((heavy > 0.5) & ~(((-own) >= 1.5 * sd) & valid) & ~(heavy.shift(1) > 0.5)).where(heavy.notna()).fillna(False).astype(bool)}
    for nm, ev in defs.items():
        base_ok = valid & (heavy.notna() if nm.startswith(("②", "③ 발동 없는")) else valid)
        for h in (1, 4, 13):
            y = Y[h].where(base_ok)
            cells.append({"칸": f"{nm} · {h}주", **jd(ev, y, h, rng)})
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        c_["살아남음(조심)"] = bool(c_.get("판정(사건이 나쁨 = 조심)") in ("검증됨", "최근경향", "약함") and c_.get("q") is not None and c_["q"] <= 0.10)
    for th in (1.0, 1.5, 2.0):
        ev = trig(th)
        evh = dedupe(((-own) >= th * sd) & valid & (heavy > 0.5)).fillna(False).astype(bool)
        desc[f"문턱 {th}σ"] = {"발동 사건 수(2016 – 앞 · 최근 · 2006 – 2015)": [int((ev & (ev.index >= START) & (ev.index < m.SPLIT)).sum()), int((ev & (ev.index >= m.SPLIT)).sum()), int((ev & (ev.index <= OLD1)).sum())],
                                "발동 − 나머지 4 · 13주(2016 – 전체)": [r3(Y[h][ev & (ev.index >= START)].mean() - Y[h][~ev & valid & (ev.index >= START)].mean()) for h in (4, 13)],
                                "발동 ∧ 대량 매도 사건 수 · 13주 차이(2016 – )": [int((evh & (evh.index >= START)).sum()),
                                                                     r3(Y[13][evh & (evh.index >= START)].mean() - Y[13][~evh & valid & (evh.index >= START)].mean())]}
    res = {"칸": cells, "④ 문턱(서술)": desc, "우연 기대": {"칸(p 있는)": len(fam), "기대": round(len(fam) * 0.05, 2), "실제 p < 0.05": int(sum(1 for c_ in fam if c_["p"] < 0.05)),
                                                   "살아남음(조심)": int(sum(c_["살아남음(조심)"] for c_ in cells))},
           "원화 고유 몫 주간 표준편차 최근": r3(sd.iloc[-1]), "β 최근": r3(beta.iloc[-1])}
    (results_dir() / "won_watch.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for c_ in cells:
        print(c_["칸"], c_["사건 주 앞 · 최근 · 2006 – 2015"], "앞", c_["앞 사건 − 나머지(서술)"], "old", c_["2006 – 2015 사건 − 나머지(서술)"], "최근", c_["최근 사건 − 나머지"],
              c_.get("최근 CI(나머지 − 사건)"), c_.get("최근1/최근2(나머지 − 사건)"), c_["판정(사건이 나쁨 = 조심)"], "/", c_["판정(사건이 좋음)"], c_.get("q") and round(c_["q"], 3))
    print(json.dumps({"④": desc, "우연": res["우연 기대"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
