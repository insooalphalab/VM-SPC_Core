"""9.336 허브 매크로 흐름 부담 — 수준만 vs 방향 · 수준 × 방향 · 전환 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_burden_dynamics.py   → results/burden_dynamics.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
_sys.path.insert(0, str(HUB))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import checklist as ck
import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

START = pd.Timestamp("2016-01-01")
HZ = {6: 126, 12: 252}


def spear(a, b) -> float:
    z = pd.DataFrame({"a": a, "b": b}).dropna()
    return round(float(z.a.rank().corr(z.b.rank())), 3) if len(z) >= 20 else None


def jd(good: pd.Series, bad: pd.Series, H: int, rng) -> dict:
    good, bad = good.dropna(), bad.dropna()
    g, b = good[good.index >= m.SPLIT], bad[bad.index >= m.SPLIT]
    out = {"최근 달 수(좋음 기대 · 나쁨 기대)": [len(g), len(b)], "앞 차이(서술)": round(float(good[good.index < m.SPLIT].mean() - bad[bad.index < m.SPLIT].mean()), 3)
           if len(good[good.index < m.SPLIT]) and len(bad[bad.index < m.SPLIT]) else None}
    if min(len(g), len(b)) < 6:
        return {**out, "판정": "판단 불가(표본)", "p": None}
    A = pd.DataFrame({"code": "K", "entry_date": g.index, "R": g.to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": b.index, "R": b.to_numpy()})
    vb.BLOCK = 126 if H == 6 else 252
    j = judge_diff(A, B, rng)
    return {**out, "최근 차이": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "상위1% 뺀 최근": j["상위1% 뺀 최근"],
            "판정": j["판정"], "p": diff_p(A, B, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    ms = pd.date_range("2006-01-01", k.index.max(), freq="ME")
    raw = pd.Series([ck.burden_at(df, t, lag=True) for t in ms], index=ms, dtype=float)
    print("burden done", int(raw.notna().sum()), raw.first_valid_index(), flush=True)
    c = k.to_numpy(float)
    pos = k.index.searchsorted(ms, side="right") - 1
    Y, DD = {}, {}
    for h, n in HZ.items():
        r, dd = np.full(len(ms), np.nan), np.full(len(ms), np.nan)
        for i, p in enumerate(pos):
            if p >= 0 and p + n < len(c):
                r[i] = (c[p + n] / c[p] - 1) * 100
                dd[i] = (c[p + 1:p + n + 1].min() / c[p] - 1) * 100
        Y[h], DD[h] = pd.Series(r, index=ms), pd.Series(dd, index=ms)
    j16 = ms >= START
    pre, rec, old = j16 & (ms < m.SPLIT), ms >= m.SPLIT, ms < START
    t1, t2 = raw[j16].quantile(1 / 3), raw[j16].quantile(2 / 3)
    lvl = pd.Series(np.where(raw <= t1, "낮음", np.where(raw >= t2, "높음", "중간")), index=ms).where(raw.notna())
    d3 = raw - raw.shift(3)
    dirn = pd.Series(np.where(d3 >= 3, "올라가는 중", np.where(d3 <= -3, "내려가는 중", "제자리")), index=ms).where(d3.notna())
    cells, desc = [], {}
    for H in (6, 12):
        y = Y[H]
        # 기준선
        cells.append({"칸": f"기준선 수준 낮음 − 높음 · {H}개월", "가설": "수준", **jd(y[lvl == "낮음"], y[lvl == "높음"], H, rng)})
        # ① 수준 나머지
        res = pd.Series(np.nan, index=ms)
        for per in (pre, rec, old):
            z = pd.DataFrame({"y": y, "l": lvl})[per]
            res[per] = (z.y - z.groupby("l").y.transform("mean")).to_numpy()
        cells.append({"칸": f"① 수준 나머지: 내려가는 중 − 올라가는 중 · {H}개월", "가설": "방향 더함", **jd(res[dirn == "내려가는 중"], res[dirn == "올라가는 중"], H, rng)})
        desc[f"① 나머지 ↔ Δ3 스피어만 · {H}개월(앞 · 최근 · 2006 – 2015)"] = [spear(res[pre], d3[pre]), spear(res[rec], d3[rec]), spear(res[old], d3[old])]
        # ② 수준 × 방향
        hi = lvl == "높음"
        cells.append({"칸": f"② 높음 · 그 밖 − 높음 · 올라가는 중 · {H}개월", "가설": "수준 × 방향", **jd(y[hi & (dirn != "올라가는 중") & dirn.notna()], y[hi & (dirn == "올라가는 중")], H, rng)})
        lo = lvl == "낮음"
        cells.append({"칸": f"② 낮음 · 내려가는 중 − 낮음 · 그 밖 · {H}개월", "가설": "수준 × 방향", **jd(y[lo & (dirn == "내려가는 중")], y[lo & (dirn != "내려가는 중") & dirn.notna()], H, rng)})
    # ③ 전환 — 문턱 고르기(앞, 12개월)
    trans = {}
    for thr in (2, 3, 5):
        up_ev = (d3 > thr) & (d3.shift(1) <= 0)
        dn_ev = (d3 < -thr) & (d3.shift(1) >= 0)
        upf = up_ev.astype(float).rolling(4, min_periods=1).max() > 0
        dnf = dn_ev.astype(float).rolling(4, min_periods=1).max() > 0
        y = Y[12]
        trans[thr] = {"오르기 시작 수 앞 · 최근 · 2006 – 2015": [int(up_ev[pre].sum()), int(up_ev[rec].sum()), int(up_ev[old].sum())],
                      "내리기 시작 수": [int(dn_ev[pre].sum()), int(dn_ev[rec].sum()), int(dn_ev[old].sum())],
                      "앞 12개월 (내리기 표시 − 오르기 표시)": round(float(y[pre & dnf].mean() - y[pre & upf].mean()), 3) if (pre & dnf).any() and (pre & upf).any() else None,
                      "_f": (upf, dnf)}
    best = max((t for t in trans if trans[t]["앞 12개월 (내리기 표시 − 오르기 표시)"] is not None), key=lambda t: trans[t]["앞 12개월 (내리기 표시 − 오르기 표시)"])
    upf, dnf = trans[best]["_f"]
    for H in (6, 12):
        y = Y[H]
        ok = y.notna() & raw.notna()
        cells.append({"칸": f"③ 전환(문턱 {best}) 나머지 − 오르기 시작 0 – 3개월 · {H}개월", "가설": "전환", **jd(y[ok & ~upf], y[ok & upf], H, rng)})
        cells.append({"칸": f"③ 전환(문턱 {best}) 내리기 시작 0 – 3개월 − 나머지 · {H}개월", "가설": "전환", **jd(y[ok & dnf], y[ok & ~dnf], H, rng)})
    for c_, q in zip(cells, bh([z.get("p") for z in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] in ("검증됨", "최근경향", "약함") and q is not None and q <= 0.10)
    for t in trans:
        trans[t].pop("_f")
    # ④ 방향 창 · 표 서술
    for w in (1, 3, 6):
        dw = raw - raw.shift(w)
        for H in (6, 12):
            res = Y[H] - pd.DataFrame({"y": Y[H], "l": lvl}).groupby("l").y.transform("mean")
            desc[f"④ Δ{w} ↔ 다음 {H}개월 스피어만(앞 · 최근 · 2006 – 2015) / 수준 나머지와"] = [[spear(dw[pre], Y[H][pre]), spear(dw[rec], Y[H][rec]), spear(dw[old], Y[H][old])],
                                                                                    [spear(dw[pre], res[pre]), spear(dw[rec], res[rec]), spear(dw[old], res[old])]]
    tab = {}
    for per, msk in (("2016 – ", j16), ("최근", rec), ("2006 – 2015", old)):
        z = pd.DataFrame({"l": lvl, "d": dirn, "y12": Y[12], "dd12": DD[12], "y6": Y[6]})[msk].dropna(subset=["l", "d"])
        tab[per] = {f"{a} · {b}": {"달": int(len(g)), "12개월%": round(float(g.y12.mean()), 1) if g.y12.notna().any() else None,
                                   "12개월 오른 비율": round(float((g.y12 > 0).mean()), 2) if g.y12.notna().any() else None,
                                   "12개월 낙폭%": round(float(g.dd12.mean()), 1) if g.dd12.notna().any() else None}
                    for (a, b), g in z.groupby(["l", "d"])}
    desc["수준 스피어만 6 · 12개월(앞 · 최근 · 2006 – 2015)"] = [[spear(raw[p], Y[h][p]) for p in (pre, rec, old)] for h in (6, 12)]
    res_ = {"원점수 계산 달": int(raw.notna().sum()), "수준 경계(2016 – 1/3 · 2/3)": [round(t1, 2), round(t2, 2)], "칸": cells, "전환 문턱 고르기(앞)": {"고른 문턱": best, **{str(k_): v for k_, v in trans.items()}},
            "서술": desc, "수준 × 방향 표": tab, "우연 기대": {"칸 수": len(cells), "BH 전 p < 0.05 기대": round(len(cells) * 0.05, 1),
                                                   "실제": int(sum(1 for z in cells if z.get("p") is not None and z["p"] < 0.05)), "살아남음": int(sum(z["살아남음"] for z in cells))}}
    (results_dir() / "burden_dynamics.json").write_text(json.dumps(res_, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res_, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
