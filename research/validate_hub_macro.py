"""9.290 – 9.292 매크로 · 미국장 연결 예시 가설(VM-Hub 요청 5) — docs/검증/05_장세.md 사전 등록 그대로.

  M1 미국 섹터 ±1σ 날의 종가 위치(CLV) → 국내 연관 테마(갭 · 시가→종가 · 3일, 다른 테마 대비)
  M2 원/달러 20일 변화(직전 750일 분위 상 · 하위 20%, ±2 · 3%) → 수출 − 내수 테마 5 · 20일, SPY 방향 조건
  M3 VIX 레벨 · 20일 백분위 레짐 → 9.286 주 칸 크기

  python research/validate_hub_macro.py   → results/hub_macro.json · hub_macro_cells.csv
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

import validate_hub_themes2 as v2
from validate_compression_regime import regime
from validate_hub_themes import GLOBAL, HUB
from v2_config import data_dir, results_dir

from us_themes import KR_LINK   # noqa: E402

START = pd.Timestamp("2016-01-01")
EXPORT = ["반도체", "반도체 소부장", "자동차", "조선", "2차전지"]
DOMESTIC = ["금융(은행 · 보험)", "필수소비재", "건설", "인터넷", "엔터"]


def etf_ohlc() -> dict[str, pd.DataFrame]:
    wl = json.loads((GLOBAL / "basket_watchlist.json").read_text(encoding="utf-8"))
    out = {}
    for th, t in wl["themes"].items():
        if th in KR_LINK:
            x = pd.read_csv(GLOBAL / "data" / t["basket_name"] / f"{t['target']['code']}.csv", dtype={"date": str})
            x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
            out[th] = x.drop_duplicates("date").set_index("date").sort_index()
    return out


def m1(K, cal) -> dict:
    roc, rgap, rfo3 = v2.rel(K["oc"]), v2.rel(K["gap"]), v2.rel(K["FO"][3])
    rows = []
    for th, b in etf_ohlc().items():
        r = b.close.pct_change()
        z = r / r.rolling(60).std().shift(1)
        rng_ = (b.high - b.low).replace(0, np.nan)
        clv = (b.close - b.low) / rng_
        for D in z.index[z.abs() >= 1]:
            k = cal.searchsorted(D, side="right")
            if k < len(cal) and pd.notna(clv[D]):
                rows.append({"theme": KR_LINK[th], "D": D, "entry_date": cal[k], "dir": int(np.sign(z[D])), "clv": clv[D]})
    ev = pd.DataFrame(rows)
    g = ev.groupby(["theme", "entry_date"], as_index=False).agg(dir=("dir", lambda s: s.iloc[0] if s.nunique() == 1 else 0), clv=("clv", "mean"))
    ev = g[(g.dir != 0) & (g.entry_date >= START)].copy()
    ev["code"] = ev.theme
    for nm, df in (("gap", rgap), ("oc", roc), ("fo3", rfo3)):
        ev[nm] = v2.pick(df, ev.entry_date, ev.theme)
    res = {}
    lab = {"gap": "갭", "oc": "시가→종가", "fo3": "K 시가→3일"}
    for dn, dv in (("급등", 1), ("급락", -1)):
        e = ev[ev.dir == dv]
        weak = e[e.clv <= 0.25] if dv > 0 else e[e.clv >= 0.75]          # 밀려 마감 / 저가에서 반등 마감
        strong = e[e.clv >= 0.75] if dv > 0 else e[e.clv <= 0.25]        # 고가 근처 / 저가 근처 마감
        for m in ("gap", "oc", "fo3"):
            ww, ss = weak.assign(R=weak.dir * weak[m]), strong.assign(R=strong.dir * strong[m])
            meas = {"gap": rgap, "oc": roc, "fo3": rfo3}[m]
            bb = lambda z: v2.base_rate(meas, z.dir.to_numpy(), z.entry_date.min(), z.entry_date.max()) if len(z) else None
            wn = "밀려 마감(CLV ≤ 0.25)" if dv > 0 else "반등 마감(CLV ≥ 0.75)"
            sn = "고가 근처(CLV ≥ 0.75)" if dv > 0 else "저가 근처(CLV ≤ 0.25)"
            res[f"M1 {dn} · {wn} · {lab[m]}"] = v2.cell(f"M1 {dn} · {wn} · {lab[m]}", ww, False, bb(ww))
            res[f"M1 {dn} · {sn} · {lab[m]}"] = v2.cell(f"M1 {dn} · {sn} · {lab[m]}", ss, False, bb(ss))
            v2.diff(f"M1 {dn} · {sn} − {wn} · {lab[m]}", ss, ww)
    print("M1", {k: (v["n"], v.get("R 앞"), v.get("R 최근"), v["판정"], v["반대 방향 판정"]) for k, v in res.items()}, flush=True)
    return res


def m2(K, cal) -> dict:
    fx = pd.read_csv(data_dir() / "_market" / "usdkrw_yahoo.csv", parse_dates=["Date"]).set_index("Date")["Close"]
    fx = fx[fx > 0].sort_index().reindex(cal, method="pad")
    ch = (fx / fx.shift(20) - 1) * 100
    hi = ch.rolling(750, min_periods=250).quantile(0.8)
    lo = ch.rolling(750, min_periods=250).quantile(0.2)
    spy = pd.read_csv(GLOBAL / "data" / "us_sp500" / "SPY.csv", dtype={"date": str})
    spy["date"] = pd.to_datetime(spy["date"], format="%Y%m%d")
    spy = spy.drop_duplicates("date").set_index("date").sort_index().close
    s20 = (spy / spy.shift(20) - 1).reindex(cal, method="pad")
    res = {}
    for h in (5, 20):
        FO = K["FO"][h]
        spread = FO[EXPORT].mean(1) - FO[DOMESTIC].mean(1)                # 진입일 시가 → h일 뒤 종가
        nxt = pd.Series(spread.shift(-1).to_numpy(), index=cal)              # 신호일 t → t+1 시가 진입
        allv = nxt.loc[START:].dropna()
        sigs = {"원화 약세(20일 변화 상위 20%)": ch >= hi, "원화 강세(하위 20%)": ch <= lo,
                "원화 약세 +2%": ch >= 2, "원화 강세 −2%": ch <= -2, "원화 약세 +3%": ch >= 3, "원화 강세 −3%": ch <= -3}
        for sn, up_ in (("미국 상승", s20 > 0), ("미국 하락", s20 <= 0)):
            sigs[f"원화 약세(상위 20%) · {sn}"] = (ch >= hi) & up_
            sigs[f"원화 강세(하위 20%) · {sn}"] = (ch <= lo) & up_
        for nm, m in sigs.items():
            d = m[m.fillna(False)].index
            d = d[d >= START]
            x = pd.DataFrame({"code": "spread", "entry_date": d, "R": nxt.reindex(d).to_numpy()})
            key = f"M2 {nm} → 수출 − 내수 {h}일"
            res[key] = v2.cell(key, x, False, float((allv > 0).mean()))
            res[key]["평소 평균"] = round(float(allv.mean()), 3)
    print("M2", {k: (v["n"], v.get("R 앞"), v.get("R 최근"), v["판정"], v["반대 방향 판정"]) for k, v in res.items()}, flush=True)
    return res


def m3(K, cal) -> dict:
    US = v2.us_sectors()
    ev = v2.us_events(US, cal, "1.5σ")
    ev = ev[ev.entry_date >= START].copy()
    ev["R"] = ev.dir * v2.pick(v2.rel(K["oc"]), ev.entry_date, ev.theme)
    ev["gapR"] = ev.dir * v2.pick(v2.rel(K["gap"]), ev.entry_date, ev.theme)
    m = pd.read_csv(HUB / "4_macro" / "data" / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    vix = m["VIX"].dropna()
    pct = vix.rolling(20).apply(lambda a: (a <= a[-1]).mean(), raw=True)
    ev["vix"] = vix.reindex(pd.DatetimeIndex(ev.D), method="pad").to_numpy()
    ev["pct"] = pct.reindex(pd.DatetimeIndex(ev.D), method="pad").to_numpy()
    res = {}
    groups = {"VIX < 15": ev.vix < 15, "VIX 15 – 25": (ev.vix >= 15) & (ev.vix <= 25), "VIX > 25": ev.vix > 25,
              "VIX 20일 백분위 하위 1/3": ev.pct <= 1 / 3, "VIX 20일 백분위 중간": (ev.pct > 1 / 3) & (ev.pct <= 2 / 3),
              "VIX 20일 백분위 상위 1/3": ev.pct > 2 / 3}
    roc = v2.rel(K["oc"])
    for nm, mk in groups.items():
        a, b = ev[mk.to_numpy()], ev[~mk.to_numpy()]
        key = f"M3 {nm} · 9.286 주 칸"
        res[key] = v2.cell(key, a, False, v2.base_rate(roc, a.dir.to_numpy(), a.entry_date.min(), a.entry_date.max()) if len(a) else None)
        res[key]["갭 같은 방향 비율"] = round(float((a.gapR > 0).mean()), 3) if len(a) else None
        v2.diff(f"M3 {nm} − 나머지", a, b)
    print("M3", {k: (v["n"], v.get("R 앞"), v.get("R 최근"), v["판정"], v.get("갭 같은 방향 비율")) for k, v in res.items()}, flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    v2.CELLS.clear()
    v2.DIFFS.clear()
    K = v2.kr_panels(cal)
    r1, r2, r3 = m1(K, cal), m2(K, cal), m3(K, cal)
    qs = v2.bh([c["p"] for c in v2.CELLS])
    GOOD = ("검증됨", "최근경향")
    for c, q in zip(v2.CELLS, qs):
        c["q"] = q
        c["살아남음"] = bool(q is not None and q <= 0.10 and (c["판정"] in GOOD or c["반대 방향 판정"] in GOOD))
    pd.DataFrame(v2.CELLS).to_csv(results_dir() / "hub_macro_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(v2.DIFFS).to_csv(results_dir() / "hub_macro_diffs.csv", index=False, encoding="utf-8-sig")
    res = {"9.290 M1": r1, "9.291 M2": r2, "9.292 M3": r3, "차이": v2.DIFFS, "살아남은 칸": [c for c in v2.CELLS if c["살아남음"]]}
    (results_dir() / "hub_macro.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(v2.CELLS), "살아남음", sum(c["살아남음"] for c in v2.CELLS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
