"""9.265 주도 섹터 1위 바스켓 · 9.266 횡보 · 하락장 저변동성 바스켓 — docs/검증/05_장세.md · 08_새전략_후보.md 사전 등록 그대로.
(사전 등록의 파일명 validate_sector_leader_basket.py · validate_lowvol_defense.py 를 한 파일로 묶음)

  python research/validate_basket_alloc.py   → results/sector_leader_basket.json · results/lowvol_defense.json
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

import sector_map
from rejudge_top_rules import judge
from validate_compression_regime import regime
from validate_factor_shape import panel
from validate_fail_doe_market import SPLIT, START
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

COST = 0.003


def stats(r: pd.Series, per_year: float = 252) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {"n일": int(len(r))}
    eq = (1 + r).cumprod()
    yrs = len(r) / per_year
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return {"n일": int(len(r)), "연수익%": round(cagr * 100, 1), "낙폭%": round(mdd * 100, 1), "연수익÷낙폭": round(cagr / -mdd, 2) if mdd < 0 else None,
            "총수익%": round((eq.iloc[-1] - 1) * 100, 1)}


def weekly_judge(a: pd.Series, b: pd.Series, rng) -> dict:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    wk = d.groupby(d.index.to_period("W")).apply(lambda x: ((1 + x.a).prod() - (1 + x.b).prod()) * 100)
    f = pd.DataFrame({"code": "K", "entry_date": [p.start_time for p in wk.index], "sp": 1.0, "R": wk.values})
    j = judge(f, rng)
    j["주간 승률"] = round(float((wk > 0).mean()), 3)
    return j


def leader(rng, reg, P, kr) -> dict:
    C, V = P["close"], P["vol"]
    O = P["open"]
    idx = C.index
    R = C.pct_change()
    m = sector_map.load()
    groups = {}
    for c in C.columns:
        v = m.get(c)
        if v and v["basis"] == "ETF":
            groups.setdefault((v["key"], v["label"]), []).append(c)
    groups = {k: v for k, v in groups.items() if len(v) >= 5}
    S = pd.DataFrame({k[1]: R[v].mean(axis=1) for k, v in groups.items()})
    SI = (1 + S.fillna(0)).cumprod()
    amt = (C * V).rolling(20).mean()
    wk_first = pd.Series(idx, index=idx)
    wk_first = wk_first[wk_first >= START].groupby(wk_first[wk_first >= START].dt.to_period("W")).first()
    dec = set(wk_first.values)
    allsec = S.mean(axis=1)
    res = {"섹터 수": len(groups)}
    for L in (20, 60, 120):
        roc = SI / SI.shift(L) - 1
        for gated in (False, True):
            held, codes, switches, hold_weeks, cur_w = None, [], 0, [], 0
            daily = pd.Series(0.0, index=idx)
            pending = None
            for i in range(int(idx.searchsorted(START)), len(idx)):
                d = idx[i]
                if pending is not None:                                    # 전날 결정 → 오늘 시가 교체
                    old, new = codes, pending
                    r_old = (O.iloc[i][old] / C.iloc[i - 1][old] - 1).mean() if old else 0.0
                    r_new = (C.iloc[i][new] / O.iloc[i][new] - 1).mean() if new else 0.0
                    daily.iloc[i] = (1 + (r_old if r_old == r_old else 0)) * (1 + (r_new if r_new == r_new else 0)) - 1 - (COST if (old or new) else 0)
                    codes, pending = new, None
                elif codes:
                    v_ = R.iloc[i][codes].mean()
                    daily.iloc[i] = v_ if v_ == v_ else 0.0
                if d in dec:
                    cur_w += 1
                    rk = roc.loc[d].rank(ascending=False)
                    want_cash = gated and reg.get(d) != "상승장"
                    if want_cash:
                        if codes:
                            pending, held = [], None
                            hold_weeks.append(cur_w); cur_w = 0
                    elif held is None or not (rk.get(held, 99) <= 3):
                        top = rk.idxmin() if rk.notna().any() else None
                        if top is not None and top != held:
                            mem = [c for c in groups[[k for k in groups if k[1] == top][0]] if pd.notna(amt.loc[d, c])]
                            pending = list(amt.loc[d, mem].sort_values(ascending=False).index[:5])
                            if held is not None:
                                hold_weeks.append(cur_w)
                            held, cur_w = top, 0
                            switches += 1
            nm = f"L={L}" + (" · 상승장만" if gated else "")
            k = kr.reindex(idx)
            cell = {"교체 횟수": switches, "평균 보유 주수": round(float(np.mean(hold_weeks)), 1) if hold_weeks else None}
            for pn, sl in (("앞", (START, SPLIT)), ("최근", (SPLIT, idx[-1] + pd.Timedelta(days=1)))):
                ms = (idx >= sl[0]) & (idx < sl[1])
                kk = k[ms] if not gated else k[ms].where(pd.Series([reg.get(x) == "상승장" for x in idx[ms]], index=idx[ms]).shift(1).fillna(False), 0.0)
                cell[pn] = {"전략": stats(daily[ms]), "KODEX 200" + (" (상승장만)" if gated else ""): stats(kk), "섹터 전체 동일가중": stats(allsec[ms])}
            ms = idx >= START
            cell["주간 초과(전략 − KODEX 200)"] = weekly_judge(daily[ms], k[ms], rng)
            res[nm] = cell
            j = cell["주간 초과(전략 − KODEX 200)"]
            print("9.265", nm, "교체", switches, "보유주", cell["평균 보유 주수"], "| 앞", cell["앞"]["전략"], "K", list(cell["앞"].values())[1], "| 최근", cell["최근"]["전략"], "K", list(cell["최근"].values())[1],
                  "| 주간 초과", j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("판정"), "승률", j.get("주간 승률"), flush=True)
    return res


def lowvol(rng, reg, P, kr) -> dict:
    C = P["close"]
    idx = C.index
    codes = json.loads((data_dir() / LONG_HISTORY / "oos_codes.json").read_text(encoding="utf-8"))["codes"]
    U = [c for c in codes if c in C.columns]
    R = C[U].pct_change()
    vol = R.rolling(60, min_periods=50).std().shift(1)
    k = kr.reindex(idx)
    ew = R.mean(axis=1)
    prev_reg = pd.Series([reg.get(d) for d in idx], index=idx).shift(1)
    res = {"종목군": len(U)}
    for nm, want in (("횡보·전환(주)", {"횡보·전환"}), ("하락장", {"하락장"}), ("횡보 + 하락", {"횡보·전환", "하락장"})):
        on = prev_reg.isin(want) & (idx >= START)
        basket, held, last_m = pd.Series(np.nan, index=idx), [], None
        for i in np.flatnonzero(on.to_numpy()):
            d = idx[i]
            if not held or not on.iloc[i - 1] or d.to_period("M") != last_m:
                new = list(vol.iloc[i].dropna().nsmallest(15).index)
                turn = len(set(new) - set(held)) / 15 if held else 1.0
                held, last_m = new, d.to_period("M")
                c0 = COST * turn
            else:
                c0 = 0.0
            v_ = R.iloc[i][held].mean()
            basket.iloc[i] = (v_ if v_ == v_ else 0.0) - c0
        cell = {"장세 날 수": int(on.sum())}
        for pn, ms in (("앞", on & (idx < SPLIT)), ("최근", on & (idx >= SPLIT)), ("전체", on)):
            cell[pn] = {"저변동성 15": stats(basket[ms]), "KODEX 200": stats(k[ms]), "상위 200 동일가중": stats(ew[ms]), "현금": {"연수익%": 0.0, "낙폭%": 0.0}}
        cell["바스켓 − KODEX 200(주간)"] = weekly_judge(basket[on], k[on], rng)
        cell["바스켓 − 현금(주간)"] = weekly_judge(basket[on], pd.Series(0.0, index=idx)[on], rng)
        res[nm] = cell
        a, b = cell["바스켓 − KODEX 200(주간)"], cell["바스켓 − 현금(주간)"]
        print("9.266", nm, cell["장세 날 수"], "| 앞", cell["앞"]["저변동성 15"], "K", cell["앞"]["KODEX 200"], "| 최근", cell["최근"]["저변동성 15"], "K", cell["최근"]["KODEX 200"],
              "| −K", a.get("R 앞"), a.get("R 최근"), a.get("판정"), "| −현금", b.get("R 앞"), b.get("R 최근"), b.get("최근 CI"), b.get("판정"), flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    P = panel()
    k = load_bars(LONG_HISTORY, "069500")["close"]
    kr = k.pct_change()
    (results_dir() / "sector_leader_basket.json").write_text(json.dumps(leader(rng, reg, P, kr), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (results_dir() / "lowvol_defense.json").write_text(json.dumps(lowvol(rng, reg, P, kr), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
