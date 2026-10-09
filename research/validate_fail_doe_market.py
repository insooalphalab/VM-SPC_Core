"""9.148 가짜 이탈 DOE — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_doe_market.py   → results/fail_doe_market.json · results/fail_doe_market_events.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd

import sector_map
import validate_box as vb
import validate_position_sizing as vps
from box_rules import BOX
from describe_2022_sideways_sim import sim
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_industry_action import sectors
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

START, SPLIT, HALF = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01")
RECOVER, HOLD, MIN_DEPTH, MAX_STAY, K = 5, 20, 0.035, 3, 0.0387
REGS = ("횡보·전환", "하락장")
FACTORS = {"A": ("장세", "횡보·전환", "하락장"), "B": ("코스피 대비", "고유", "동반"), "C": ("섹터 대비", "고유", "동반"),
           "D": ("같은 날 복귀", "<10", "≥10"), "E": ("지수 20일선", "위", "아래")}


def clean(b):
    return b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]


def sector_closes(codes: list[str], closes: dict) -> dict:
    """종목 → 섹터 단위 종가 시리즈. ETF 기준은 ETF 종가, 섹터 기준은 업종 같은 비중 지수에서 자기 종목을 뺀 것."""
    m, ind = sector_map.load(), sectors()
    out, etf = {}, {}
    for c in codes:
        v = m.get(c)
        if v and v["basis"] == "ETF":
            if v["key"] not in etf:
                b = load_bars(LONG_HISTORY, v["key"])
                etf[v["key"]] = None if b is None or len(b) == 0 else b["close"][b["close"] > 0]
            if etf[v["key"]] is not None:
                out[c] = etf[v["key"]]
    groups = {}
    for c in codes:
        if c not in out and ind.get(c) is not None and c in closes:
            groups.setdefault(ind[c], []).append(c)
    for key, mem in groups.items():
        allm = [x for x in closes if ind.get(x) == key]
        r = pd.DataFrame({x: closes[x].pct_change() for x in allm}).sort_index()
        s, n = r.sum(axis=1), r.notna().sum(axis=1)
        for c in mem:
            rc = r[c].fillna(0)
            nn = n - r[c].notna()
            loo = ((s - rc) / nn).where(nn >= 4)
            out[c] = (1 + loo.fillna(0)).cumprod()
    return out


def drop(series: pd.Series, d0, d1, prev) -> float:
    x = series.reindex(series.index.union([prev, d1])).ffill()
    return float(x.loc[d0:d1].min() / x.loc[prev] - 1)


def events(reg: pd.Series) -> pd.DataFrame:
    kospi = load_bars(LONG_HISTORY, "069500")["close"]
    above = (kospi > kospi.rolling(20).mean())
    codes, bars, closes = validation_codes(), {}, {}
    for code in codes:
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        bars[code] = clean(b)
        closes[code] = bars[code]["close"]
    sec = sector_closes(list(bars), closes)
    rows = []
    for code, b in bars.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        H, L = b["high"].rolling(BOX).max().shift(1).to_numpy(), b["low"].rolling(BOX).min().shift(1).to_numpy()
        busy, bb = -1, max(int(idx.searchsorted(START)), BOX + 1)
        while bb < n - 2:
            if bb <= busy or not np.isfinite(L[bb]) or not (c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
                bb += 1
                continue
            Lb, Hb = L[bb], H[bb]
            r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > Lb), None)
            if r is None:
                bb += 1
                continue
            e = r + 1
            stop, tgt = l[bb:r + 1].min(), Hb
            if not stop < o[e] < tgt:
                bb = r + 1
                continue
            ret, j, why = sim(o, h, l, c, e, stop, tgt)
            busy, depth, stay = e + HOLD, 1 - stop / Lb, r - bb
            rg = reg.get(idx[r])
            if rg in REGS and depth >= MIN_DEPTH and stay <= MAX_STAY and j > e - 1:
                d0, d1, prev = idx[bb], idx[r], idx[bb - 1]
                ds = c[bb:r + 1].min() / c[bb - 1] - 1
                sp = max(1 - stop / o[e], 0.01)
                rows.append({"code": code, "bb_date": d0, "rec_date": d1, "entry_date": idx[e], "reg": rg, "hold": j - e + 1, "net": ret - vb.COST,
                             "R": (ret - vb.COST) / sp, "sp": sp, "depth": depth, "exit": why,
                             "xk": ds - drop(kospi, d0, d1, prev), "xs": ds - drop(sec[code], d0, d1, prev) if code in sec else np.nan,
                             "above20": bool(above.asof(d1))})
            bb = r + 1
    ev = pd.DataFrame(rows)
    ev["same"] = ev.groupby("rec_date").R.transform("size")
    return ev.sort_values(["entry_date", "depth"], ascending=[True, False]).reset_index(drop=True)


def ci(x: pd.DataFrame, rng) -> list[float]:
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.loc[y.hi, "R"].sum(), y.hi.sum(), y.loc[~y.hi, "R"].sum(), (~y.hi).sum())
                    for _, y in x.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    with np.errstate(all="ignore"):
        bs = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def diff(x: pd.DataFrame, top1=False) -> float:
    if top1:
        x = x[x.R < x.R.quantile(0.99)]
    return round(float(x.loc[x.hi, "R"].mean() - x.loc[~x.hi, "R"].mean()), 3)


def st(x: pd.DataFrame) -> dict:
    return {"n": int(len(x)), "R": round(float(x.R.mean()), 3) if len(x) else None, "승률": round(float((x.net > 0).mean()), 3) if len(x) else None}


def acct(ev: pd.DataFrame) -> dict:
    if ev.empty:
        return {}
    ev = ev.reset_index(drop=True)
    cal, pth = vps.paths(ev)
    order = np.lexsort((-ev.depth.to_numpy(), ev.entry_date.to_numpy().astype("int64")))
    a = vps.account(cal, pth, np.minimum(1, K / ev.sp.to_numpy()), order, detail=True)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items() if k in ("총수익", "연수익", "낙폭", "진입")}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = events(regime())
    early = ev.entry_date < SPLIT
    cut_k, cut_s = float(ev.loc[early, "xk"].median()), float(ev.loc[early, "xs"].median())
    ev = ev.dropna(subset=["xs"]).reset_index(drop=True)
    early = ev.entry_date < SPLIT
    lv = {"A": ev.reg == "횡보·전환", "B": ev["xk"] <= cut_k, "C": ev["xs"] <= cut_s, "D": ev.same < 10, "E": ev.above20}
    for f, s in lv.items():
        ev[f] = np.where(s, FACTORS[f][1], FACTORS[f][2])
    ev["period"] = np.where(early, "앞", np.where(ev.entry_date < HALF, "최근1", "최근2"))
    ev.to_csv(results_dir() / "fail_doe_market_events.csv", index=False)
    res = {"사건": len(ev), "기준값": {"코스피 대비 중앙값": round(cut_k, 4), "섹터 대비 중앙값": round(cut_s, 4)}}
    pr = {"앞": early, "최근": ~early, "최근1": ev.period == "최근1", "최근2": ev.period == "최근2"}
    res["전체"] = {p: st(ev[m]) for p, m in pr.items()}
    res["주효과"] = {f"{FACTORS[f][0]} {lvl}": {p: st(ev[m & (ev[f] == lvl)]) for p, m in pr.items()} for f in FACTORS for lvl in FACTORS[f][1:]}
    cells = ev.groupby(list(FACTORS)).apply(lambda g: pd.Series({"앞 n": int((g.period == "앞").sum()), "앞 R": g.loc[g.period == "앞", "R"].mean(),
                                                                  "최근 n": int((g.period != "앞").sum()), "최근 R": g.loc[g.period != "앞", "R"].mean()}))
    res["32칸"] = cells.round(3).reset_index().to_dict("records")
    res["연도"] = {f: ev.assign(y=ev.entry_date.dt.year).pivot_table(index="y", columns=f, values="R", aggfunc="mean").round(2).to_dict() for f in FACTORS}

    conds = [(f, lvl) for f in FACTORS for lvl in FACTORS[f][1:]]
    rules = [(c,) for c in conds] + [(a, b) for a, b in itertools.combinations(conds, 2) if a[0] != b[0]]
    table = []
    for rule in rules:
        hi = np.logical_and.reduce([ev[f] == lvl for f, lvl in rule])
        x = ev.assign(hi=hi)
        xe, xr = x[early], x[~early]
        table.append({"규칙": " & ".join(f"{FACTORS[f][0]} {lvl}" for f, lvl in rule), "앞 n": int(xe.hi.sum()), "앞 차이": diff(xe),
                      "앞 R": round(float(xe.loc[xe.hi, "R"].mean()), 3), "최근 n": int(xr.hi.sum()), "최근 R": round(float(xr.loc[xr.hi, "R"].mean()), 3),
                      "최근 차이": diff(xr), "_rule": rule})
    elig = [t for t in table if t["앞 n"] >= 150 and (~early).sum() - t["최근 n"] > 0]
    best = max(elig, key=lambda t: t["앞 차이"])
    hi = np.logical_and.reduce([ev[f] == lvl for f, lvl in best["_rule"]])
    x = ev.assign(hi=hi)
    xr = x[~early]
    h1, h2 = x[ev.period == "최근1"], x[ev.period == "최근2"]
    j = {"앞": best["앞 차이"], "최근": diff(xr), "최근 CI": ci(xr, rng), "최근1": diff(h1), "최근2": diff(h2),
         "상위1% 뺀 앞": diff(x[early], True), "상위1% 뺀 최근": diff(xr, True)}
    allpos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근"))
    j["판정"] = "검증됨" if allpos and j["최근 CI"][0] > 0 else ("약함" if allpos else "아님")
    res["선택 규칙"] = best["규칙"]
    res["판정"] = j
    res["50개 규칙"] = [{k: v for k, v in t.items() if k != "_rule"} for t in sorted(table, key=lambda t: -t["앞 차이"])]
    res["계좌(15칸 · S1)"] = {}
    for tag, sel in (("현행 전체", np.ones(len(ev), bool)), ("선택 규칙만", hi), ("선택 규칙 반대쪽만", ~hi)):
        res["계좌(15칸 · S1)"][tag] = {"앞": acct(ev[sel & early]), "최근": acct(ev[sel & ~early]),
                                     "2022": acct(ev[sel & (ev.entry_date.dt.year == 2022)])}
    (results_dir() / "fail_doe_market.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
