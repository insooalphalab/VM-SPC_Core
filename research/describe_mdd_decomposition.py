"""섹터 · ETF 신호 계좌의 낙폭(MDD)이 왜 낮았는지 분해 — 서술(판정 없음), docs/검증/05_장세.md 9.142.

  python research/describe_mdd_decomposition.py   → results/mdd_decomposition.json
  (먼저 validate_sector_etf_signal.py · validate_sector_package.py — 사건 csv 사용)

계좌(신호) = 같은 종목 보유 × 노출(투입 비중) + 종목 고르기의 차이.
  ① 같은 종목 전부 보유 100%  ② 같은 종목 × 평균 노출(상수)  ③ 같은 종목 × 그날 노출(전날 값)  ④ 신호 계좌.
  ① → ② 낙폭 차이 = 단순히 덜 들고 있어서, ② → ③ = 노출 시점(약세에 비웠는가), ③ → ④ = 종목 고르기.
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
from validate_compression_regime import regime
from validate_sector_etf_signal import START, SPLIT, END, bars
from v2_config import results_dir


def account(ev: pd.DataFrame, cal, closes, opens, legs_col, ret_col, slots=5, dup_check=True, order=None):
    """(자산, 노출) 일별. 노출 = 그날 마감 평가 기준 투입 비중."""
    by = {k: g for k, g in ev.groupby("entry_date")}
    cash, open_, eq, ex = 1e7, [], [], []
    for day in cal:
        equity = cash + sum(p["amt"] for p in open_)
        g = by.get(day)
        if g is not None:
            for x in (g.sort_values(order[0], ascending=order[1]) if order else g).itertuples():
                legs = getattr(x, legs_col).split(",")
                if len(open_) >= slots or (dup_check and any(set(p["legs"]) & set(legs) for p in open_)):
                    continue
                amt = min(equity / slots, cash)
                if amt < 10000:
                    break
                cash -= amt
                open_.append({"amt": amt, "legs": legs, "entry": day, "exit": x.exit_date, "ret": getattr(x, ret_col)})
        v = cash
        inv = 0.0
        for p in open_:
            if day < p["exit"]:
                q = [closes[c].get(day, np.nan) / opens[c][p["entry"]] for c in p["legs"]]
                q = [z for z in q if z == z]
                val = p["amt"] * (np.mean(q) if q else 1)
            else:
                val = p["amt"] * (1 + p["ret"])
            v += val
            inv += val
        eq.append(v)
        ex.append(inv / v if v else 0.0)
        for p in [p for p in open_ if p["exit"] <= day]:
            cash += p["amt"] * (1 + p["ret"])
            open_.remove(p)
    return pd.Series(eq, index=cal), pd.Series(ex, index=cal)


def stat(eq: pd.Series, lo=START, hi=END) -> dict:
    q = eq[(eq.index >= lo) & (eq.index < hi)]
    yrs = (q.index[-1] - q.index[0]).days / 365.25
    cagr = (q.iloc[-1] / q.iloc[0]) ** (1 / yrs) - 1
    mdd = float((q / q.cummax() - 1).min())
    return {"연": round(float(cagr), 3), "낙폭": round(mdd, 3), "연 ÷ 낙폭": round(float(cagr / abs(mdd)), 2) if mdd < 0 else None,
            "연 변동성": round(float(q.pct_change().std() * np.sqrt(252)), 3)}


def decompose(name, ev, cal, closes, opens, universe, legs_col, ret_col, reg, **kw) -> dict:
    eq, ex = account(ev, cal, closes, opens, legs_col, ret_col, **kw)
    R = pd.DataFrame({c: closes[c].pct_change() for c in universe if c in closes}).loc[START:].reindex(cal)
    r_u = R.mean(axis=1).fillna(0)
    hold = (1 + r_u).cumprod()
    avg = float(ex.mean())
    const = (1 + avg * r_u).cumprod()
    timed = (1 + ex.shift(1).fillna(0) * r_u).cumprod()
    out = {"종목 수": len(universe), "평균 노출": round(avg, 3), "중앙 노출": round(float(ex.median()), 3),
           "노출 0.9 이상인 날 비율": round(float((ex >= 0.9).mean()), 3), "노출 0.1 미만인 날 비율": round(float((ex < 0.1).mean()), 3)}
    rg = reg.reindex(cal).ffill()
    out["장세별 평균 노출"] = {k: round(float(ex[rg == k].mean()), 3) for k in ("상승장", "횡보·전환", "하락장")}
    rows = {"① 같은 종목 전부 보유(노출 100%)": hold, "② 같은 종목 × 평균 노출(상수)": const, "③ 같은 종목 × 그날 노출": timed, "④ 신호 계좌": eq}
    out["표"] = {k: {pn: stat(v, lo, hi) for pn, lo, hi in (("앞", START, SPLIT), ("최근", SPLIT, END), ("전체", START, END))} for k, v in rows.items()}
    dd_h = hold / hold.cummax() - 1
    t1 = dd_h.idxmin()
    t0 = hold[:t1].idxmax()
    out["보유 최대 낙폭 구간"] = {"고점": f"{t0:%Y-%m-%d}", "저점": f"{t1:%Y-%m-%d}", "보유 낙폭": round(float(dd_h.min()), 3),
                             "같은 구간 신호 계좌 낙폭": round(float(eq[t1] / eq[t0] - 1), 3), "같은 구간 평균 노출": round(float(ex[t0:t1].mean()), 3)}
    dd_s = eq / eq.cummax() - 1
    s1 = dd_s.idxmin()
    s0 = eq[:s1].idxmax()
    out["신호 계좌 최대 낙폭 구간"] = {"고점": f"{s0:%Y-%m-%d}", "저점": f"{s1:%Y-%m-%d}", "신호 계좌 낙폭": round(float(dd_s.min()), 3),
                                "같은 구간 보유 낙폭": round(float(hold[s1] / hold[s0] - 1), 3), "같은 구간 평균 노출": round(float(ex[s0:s1].mean()), 3)}
    # 상승 · 하락 포착: 보유가 오른 날 / 내린 날, 계좌 수익 ÷ 보유 수익(일간 회귀 기울기)
    ra, rb = eq.pct_change().fillna(0), hold.pct_change().fillna(0)
    up, dn = rb > 0, rb < 0
    out["포착(계좌 일수익 ÷ 보유 일수익, 일간 기울기)"] = {"보유 오른 날": round(float(np.polyfit(rb[up], ra[up], 1)[0]), 2),
                                                 "보유 내린 날": round(float(np.polyfit(rb[dn], ra[dn], 1)[0]), 2)}
    return out


def random_picks(ev, m, closes, opens, rng, k=3):
    """같은 사건(날짜 · 섹터 단위)에서 신호로 고른 종목 대신 단위 안 무작위 k종목(진입일 · 청산일 시세가 있는 종목만)."""
    mem = {}
    for c, v in m.items():
        if c in closes:
            mem.setdefault((v["basis"], v["label"]), []).append(c)
    legs, rets = [], []
    for x in ev.itertuples():
        ok = [c for c in mem.get((x.basis, x.unit), []) if x.entry_date in opens[c].index and x.exit_date in closes[c].index]
        if not ok:
            legs.append(None)
            rets.append(np.nan)
            continue
        pick = list(rng.choice(ok, min(k, len(ok)), replace=False))
        legs.append(",".join(pick))
        rets.append(float(np.mean([closes[c][x.exit_date] / opens[c][x.entry_date] - 1 - 0.003 for c in pick])))
    return legs, rets


def random_control(name, ev, m, cal, closes, opens, n=30) -> dict:
    ev = ev.reset_index(drop=True)
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        legs, rets = random_picks(ev, m, closes, opens, rng)
        e = ev.assign(rl=legs, rr=rets).dropna(subset=["rl"])
        eq, ex = account(e, cal, closes, opens, "rl", "rr")
        out.append((stat(eq), float(ex.mean())))
    act, ex_a = account(ev, cal, closes, opens, "legs3", "ret3")
    a = stat(act)
    cg = np.array([o[0]["연"] for o in out])
    md = np.array([o[0]["낙폭"] for o in out])
    return {"무작위 횟수": n, "신호 계좌 연 · 낙폭": [a["연"], a["낙폭"]], "무작위 연 중앙 [5–95%]": [round(float(np.median(cg)), 3), *[round(float(q), 3) for q in np.percentile(cg, [5, 95])]],
            "무작위 낙폭 중앙 [5–95%]": [round(float(np.median(md)), 3), *[round(float(q), 3) for q in np.percentile(md, [5, 95])]],
            "신호보다 낙폭이 얕은 무작위 비율": round(float((md > a["낙폭"]).mean()), 2), "신호보다 연수익이 높은 무작위 비율": round(float((cg > a["연"]).mean()), 2),
            "평균 노출 신호 / 무작위": [round(ex_a.mean(), 3), round(float(np.mean([o[1] for o in out])), 3)]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    cal = reg.index[reg.index >= START]
    res = {}

    # 9.135 — 섹터 ETF 신호 → 섹터 종목 묶음(ETF 매핑 132종목)
    wl = json.loads((_ROOT / "basket_watchlist.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(results_dir() / "sector_etf_signal_events.csv", parse_dates=["entry_date", "exit_date"], dtype={"etf": str})
    ev = ev.dropna(subset=["pkg"])
    uni = set()
    for t, g in ev.groupby("etf"):
        for th, v in wl["themes"].items():
            if (v.get("target") or {}).get("code") == t:
                uni |= {s["code"] for s in wl["stocks"] if s.get("theme") == th}
    stock = {c: bars(c) for c in uni}
    stock = {c: a for c, a in stock.items() if a}
    closes = {c: pd.Series(a["c"], index=a["idx"]) for c, a in stock.items()}
    opens = {c: pd.Series(a["o"], index=a["idx"]) for c, a in stock.items()}
    res["9.135 ETF 신호 → 섹터 종목 3개 묶음 (ETF 매핑 종목)"] = decompose("9.135", ev, cal, closes, opens, list(stock), "pkg", "PKG", reg,
                                                                    dup_check=False, order=("nB", False))

    # 9.138 — 790종목 매핑(ETF 기준 / 섹터 기준 / 합친 것)
    m = sector_map.load()
    ev2 = pd.read_csv(results_dir() / "sector_package_events.csv", parse_dates=["entry_date", "exit_date"])
    stock = {c: bars(c) for c in m}
    stock = {c: a for c, a in stock.items() if a}
    closes = {c: pd.Series(a["c"], index=a["idx"]) for c, a in stock.items()}
    opens = {c: pd.Series(a["o"], index=a["idx"]) for c, a in stock.items()}
    for nm, sel in (("합친 것", None), ("ETF 기준만", "ETF"), ("섹터 기준만", "섹터")):
        e = ev2 if sel is None else ev2[ev2.basis == sel]
        uni = [c for c in stock if sel is None or m[c]["basis"] == sel]
        res[f"9.138 790종목 매핑 · {nm}"] = decompose(nm, e.sort_values("kind"), cal, closes, opens, uni, "legs3", "ret3", reg)
        res[f"9.138 790종목 매핑 · {nm}"]["무작위 종목 고르기 대조"] = random_control(nm, e.sort_values("kind"), m, cal, closes, opens)
    (results_dir() / "mdd_decomposition.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
