"""섹터 ETF가 가짜 이탈 · 돌파를 하면 그 섹터 종목을 산다 — docs/검증/05_장세.md 9.135 사전 등록 그대로.

  python research/validate_sector_etf_signal.py   → results/sector_etf_signal.json · results/sector_etf_signal_events.csv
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

from box_rules import BOX
from build_winrate_table import pf
from reclassify_recent import level_ci
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST, ETF_COST, WIN = 0.003, 0.001, 3
START, SPLIT, HALF, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
LISTED_BY = pd.Timestamp("2020-12-31")
PKG, SLOTS = 3, 5          # 계좌 서술: 사건마다 최대 3종목 묶음(B 먼저, 모자라면 A에서 120일 수익률 높은 순), 동시에 5묶음, 한 묶음 = 자산 ÷ 5


def arrays(b):
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
    return {"idx": b.index, "o": o, "h": h, "l": l, "c": c, "atr": pd.Series(tr).rolling(14).mean().to_numpy(),
            "ma": pd.Series(c).rolling(50).mean().to_numpy(),
            "H": b["high"].rolling(BOX).max().shift(1).to_numpy(), "L": b["low"].rolling(BOX).min().shift(1).to_numpy()}


def bars(code):
    b = load_bars(LONG_HISTORY, code)
    if b is None or len(b) == 0:
        return None
    b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
    return arrays(b) if len(b) > BOX + 60 else None


def fail_signals(a):
    """(복귀일 r, 이탈일 bk) — 종가가 박스 하단 아래로 처음 마감 → 3거래일 안 종가 복귀."""
    c, L = a["c"], a["L"]
    out = []
    for t in range(BOX + 1, len(c)):
        if c[t] < L[t] and not c[t - 1] < L[t - 1]:
            for r in range(t + 1, min(t + 1 + WIN, len(c))):
                if c[r] > L[t]:
                    out.append((r, t))
                    break
    return out


def break_signals(a):
    c, H = a["c"], a["H"]
    return [t for t in range(BOX + 1, len(c)) if c[t] > H[t] and not c[t - 1] > H[t - 1]]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    wl = json.loads((_ROOT / "basket_watchlist.json").read_text(encoding="utf-8"))
    members: dict[str, set] = {}
    names = {}
    for th, v in wl["themes"].items():
        t = (v.get("target") or {}).get("code")
        if not t or t == "069500":
            continue
        names.setdefault(t, (v.get("target") or {}).get("name"))
        members.setdefault(t, set()).update(s["code"] for s in wl["stocks"] if s.get("theme") == th)
    etfs = {}
    for t, ms in members.items():
        a = bars(t)
        if a is None or a["idx"][0] > LISTED_BY or len(ms) < 5:
            continue
        etfs[t] = a
    stock = {}
    for ms in (members[t] for t in etfs):
        for m in ms:
            if m not in stock:
                stock[m] = bars(m)
    print("섹터", len(etfs), {t: names[t] for t in etfs})

    # 종목 자기 신호 날짜(±3일 비교용)
    own = {m: {"fail": {a["idx"][r] for r, _ in fail_signals(a)}, "break": {a["idx"][t] for t in break_signals(a)}} for m, a in stock.items() if a}

    rows = []
    for t, a in etfs.items():
        idx, o, h, l, c = a["idx"], a["o"], a["h"], a["l"], a["c"]
        sigs = [("가짜 이탈", r, bk) for r, bk in fail_signals(a)] + [("돌파", s, None) for s in break_signals(a)]
        busy_until = {"가짜 이탈": -1, "돌파": -1}
        for kind, s, bk in sorted(sigs, key=lambda z: z[1]):
            e = s + 1
            if e >= len(c) or idx[s] < START or s <= busy_until[kind]:
                continue
            rg = reg.get(idx[s])
            if (kind == "가짜 이탈" and rg not in ("횡보·전환", "하락장")) or (kind == "돌파" and rg != "상승장"):
                continue
            if kind == "가짜 이탈":
                stop, tgt, cap = l[bk:s + 1].min(), a["H"][bk], 20
            else:
                stop, tgt, cap = c[s] - a["atr"][s], np.inf, 120
            x, why = min(e + cap, len(c)) - 1, "기간"
            for j in range(e, min(e + cap, len(c))):
                if c[j] < stop:
                    x, why = j, "손절"
                    break
                if kind == "가짜 이탈" and h[j] >= tgt:
                    x, why = j, "목표"
                    break
                if kind == "돌파" and c[j] < a["ma"][j]:
                    x, why = j, "50일선"
                    break
            busy_until[kind] = x
            d0, d1, sd = idx[e], idx[x], idx[s]
            n = x - e
            win = set(idx[max(s - WIN, 0):s + WIN + 1])
            per_m = []
            for m in members[t]:
                sa = stock.get(m)
                if not sa:
                    continue
                i0, i1 = sa["idx"].searchsorted(d0), sa["idx"].searchsorted(d1)
                if i0 >= len(sa["c"]) or i1 >= len(sa["c"]) or sa["idx"][i0] != d0 or sa["idx"][i1] != d1:
                    continue
                ret = sa["c"][i1] / sa["o"][i0] - 1 - COST
                sig = bool(win & own[m]["fail" if kind == "가짜 이탈" else "break"])
                mom = sa["c"][i0 - 1] / sa["c"][max(i0 - 121, 0)] - 1
                # 대조: 같은 종목, 같은 기간 구분(앞 / 최근), 같은 장세 날 시가에 사서 n일 뒤 종가
                ri = pd.Series(sa["idx"]).map(reg).to_numpy()
                lo, hi = (START, SPLIT) if d0 < SPLIT else (SPLIT, END)
                ok = (ri == rg) & (sa["idx"] >= lo) & (sa["idx"] < hi)
                ok[len(ok) - n - 1:] = False
                ii = np.flatnonzero(ok)
                ctrl = float(np.mean(sa["c"][ii + n] / sa["o"][ii] - 1) - COST) if len(ii) else np.nan
                per_m.append((m, ret, sig, mom, ctrl))
            if not per_m:
                continue
            pm = pd.DataFrame(per_m, columns=["m", "ret", "sig", "mom", "ctrl"])
            pkg = pd.concat([pm[pm.sig], pm[~pm.sig].sort_values("mom", ascending=False)]).head(PKG)
            rows.append({"etf": t, "name": names[t], "kind": kind, "reg": rg, "sig_date": sd, "entry_date": d0, "exit_date": d1, "hold": n + 1, "why": why,
                         "depth": (1 - stop / a["L"][bk]) if kind == "가짜 이탈" else np.nan, "etf_stop_pct": max(1 - stop / o[e], 0.005),
                         "A": pm.ret.mean(), "B": pm[pm.sig].ret.mean() if pm.sig.any() else np.nan, "nB": int(pm.sig.sum()), "nA": len(pm),
                         "C": c[x] / o[e] - 1 - ETF_COST, "ctrl": pm.ctrl.mean(), "PKG": pkg.ret.mean(), "pkg": ",".join(pkg.m)})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "sector_etf_signal_events.csv", index=False)
    per = lambda z, a_, b_: z[(z.entry_date >= a_) & (z.entry_date < b_)]

    def item(z, col):
        z = z.dropna(subset=[col]).assign(R=lambda q: q[col])
        oc = level_ci(per(z, START, SPLIT), rng) if len(per(z, START, SPLIT)) >= 10 else (np.nan,) * 3
        rc = level_ci(per(z, SPLIT, END), rng) if len(per(z, SPLIT, END)) >= 10 else (np.nan,) * 3
        h1, h2 = float(per(z, SPLIT, HALF).R.mean()), float(per(z, HALF, END).R.mean())
        cut = z.R.quantile(0.99)
        zt = z[z.R <= cut]
        tr = [float(per(zt, START, SPLIT).R.mean()), float(per(zt, SPLIT, END).R.mean())]
        signs = [oc[0], rc[0], h1, h2, *tr]
        v = ("검증됨" if rc[1] > 0 else "약함") if all(s > 0 for s in signs) else "아님"
        return {"건수 앞 / 최근": [len(per(z, START, SPLIT)), len(per(z, SPLIT, END))], "앞 [CI]": [round(q, 4) for q in oc], "최근 [CI]": [round(q, 4) for q in rc],
                "반쪽": [round(h1, 4), round(h2, 4)], "상위 1% 뺀 앞 / 최근": [round(q, 4) for q in tr], "판정": v}

    res = {"섹터 ETF": {t: names[t] for t in etfs}, "사건": d.kind.value_counts().to_dict()}
    for kind in ("가짜 이탈", "돌파"):
        z = d[d.kind == kind].copy()
        z["A−대조"], z["A−C"], z["B−C"], z["B−A"] = z.A - z.ctrl, z.A - z.C, z.B - z.C, z.B - z.A
        lv = {}
        for nm, a_, b_ in (("앞", START, SPLIT), ("최근", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END)):
            q = per(z, a_, b_)
            lv[nm] = {"건수": len(q), "평균 보유일": round(float(q.hold.mean()), 1),
                      **{f"{c_} 거래당": f"{q[c_].mean():+.2%}" for c_ in ("A", "B", "C", "PKG", "ctrl")},
                      "A 승률": round(float((q.A > 0).mean()), 3), "C 승률": round(float((q.C > 0).mean()), 3), "B 있는 사건": int(q.B.notna().sum())}
        res[kind] = {"수준": lv, "H1 A − 대조": item(z, "A−대조"), "H2 A − ETF": item(z, "A−C"), "H2 B − ETF": item(z, "B−C"),
                     "서술 B − A": item(z, "B−A"), "청산 사유": z.why.value_counts().to_dict(),
                     "ETF별 건수 · A 거래당": {names[k]: [len(g), f"{g.A.mean():+.1%}"] for k, g in z.groupby("etf")}}
        if kind == "가짜 이탈":
            z["dq"] = pd.qcut(z.depth, 3, labels=["얕음", "중간", "깊음"])
            res[kind]["서술 깊이 3분위 A 거래당"] = {str(k): [len(g), f"{g.A.mean():+.2%}", f"{(g.A - g.ctrl).mean():+.2%}"] for k, g in z.groupby("dq", observed=True)}

    # 서술: 10년 계좌 — 5묶음, 한 묶음 = 자산 ÷ 5(복리), 묶음 안 종목 같은 금액
    cal = reg.index[(reg.index >= START)]
    by_day = {k: g for k, g in d.groupby("entry_date")}
    cash, open_, eq, done = 1e7, [], [], []
    stock_c = {m: pd.Series(a["c"], index=a["idx"]) for m, a in stock.items() if a}
    stock_o = {m: pd.Series(a["o"], index=a["idx"]) for m, a in stock.items() if a}
    for day in cal:
        equity = cash + sum(p["amt"] for p in open_)
        g = by_day.get(day)
        if g is not None:
            for x in g.sort_values(["kind", "nB"], ascending=[True, False]).itertuples():
                if len(open_) >= SLOTS:
                    break
                amt = min(equity / SLOTS, cash)
                if amt < 10000:
                    break
                cash -= amt
                open_.append({"amt": amt, "codes": x.pkg.split(","), "entry": day, "exit": x.exit_date, "ret": x.PKG, "kind": x.kind})
        v = cash
        for p in open_:
            if day < p["exit"]:
                vals = [stock_c[m].get(day, np.nan) / stock_o[m][p["entry"]] for m in p["codes"]]
                vals = [q for q in vals if q == q]
                v += p["amt"] * (np.mean(vals) if vals else 1.0)
            else:
                v += p["amt"] * (1 + p["ret"])
        eq.append(v)
        for p in [p for p in open_ if p["exit"] <= day]:
            cash += p["amt"] * (1 + p["ret"])
            done.append(p)
            open_.remove(p)
    eq = pd.Series(eq, index=cal)
    dd = eq / eq.cummax() - 1
    longest, st = 0, None
    for day, v in dd.items():
        if v < 0 and st is None:
            st = day
        if v >= 0 and st is not None:
            longest, st = max(longest, (day - st).days), None
    if st is not None:
        longest = max(longest, (eq.index[-1] - st).days)
    streak = mx = 0
    for p in done:
        streak = streak + 1 if p["ret"] <= 0 else 0
        mx = max(mx, streak)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    yr = eq.resample("YE").last()
    k = load_bars(LONG_HISTORY, "069500").close.reindex(cal).ffill()
    res["서술 10년 계좌"] = {"최종": round(float(eq.iloc[-1])), "연평균": f"{(eq.iloc[-1] / 1e7) ** (1 / yrs) - 1:+.1%}", "최대 낙폭": f"{dd.min():.1%}",
                          "낙폭 시점": f"{dd.idxmin():%Y-%m}", "최장 회복(개월)": round(longest / 30.4), "최대 연속 손실": mx, "묶음 수": len(done),
                          "묶음 승률": round(float(np.mean([p["ret"] > 0 for p in done])), 3), "묶음 수익 배수": pf(pd.Series([p["ret"] for p in done])),
                          "연도별": {f"{i.year}": f"{v:+.0%}" for i, v in (yr / yr.shift(1).fillna(1e7) - 1).items()},
                          "KODEX 200 연도별": {f"{i.year}": f"{v:+.0%}" for i, v in (k.resample("YE").last() / k.resample("YE").last().shift(1).fillna(k.iloc[0]) - 1).items()}}
    (results_dir() / "sector_etf_signal.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
