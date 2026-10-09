"""섹터 신호 묶음 매수 — docs/검증/05_장세.md 9.138 사전 등록 그대로.

  python research/validate_sector_package.py   → results/sector_package.json · results/sector_package_events.csv
  (먼저 scenario/sector_map.py, scenario/sector_map.py --bars)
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
from build_winrate_table import pf
from validate_compression_regime import regime
from validate_industry_action import sectors
from validate_sector_basis import close_index, judge
from validate_sector_etf_signal import START, SPLIT, HALF, END, COST, WIN, bars, break_signals, fail_signals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def build_units(m: dict, ind: dict, stock: dict) -> dict:
    """{(기준, 키): (일봉 배열, 묶음 후보 종목, 이름)} — ETF 기준은 매핑 종목 1개 이상, 섹터 기준은 업종 검증용 종목 5개 이상."""
    names = sector_map._idx_names()
    units = {}
    for key in sorted({v["key"] for v in m.values() if v["basis"] == "ETF"}):
        mem = [c for c, v in m.items() if v["basis"] == "ETF" and v["key"] == key and c in stock]
        a = bars(key)
        if a is not None and mem:
            units[("ETF", key)] = (a, mem, next(v["label"] for v in m.values() if v["key"] == key))
    for key in sorted({ind[c] for c in m if c in ind}):
        mem = [c for c in m if ind.get(c) == key and c in stock]
        a = close_index(mem, stock)
        if a is not None:
            units[("섹터", key)] = (a, mem, sector_map.industry_name(key, names))
    return units


def unit_signals(a: dict, reg: pd.Series, start=START):
    """(종류, 신호일 s, 진입 e, 청산 x) — 9.135 규칙. 같은 종류 보유 중 새 신호는 건너뜀."""
    idx, h, l, c = a["idx"], a["h"], a["l"], a["c"]
    sigs = [("가짜 이탈", r, bk) for r, bk in fail_signals(a)] + [("돌파", s, None) for s in break_signals(a)]
    busy, out = {"가짜 이탈": -1, "돌파": -1}, []
    for kind, s, bk in sorted(sigs, key=lambda z: z[1]):
        e = s + 1
        if idx[s] < start or s <= busy[kind]:
            continue
        rg = reg.get(idx[s])
        if (kind == "가짜 이탈" and rg not in ("횡보·전환", "하락장")) or (kind == "돌파" and rg != "상승장"):
            continue
        if e >= len(c):                                   # 오늘 신호(내일 매수) — 화면용
            out.append((kind, s, e, None, rg))
            continue
        stop, tgt, cap = (l[bk:s + 1].min(), a["H"][bk], 20) if kind == "가짜 이탈" else (c[s] - a["atr"][s], np.inf, 120)
        x = min(e + cap, len(c)) - 1
        for j in range(e, min(e + cap, len(c))):
            if c[j] < stop or (kind == "가짜 이탈" and h[j] >= tgt) or (kind == "돌파" and c[j] < a["ma"][j]):
                x = j
                break
        busy[kind] = x
        out.append((kind, s, e, x, rg))
    return out


def pick(members: list[str], stock: dict, own: dict, kind: str, sig_day, n: int = 3) -> list[tuple[str, bool]]:
    """묶음: ±3거래일 안 같은 신호 낸 종목 먼저, 그다음 120일 수익률 높은 순 — 신호일까지 자료만 쓴다."""
    rows = []
    for mm in members:
        sa = stock[mm]
        i = int(sa["idx"].searchsorted(sig_day, side="right")) - 1
        if i < 1:
            continue
        win = set(sa["idx"][max(i - WIN, 0):i + WIN + 1])
        rows.append((mm, bool(win & own[kind][mm]), sa["c"][i] / sa["c"][max(i - 120, 0)] - 1))
    rows.sort(key=lambda r: (not r[1], -r[2]))
    return [(r[0], r[1]) for r in rows[:n]]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    m, ind = sector_map.load(), sectors()
    stock = {}
    for c in m:
        a = bars(c)
        if a:
            a["reg"] = pd.Series(a["idx"]).map(reg).to_numpy()
            stock[c] = a
    own = {"가짜 이탈": {c: {a["idx"][r] for r, _ in fail_signals(a)} for c, a in stock.items()},
           "돌파": {c: {a["idx"][t] for t in break_signals(a)} for c, a in stock.items()}}
    units = build_units(m, ind, stock)
    print("단위", len(units))

    rows = []
    for (basis, key), (a, mem, label) in units.items():
        idx = a["idx"]
        for kind, s, e, x, rg in unit_signals(a, reg):
            if x is None:
                continue
            d0, d1, n = idx[e], idx[x], x - e
            legs = []
            for mm, sig in pick(mem, stock, own, kind, idx[s], 5):
                sa = stock[mm]
                i0, i1 = sa["idx"].searchsorted(d0), sa["idx"].searchsorted(d1)
                if i0 >= len(sa["c"]) or i1 >= len(sa["c"]) or sa["idx"][i0] != d0 or sa["idx"][i1] != d1:
                    continue
                lo, hi = (START, SPLIT) if d0 < SPLIT else (SPLIT, END)
                ok = (sa["reg"] == rg) & (sa["idx"] >= lo) & (sa["idx"] < hi)
                ok[len(ok) - n - 1:] = False
                ii = np.flatnonzero(ok)
                legs.append((mm, sa["c"][i1] / sa["o"][i0] - 1 - COST, float(np.mean(sa["c"][ii + n] / sa["o"][ii] - 1) - COST) if len(ii) else np.nan))
            if not legs:
                continue
            L = pd.DataFrame(legs, columns=["m", "ret", "ctrl"])
            row = {"basis": basis, "unit": label, "kind": kind, "reg": rg, "entry_date": d0, "exit_date": d1, "hold": n + 1}
            for k in (1, 3, 5):
                row[f"ret{k}"], row[f"ctrl{k}"], row[f"legs{k}"] = L.ret.head(k).mean(), L.ctrl.head(k).mean(), ",".join(L.m.head(k))
            rows.append(row)
    d = pd.DataFrame(rows)
    d["diff"] = d.ret3 - d.ctrl3
    d.to_csv(results_dir() / "sector_package_events.csv", index=False)
    per = lambda q, a_, b_: q[(q.entry_date >= a_) & (q.entry_date < b_)]

    res = {"단위": len(units), "사건": d.kind.value_counts().to_dict()}
    for nm, z in (("가짜 이탈", d[d.kind == "가짜 이탈"]), ("돌파", d[d.kind == "돌파"]), ("합친 것", d)):
        lv = {}
        for pn, a_, b_ in (("앞", START, SPLIT), ("최근", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END)):
            q = per(z, a_, b_)
            lv[pn] = {"건수": len(q), "평균 보유일": round(float(q.hold.mean()), 1), "묶음 거래당": f"{q.ret3.mean():+.2%}", "대조": f"{q.ctrl3.mean():+.2%}",
                      "승률": round(float((q.ret3 > 0).mean()), 3), "수익 배수": pf(q.ret3)}
        res[nm] = {"수준": lv, "묶음 − 대조": judge(z, "diff", rng),
                   "서술 묶음 크기 1 · 3 · 5 (앞 / 최근 차이)": {k: [f"{(per(z, START, SPLIT)[f'ret{k}'] - per(z, START, SPLIT)[f'ctrl{k}']).mean():+.2%}",
                                                            f"{(per(z, SPLIT, END)[f'ret{k}'] - per(z, SPLIT, END)[f'ctrl{k}']).mean():+.2%}"] for k in (1, 3, 5)},
                   "서술 기준별 (앞 / 최근 차이)": {b: [f"{per(g, START, SPLIT)['diff'].mean():+.2%}", f"{per(g, SPLIT, END)['diff'].mean():+.2%}", len(g)]
                                              for b, g in z.groupby("basis")}}

    # 서술: 10년 계좌
    cal = reg.index[reg.index >= START]
    closes = {c: pd.Series(a["c"], index=a["idx"]) for c, a in stock.items()}
    opens = {c: pd.Series(a["o"], index=a["idx"]) for c, a in stock.items()}

    def account(k: int, slots: int):
        by = {dd: g.sort_values("kind") for dd, g in d.groupby("entry_date")}
        cash, open_, eq, done = 1e7, [], [], []
        for day in cal:
            equity = cash + sum(p["amt"] for p in open_)
            g = by.get(day)
            if g is not None:
                for x in g.itertuples():
                    legs = getattr(x, f"legs{k}").split(",")
                    if len(open_) >= slots or any(set(p["legs"]) & set(legs) for p in open_):
                        continue
                    amt = min(equity / slots, cash)
                    if amt < 10000:
                        break
                    cash -= amt
                    open_.append({"amt": amt, "legs": legs, "entry": day, "exit": x.exit_date, "ret": getattr(x, f"ret{k}")})
            v = cash
            for p in open_:
                if day < p["exit"]:
                    q = [closes[c].get(day, np.nan) / opens[c][p["entry"]] for c in p["legs"]]
                    q = [z_ for z_ in q if z_ == z_]
                    v += p["amt"] * (np.mean(q) if q else 1)
                else:
                    v += p["amt"] * (1 + p["ret"])
            eq.append(v)
            for p in [p for p in open_ if p["exit"] <= day]:
                cash += p["amt"] * (1 + p["ret"])
                done.append(p)
                open_.remove(p)
        return pd.Series(eq, index=cal), done

    def stats(eq):
        out = {}
        for pn, a_, b_ in (("앞", START, SPLIT), ("최근", SPLIT, END), ("전체", START, END)):
            q = eq[(eq.index >= a_) & (eq.index < b_)]
            yrs = (q.index[-1] - q.index[0]).days / 365.25
            out[pn] = f"연 {(q.iloc[-1] / q.iloc[0]) ** (1 / yrs) - 1:+.1%} · 낙폭 {(q / q.cummax() - 1).min():.1%}"
        return out

    acc = {}
    for k, slots in ((3, 5), (1, 5), (5, 5), (3, 10)):
        eq, done = account(k, slots)
        acc[f"{k}종목 묶음 · {slots}칸"] = {**stats(eq), "묶음 수": len(done), "연도별": {f"{i.year}": f"{v:+.0%}" for i, v in
                                                                                 (eq.resample("YE").last() / eq.resample("YE").last().shift(1).fillna(1e7) - 1).items()}}
    R = pd.DataFrame({c: closes[c].pct_change() for c in closes}).loc[START:]
    base = (1 + R.mean(axis=1).fillna(0)).cumprod().reindex(cal).ffill()
    acc["같은 790종목 같은 비중 보유"] = stats(base)
    kx = load_bars(LONG_HISTORY, "069500").close.reindex(cal).ffill()
    acc["KODEX 200"] = stats(kx)
    res["서술 10년 계좌"] = acc
    (results_dir() / "sector_package.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
