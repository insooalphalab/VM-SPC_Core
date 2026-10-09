"""790종목 섹터 매핑(ETF 기준 · 섹터 기준)으로 9.135 다시 보기 — docs/검증/05_장세.md 9.136 사전 등록 그대로.

  python scenario/sector_map.py && python scenario/sector_map.py --bars   (먼저)
  python research/validate_sector_basis.py   → results/sector_basis.json · results/sector_basis_events.csv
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
from box_rules import BOX
from reclassify_recent import level_ci
from validate_compression_regime import regime
from validate_industry_action import sectors
from validate_sector_etf_signal import START, SPLIT, HALF, END, COST, ETF_COST, WIN, arrays, bars, break_signals, fail_signals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars


def close_index(members: list[str], stock: dict) -> dict | None:
    """같은 비중 업종 지수 — 종가만 있으므로 고가 = 저가 = 시가 = 종가, 박스 · ATR도 종가로."""
    r = pd.DataFrame({m: pd.Series(stock[m]["c"], index=stock[m]["idx"]).pct_change() for m in members if stock.get(m)})
    if r.shape[1] < 5:
        return None
    r = r.sort_index().loc[r.notna().sum(axis=1) >= 5].mean(axis=1).fillna(0)
    c = (1 + r).cumprod()
    b = pd.DataFrame({"open": c, "high": c, "low": c, "close": c})
    a = arrays(b)
    a["atr"] = c.diff().abs().rolling(14).mean().to_numpy()
    return a


def events(units: dict, stock: dict, own: dict, reg: pd.Series) -> pd.DataFrame:
    rows = []
    for key, (label, a, members) in units.items():
        idx, o, h, l, c = a["idx"], a["o"], a["h"], a["l"], a["c"]
        sigs = [("가짜 이탈", r, bk) for r, bk in fail_signals(a)] + [("돌파", s, None) for s in break_signals(a)]
        busy = {"가짜 이탈": -1, "돌파": -1}
        for kind, s, bk in sorted(sigs, key=lambda z: z[1]):
            e = s + 1
            if e >= len(c) or idx[s] < START or s <= busy[kind]:
                continue
            rg = reg.get(idx[s])
            if (kind == "가짜 이탈" and rg not in ("횡보·전환", "하락장")) or (kind == "돌파" and rg != "상승장"):
                continue
            if kind == "가짜 이탈":
                stop, tgt, cap = l[bk:s + 1].min(), a["H"][bk], 20
            else:
                stop, tgt, cap = c[s] - a["atr"][s], np.inf, 120
            x = min(e + cap, len(c)) - 1
            for j in range(e, min(e + cap, len(c))):
                if c[j] < stop or (kind == "가짜 이탈" and h[j] >= tgt) or (kind == "돌파" and c[j] < a["ma"][j]):
                    x = j
                    break
            busy[kind] = x
            d0, d1, n = idx[e], idx[x], x - e
            win = set(idx[max(s - WIN, 0):s + WIN + 1])
            pm = []
            for m in members:
                sa = stock.get(m)
                if not sa:
                    continue
                i0, i1 = sa["idx"].searchsorted(d0), sa["idx"].searchsorted(d1)
                if i0 >= len(sa["c"]) or i1 >= len(sa["c"]) or sa["idx"][i0] != d0 or sa["idx"][i1] != d1:
                    continue
                ri = sa["reg"]
                lo, hi = (START, SPLIT) if d0 < SPLIT else (SPLIT, END)
                ok = (ri == rg) & (sa["idx"] >= lo) & (sa["idx"] < hi)
                ok[len(ok) - n - 1:] = False
                ii = np.flatnonzero(ok)
                pm.append((sa["c"][i1] / sa["o"][i0] - 1 - COST, bool(win & own[m]["fail" if kind == "가짜 이탈" else "break"]),
                           float(np.mean(sa["c"][ii + n] / sa["o"][ii] - 1) - COST) if len(ii) else np.nan))
            if not pm:
                continue
            pm = pd.DataFrame(pm, columns=["ret", "sig", "ctrl"])
            rows.append({"key": key, "label": label, "kind": kind, "reg": rg, "entry_date": d0, "exit_date": d1, "hold": n + 1,
                         "A": pm.ret.mean(), "B": pm[pm.sig].ret.mean() if pm.sig.any() else np.nan, "nA": len(pm), "nB": int(pm.sig.sum()),
                         "C": c[x] / o[e] - 1 - ETF_COST, "ctrl": pm.ctrl.mean()})
    return pd.DataFrame(rows)


def judge(z: pd.DataFrame, col: str, rng) -> dict:
    per = lambda q, a_, b_: q[(q.entry_date >= a_) & (q.entry_date < b_)]
    z = z.dropna(subset=[col]).assign(R=lambda q: q[col])
    oc = level_ci(per(z, START, SPLIT), rng) if len(per(z, START, SPLIT)) >= 10 else (np.nan,) * 3
    rc = level_ci(per(z, SPLIT, END), rng) if len(per(z, SPLIT, END)) >= 10 else (np.nan,) * 3
    h1, h2 = float(per(z, SPLIT, HALF).R.mean()), float(per(z, HALF, END).R.mean())
    zt = z[z.R <= z.R.quantile(0.99)]
    tr = [float(per(zt, START, SPLIT).R.mean()), float(per(zt, SPLIT, END).R.mean())]
    signs = [oc[0], rc[0], h1, h2, *tr]
    v = ("검증됨" if rc[1] > 0 else "약함") if all(s > 0 for s in signs) else "아님"
    return {"건수 앞 / 최근": [len(per(z, START, SPLIT)), len(per(z, SPLIT, END))], "앞 [CI]": [round(q, 4) for q in oc],
            "최근 [CI]": [round(q, 4) for q in rc], "반쪽": [round(h1, 4), round(h2, 4)], "상위 1% 뺀 앞 / 최근": [round(q, 4) for q in tr], "판정": v}


def levels(z: pd.DataFrame, has_c: bool) -> dict:
    per = lambda q, a_, b_: q[(q.entry_date >= a_) & (q.entry_date < b_)]
    out = {}
    for nm, a_, b_ in (("앞", START, SPLIT), ("최근", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END)):
        q = per(z, a_, b_)
        out[nm] = {"건수": len(q), "평균 보유일": round(float(q.hold.mean()), 1), "A": f"{q.A.mean():+.2%}", "B": f"{q.B.mean():+.2%}",
                   **({"C": f"{q.C.mean():+.2%}"} if has_c else {}), "대조": f"{q.ctrl.mean():+.2%}", "A 승률": round(float((q.A > 0).mean()), 3),
                   "B 있는 사건": int(q.B.notna().sum())}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    m = sector_map.load()
    ind = sectors()
    codes = list(m)
    stock = {}
    for code in codes:
        a = bars(code)
        if a:
            a["reg"] = pd.Series(a["idx"]).map(reg).to_numpy()
            stock[code] = a
    own = {k: {"fail": {a["idx"][r] for r, _ in fail_signals(a)}, "break": {a["idx"][t] for t in break_signals(a)}} for k, a in stock.items()}

    etf_units, sec_units, sec_only = {}, {}, {}
    for key in sorted({v["key"] for v in m.values() if v["basis"] == "ETF"}):
        mem = [c for c, v in m.items() if v["basis"] == "ETF" and v["key"] == key and c in stock]
        a = bars(key)
        if a is not None and len(mem) >= 3:
            etf_units[key] = (next(v["label"] for v in m.values() if v["key"] == key), a, mem)
    names = sector_map._idx_names()
    for key in sorted({ind[c] for c in codes if c in ind}):
        mem = [c for c in codes if ind.get(c) == key and c in stock]
        a = close_index(mem, stock)
        if a is not None:
            sec_units[key] = (sector_map.industry_name(key, names), a, mem)
            only = [c for c in mem if m[c]["basis"] == "섹터"]
            if len(only) >= 3:
                sec_only[key] = (sec_units[key][0], a, only)
    print("ETF 기준 단위", len(etf_units), "섹터 기준 단위", len(sec_units), "(섹터 기준 종목만 묶음", len(sec_only), ")")

    res = {"ETF 기준 단위": len(etf_units), "섹터 기준 단위": len(sec_units)}
    allev = []
    for basis, units, has_c in (("ETF 기준", etf_units, True), ("섹터 기준", sec_units, False), ("서술: 섹터 기준 종목만", sec_only, False)):
        d = events(units, stock, own, reg).assign(basis=basis)
        allev.append(d)
        out = {"사건": d.kind.value_counts().to_dict()}
        for kind in ("가짜 이탈", "돌파"):
            z = d[d.kind == kind].assign(**{"A−대조": lambda q: q.A - q.ctrl, "B−A": lambda q: q.B - q.A, "A−C": lambda q: q.A - q.C, "B−C": lambda q: q.B - q.C})
            out[kind] = {"수준": levels(z, has_c), "H1 A − 대조": judge(z, "A−대조", rng), "B − A": judge(z, "B−A", rng),
                         **({"서술 A − ETF": judge(z, "A−C", rng), "서술 B − ETF": judge(z, "B−C", rng)} if has_c else {})}
        res[basis] = out
    pd.concat(allev).to_csv(results_dir() / "sector_basis_events.csv", index=False)
    (results_dir() / "sector_basis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
