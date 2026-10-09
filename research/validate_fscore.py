"""9.244 피오트로스키 F-Score · 9.245 발생액 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.
자료는 dart_events/collect_extra.py --fullfs 로 먼저 모은다(data/_dart/fs_full.csv).

  python research/validate_fscore.py   → results/fscore.json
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

from client import dart_dir
from validate_calendar import year_ci
from validate_disclosure_events import Fwd, nxt
from validate_factor_shape import panel
from valuation import _asof, stock_fundamentals
from v2_config import results_dir

HS = (60, 120, 250)


def scores(fs: pd.DataFrame) -> pd.DataFrame:
    fs = fs[fs.account != "none"]
    cur = fs.pivot_table(index=["stock_code", "year"], columns="account", values="amount", aggfunc="first")
    prv = fs.pivot_table(index=["stock_code", "year"], columns="account", values="prev", aggfunc="first")
    dt = fs.groupby(["stock_code", "year"]).rcept_dt.max()
    d = cur.join(prv, rsuffix="_p").join(dt)
    for k in ("gp", "gp_p"):
        if k not in d:
            d[k] = np.nan
    d["gp"] = d.gp.fillna(d.get("rev") - d.get("cogs"))
    d["gp_p"] = d.gp_p.fillna(d.get("rev_p") - d.get("cogs_p"))
    d = d.dropna(subset=["ni", "cfo", "assets", "assets_p", "ca", "cl", "rcept_dt"])
    roa, roa_p = d.ni / d.assets, d.ni_p / d.assets_p
    lev, lev_p = d.ncl / d.assets, d.ncl_p / d.assets_p
    cr, cr_p = d.ca / d.cl, d.ca_p / d.cl_p
    gm, gm_p = d.gp / d.rev, d.gp_p / d.rev_p
    at, at_p = d.rev / d.assets, d.rev_p / d.assets_p
    sig = pd.DataFrame({"f1": d.ni > 0, "f2": d.cfo > 0, "f3": roa > roa_p, "f4": d.cfo > d.ni, "f5": lev.fillna(0) < lev_p.fillna(0),
                        "f6": cr > cr_p, "f7": d.cap <= d.cap_p * 1.0001, "f8": gm > gm_p, "f9": at > at_p})
    d["F"] = sig.sum(axis=1)
    d["accr"] = (d.ni - d.cfo) / ((d.assets + d.assets_p) / 2)
    return d.reset_index()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    fs = pd.read_csv(dart_dir() / "fs_full.csv", dtype={"stock_code": str, "rcept_dt": str})
    d = scores(fs)
    P = panel()
    F = Fwd(P)
    idx = F.idx
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda = stock_fundamentals(fin)
    rows = []
    for x in d.itertuples():
        e = nxt(idx, pd.to_datetime(x.rcept_dt, format="%Y%m%d"))
        if e >= len(idx) or x.stock_code not in F.cols:
            continue
        r = {"code": x.stock_code, "form_year": idx[e].year, "entry_date": idx[e], "F": int(x.F), "accr": x.accr, "ni": x.ni, "cfo": x.cfo}
        for h in HS:
            r[f"ex{h}"] = F.ex(x.stock_code, e, e + h - 1) if e + h - 1 < len(idx) else np.nan
        f = funda.get(x.stock_code, {})
        r["pbr_pct"] = np.nan
        if "eq" in f:
            c = P["close"][x.stock_code]
            eq = _asof(f["eq"], "equity", c.index)
            pb = (c / eq.where(eq > 0)).iloc[max(0, e - 1250):e].dropna()
            if len(pb) >= 250:
                r["pbr_pct"] = float((pb <= pb.iloc[-1]).mean())
        rows.append(r)
    ev = pd.DataFrame(rows)
    ev = ev[ev.form_year >= 2016]
    print("형성", len(ev), "해별", ev.form_year.value_counts().sort_index().to_dict(), "F 분포", ev.F.value_counts().sort_index().to_dict(), flush=True)
    ev["acc_p"] = ev.groupby("form_year").accr.rank(pct=True)

    def by_year(a: pd.DataFrame, b: pd.DataFrame | None, h: str) -> dict:
        ya = a.groupby("form_year")[h].mean()
        yb = b.groupby("form_year")[h].mean() if b is not None else ev.groupby("form_year")[h].mean()
        dd = (ya - yb).dropna()
        return {"연도별 차이": {int(k): round(float(v), 2) for k, v in dd.items()}, "평균 · CI": year_ci(dd.tolist(), rng),
                "앞(2016–2021)": round(float(dd[dd.index <= 2021].mean()), 2) if (dd.index <= 2021).any() else None,
                "최근(2022–)": round(float(dd[dd.index >= 2022].mean()), 2) if (dd.index >= 2022).any() else None,
                "n": [int(len(a)), int(len(b)) if b is not None else int(len(ev))]}

    res = {"형성 n": int(len(ev))}
    sets = {
        "9.244 F 높음(8–9) − 낮음(0–3)": (ev[ev.F >= 8], ev[ev.F <= 3]),
        "9.244 보조 PBR 5년 하위 20% 안 F 높음 − 낮음": (ev[(ev.pbr_pct <= 0.2) & (ev.F >= 8)], ev[(ev.pbr_pct <= 0.2) & (ev.F <= 3)]),
        "9.244 보조 PBR 하위 20% ∧ F 높음 − 전체": (ev[(ev.pbr_pct <= 0.2) & (ev.F >= 8)], None),
        "9.245 발생액 하위 20%(현금 > 이익) − 상위 20%": (ev[ev.acc_p <= 0.2], ev[ev.acc_p >= 0.8]),
        "9.245 보조 적자 ∧ 현금 + − 전체": (ev[(ev.ni < 0) & (ev.cfo > 0)], None),
        "9.245 보조 흑자 ∧ 현금 − − 전체": (ev[(ev.ni > 0) & (ev.cfo < 0)], None),
    }
    for nm, (a, b) in sets.items():
        res[nm] = {f"ex{h}": by_year(a, b, f"ex{h}") for h in HS}
        m = res[nm]["ex120"]
        print(nm, m["n"], "120일", m["평균 · CI"], "앞", m["앞(2016–2021)"], "최근", m["최근(2022–)"], "| 60일", res[nm]["ex60"]["평균 · CI"], flush=True)
    ic = ev.groupby("form_year").apply(lambda g: g.F.rank().corr(g.ex120.rank())).dropna()
    res["9.244 F – 120일 순위 상관(해별)"] = {"평균 · CI": year_ci(ic.tolist(), rng), "해별": {int(k): round(float(v), 3) for k, v in ic.items()}}
    print("F 순위 상관", res["9.244 F – 120일 순위 상관(해별)"]["평균 · CI"], flush=True)
    (results_dir() / "fscore.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
