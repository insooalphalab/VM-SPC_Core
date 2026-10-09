"""가짜 이탈 × 펀더멘털 — 영업이익 방어 · 훼손, PBR 5년 밴드 하단(공시일 기준) — docs/검증/03_가짜이탈.md 9.121 사전 등록 그대로.

  python research/validate_fail_fundamental.py   → results/fail_fundamental.json  (먼저 validate_fail_refined.py)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_rebreakout as vr
from build_winrate_table import pf
from client import dart_dir
from growth import table
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
T = 0.15


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "fail_refined_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    ev = ev[(ev.depth >= 0.035) & (ev.stay <= 3)].assign(code=lambda z: z.code.str.zfill(6))
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    op = table(fin, "op")
    funda = stock_fundamentals(fin)
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        f = funda.get(code, {})
        pbr_s = per_s = None
        if "eq" in f:
            eq = _asof(f["eq"], "equity", b.index)
            pbr_s = (b["close"] / eq.where(eq > 0))
        if "ni" in f:
            ni = _asof(f["ni"], "ttm", b.index)
            per_s = (b["close"] / ni.where(ni > 0))
        ot = op.get(code)
        for _, x in g.iterrows():
            e = int(b.index.searchsorted(x.entry_date))
            if e >= len(b) or b.index[e] != x.entry_date:
                continue
            bday = b.index[max(0, e - 1 - int(x.stay))]               # 이탈일
            row = {**x.to_dict(), "fund": np.nan, "pbr_low": np.nan, "per_low": np.nan}
            if ot is not None:
                known = ot[ot.rcept < bday]
                if not known.empty:
                    k = int(known.index.max())
                    cur = known.at[k, "value"]
                    prev = known["value"].get(k - 4)
                    if pd.notna(cur) and prev is not None and pd.notna(prev):
                        if cur > 0 and (prev <= 0 or cur / prev - 1 >= 0.20):
                            row["fund"] = "방어"
                        elif cur <= 0 or (prev > 0 and cur / prev - 1 <= -0.20):
                            row["fund"] = "훼손"
                        else:
                            row["fund"] = "중간"
            i = b.index.get_loc(bday)
            for nm, ser in (("pbr_low", pbr_s), ("per_low", per_s)):
                if ser is not None:
                    w = ser.iloc[max(0, i - 1250):i + 1].dropna()
                    if len(w) >= 250 and pd.notna(ser.iloc[i]):
                        row[nm] = float((w <= ser.iloc[i]).mean() <= 0.10)
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "fail_fundamental_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    excl = lambda q: q[1] > 0 or q[2] < 0

    def comp(a, b_):
        o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng) if min(len(per(a, OLD, SPLIT)), len(per(b_, OLD, SPLIT))) >= 30 else (np.nan,) * 3
        r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng) if min(len(per(a, SPLIT, END)), len(per(b_, SPLIT, END))) >= 30 else (np.nan,) * 3
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        if not (np.isfinite(o_[0]) and np.isfinite(r2[0])):
            v_ = "표본 부족"
        elif abs(r2[0]) >= T and abs(o_[0]) >= T and np.sign(o_[0]) == np.sign(r2[0]) and excl(o_) and excl(r2):
            v_ = "검증됨"
        elif abs(r2[0]) >= T and excl(r2) and np.sign(h1) == np.sign(h2) == np.sign(r2[0]):
            v_ = "최근경향"
        else:
            v_ = "아님"
        return {"차이 앞 [CI]": [round(q, 2) for q in o_], "차이 최근 [CI]": [round(q, 2) for q in r2], "반쪽": [round(h1, 2), round(h2, 2)], "판정": v_}

    desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                      "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None,
                      "깊이 중앙": f"{g.depth.median():.1%}" if len(g) else None}
    res = {"사건(현행 룰)": len(d), "실적 자료 있음": int(d.fund.notna().sum()), "PBR 자료 있음": int(d.pbr_low.notna().sum())}
    for nm, x in (("주: 횡보·전환 + 하락장", d[d.reg.isin(["횡보·전환", "하락장"])]), ("서술: 횡보·전환", d[d.reg == "횡보·전환"]),
                  ("서술: 하락장", d[d.reg == "하락장"]), ("서술: 상승장", d[d.reg == "상승장"])):
        out = {"실적 묶음": {k: desc(g) for k, g in x.groupby("fund")},
               "① 방어 − 훼손": comp(x[x.fund == "방어"], x[x.fund == "훼손"]),
               "PBR 밴드 하단 / 나머지": [desc(x[x.pbr_low == 1]), desc(x[x.pbr_low == 0])],
               "② PBR 밴드 하단 − 나머지": comp(x[x.pbr_low == 1], x[x.pbr_low == 0]),
               "서술: PER 밴드 하단 − 나머지": comp(x[x.per_low == 1], x[x.per_low == 0])}
        if nm.startswith("주"):
            strata = {}
            for lab, m in (("깊이 3.5–6%", x.depth < 0.06), ("깊이 ≥ 6%", x.depth >= 0.06)):
                y = x[m]
                strata[lab] = {"① 방어 − 훼손": comp(y[y.fund == "방어"], y[y.fund == "훼손"])["차이 최근 [CI]"],
                               "① 앞": comp(y[y.fund == "방어"], y[y.fund == "훼손"])["차이 앞 [CI]"],
                               "② 밴드 하단 − 나머지 앞 / 최근": [comp(y[y.pbr_low == 1], y[y.pbr_low == 0])["차이 앞 [CI]"][0],
                                                            comp(y[y.pbr_low == 1], y[y.pbr_low == 0])["차이 최근 [CI]"][0]]}
            out["겹침 확인(깊이 층별)"] = strata
        res[nm] = out
    try:
        from sector import load_reports
        rep = load_reports()
        rep = rep[rep.dir.isin(["up", "down"])]
        x = d[d.entry_date >= pd.Timestamp("2025-08-01")].copy()
        tilt = []
        for _, z in x.iterrows():
            g = rep[(rep.code == z.code) & (rep.date < z.entry_date) & (rep.date >= z.entry_date - pd.Timedelta(days=60))]
            tilt.append(int((g.dir == "up").sum() - (g.dir == "down").sum()))
        x["tilt"] = tilt
        res["서술: 리포트 60일 상향 − 하향(2025-08–)"] = {"≥ +2": desc(x[x.tilt >= 2]), "−1 ~ +1": desc(x[x.tilt.abs() <= 1]), "≤ −2": desc(x[x.tilt <= -2])}
    except Exception as e:
        res["서술: 리포트"] = f"생략: {e}"
    (results_dir() / "fail_fundamental.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
