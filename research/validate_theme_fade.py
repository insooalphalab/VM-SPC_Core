"""9.255 테마 급등 뒤 "열기 식음" 체크리스트 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_theme_fade.py                    → results/theme_fade.json (섹터 ETF 기준 묶음 30개, 주)
  python research/validate_theme_fade.py --with-industry    → results/theme_fade_all.json (거래소 업종 묶음 포함 53개, 보조)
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

import sector_map
from client import dart_dir
from rejudge_top_rules import judge_diff
from validate_compression_regime import regime
from validate_factor_shape import panel
from validate_fail_doe_market import START
from validate_industry_action import sectors
from v2_config import results_dir

KS = (3, 1, 5, 10)
HS = (5, 10, 20)
REGS = ("전체", "상승장", "횡보·전환", "하락장")
SIG = ("S1", "S2", "S3", "S5", "S7")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    P = panel()
    C, V = P["close"], P["vol"]
    idx = C.index
    R = C.pct_change()
    T = C * V
    m, ind = sector_map.load(), sectors()
    ALL = "--with-industry" in sys.argv                     # 보조: 거래소 업종 묶음까지
    key = lambda c: (f"E{m[c]['key']}" if m.get(c) and m[c]["basis"] == "ETF" else (ind.get(c) if ALL else None))
    groups = {}
    for c in C.columns:
        k = key(c)
        if k:
            groups.setdefault(k, []).append(c)
    groups = {k: v for k, v in groups.items() if len(v) >= 5}
    fut = {h: C.shift(-h) / C - 1 for h in HS}
    mkt = {h: fut[h].mean(axis=1) for h in HS}
    # DART 공시 날짜(종목별)
    dis = []
    for f, col in (("events.csv", "rcept_dt"), ("prelim.csv", "rcept_dt"), ("retire.csv", "rcept_dt")):
        p = dart_dir() / f
        if p.exists():
            x = pd.read_csv(p, dtype=str)
            dis.append(x[["stock_code", col]].rename(columns={col: "d"}))
    dis = pd.concat(dis)
    dis["d"] = pd.to_datetime(dis.d, format="%Y%m%d", errors="coerce")
    dis_by = {k: set(g.d.dropna()) for k, g in dis.groupby("stock_code")}
    rows = []
    for gk, mem in groups.items():
        r, c, tv = R[mem], C[mem], T[mem]
        med = r.median(axis=1)
        upr = (r > 0).sum(axis=1) / r.notna().sum(axis=1)
        surge = (med >= 0.03) & (upr >= 0.70) & (idx >= START)
        last = -10 ** 9
        for t in np.flatnonzero(surge.to_numpy()):
            if t - last < 20 or t + max(KS) + max(HS) + 1 >= len(idx) or t < 1:
                continue
            last = t
            rt = r.iloc[t].dropna()
            if rt.empty:
                continue
            lead = rt.idxmax()
            lag = rt[rt < rt.median()].index
            for k in KS:
                d = t + k
                cl = C[lead].iloc[t - 1:d + 1].to_numpy()
                peak = np.nanmax(C[lead].iloc[t:d + 1].to_numpy())
                gain = peak - cl[0]
                keep = (C[lead].iloc[d] - cl[0]) / gain if gain > 0 else np.nan

                def sigs(dd):
                    tl = T[lead].iloc[dd - 2:dd + 1].mean() / T[lead].iloc[t] if T[lead].iloc[t] > 0 else np.nan
                    tt = tv.iloc[dd - 2:dd + 1].sum(axis=1).mean() / tv.iloc[t].sum() if tv.iloc[t].sum() > 0 else np.nan
                    pk = np.nanmax(C[lead].iloc[t:dd + 1].to_numpy())
                    g2 = pk - cl[0]
                    kp = (C[lead].iloc[dd] - cl[0]) / g2 if g2 > 0 else np.nan
                    return {"S1": kp < 0.5, "S2": tl <= 0.5, "S3": tt <= 0.5, "S5": upr.iloc[dd - 2:dd + 1].mean() < 0.5}

                s_d = sigs(d)
                s_p = sigs(d - 1) if d - 1 > t else {q: False for q in s_d}
                lr = C[lead].iloc[d] / C[lead].iloc[t - 1] - 1
                cr = c.iloc[d] / c.iloc[t - 1] - 1
                over = cr[lag][cr[lag] > lr] if len(lag) else pd.Series(dtype=float)
                newmat = any(dt in dis_by.get(s, ()) for s in mem for dt in idx[t + 1:d + 1])
                row = {"theme": gk, "code": lead, "k": k, "entry_date": idx[d], "reg": reg.get(idx[d]), "keep": keep,
                       **s_d, "S4": len(over) > 0, "S6": newmat, "S7": any(s_d[q] and s_p[q] for q in ("S1", "S2", "S3", "S5"))}
                row["score"] = int(sum(bool(s_d[q]) for q in ("S1", "S2", "S3", "S5")))
                for h in HS:
                    row[f"L{h}"] = (fut[h][lead].iloc[d] - mkt[h].iloc[d]) * 100
                    row[f"T{h}"] = (fut[h][mem].iloc[d].mean() - mkt[h].iloc[d]) * 100
                    row[f"G{h}"] = ((fut[h][over.idxmax()].iloc[d] - fut[h][lead].iloc[d]) * 100) if len(over) else np.nan
                rows.append(row)
    d = pd.DataFrame(rows)
    tag = "_all" if ALL else ""
    d.to_csv(results_dir() / f"theme_fade_events{tag}.csv", index=False)
    print("테마", len(groups), "급등 사건", int((d.k == 3).sum()), "장세", d[d.k == 3].reg.value_counts().to_dict(), flush=True)
    fr = lambda x, col: pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x[col]}).dropna(subset=["R"])
    res = {"테마 수": len(groups), "사건(k=3)": int((d.k == 3).sum())}
    for k in KS:
        x0 = d[d.k == k]
        for rg in REGS:
            x = x0 if rg == "전체" else x0[x0.reg == rg]
            cell = {"n": int(len(x))}
            for s in SIG + ("S6",):
                on, off = x[x[s].astype(bool)], x[~x[s].astype(bool)]
                a, b = (on, off) if s == "S6" else (off, on)
                cell[s] = {"켜짐 비율": round(float(x[s].astype(bool).mean()), 3) if len(x) else None,
                           **{f"대장 {h}일": judge_diff(fr(a, f"L{h}"), fr(b, f"L{h}"), rng) for h in (10, 20)},
                           "테마 10일": judge_diff(fr(a, "T10"), fr(b, "T10"), rng)}
            hi, lo = x[x.score >= 3], x[x.score == 0]
            cell["식음 점수 0 − 3·4 (대장 10일)"] = judge_diff(fr(lo, "L10"), fr(hi, "L10"), rng)
            cell["점수별 대장 10일 평균"] = {int(s): round(float(g.L10.mean()), 2) for s, g in x.groupby("score")}
            s4 = x[x.S4.astype(bool)]
            cell["S4 후발주 − 대장 10일"] = {"n": int(len(s4)), "평균": round(float(s4.G10.mean()), 2) if len(s4) else None}
            res[f"k={k} | {rg}"] = cell
            if k == 3 or rg == "전체":
                line = " · ".join(f"{s} {cell[s]['켜짐 비율']} {cell[s]['대장 10일']['앞']}/{cell[s]['대장 10일']['최근']} {cell[s]['대장 10일']['판정']}" for s in SIG + ("S6",))
                q = cell["식음 점수 0 − 3·4 (대장 10일)"]
                print(f"k={k} {rg} n={len(x)} | {line} | 점수 0−3·4 {q['앞']}/{q['최근']} {q['판정']} {cell['점수별 대장 10일 평균']} | 후발주−대장 {cell['S4 후발주 − 대장 10일']}", flush=True)
    (results_dir() / f"theme_fade{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
