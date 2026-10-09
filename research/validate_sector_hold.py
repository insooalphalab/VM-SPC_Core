"""9.224 박스 상단 돌파 뒤 보유 성과를 섹터 흐름이 가르는가 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_sector_hold.py   → results/sector_hold.json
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
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from validate_industry_action import sectors
from validate_sector_basis import close_index
from validate_sector_etf_signal import WIN, bars, break_signals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, MAXH = 20, 120
S2_CUT, S3_CUT = [0.0, 0.05, 0.10], [0.05, 0.15]
S2_N, S3_N = ["<0", "0–5%", "5–10%", "≥10%"], ["<5%p", "5–15%p", "≥15%p"]


def units(m, ind) -> dict:
    stock = {c: bars(c) for c in m}
    out = {}
    for key in {v["key"] for v in m.values() if v["basis"] == "ETF"}:
        a = bars(key)
        if a is not None:
            out[("ETF", key)] = a
    for key in {ind[c] for c in m if c in ind}:
        a = close_index([c for c in m if ind.get(c) == key], stock)
        if a is not None:
            out[("섹터", key)] = a
    for a in out.values():
        a["ma50"] = pd.Series(a["c"]).rolling(50).mean().to_numpy()
        a["brk"] = set(break_signals(a))
    return out


def collect(reg, m, ind, U) -> pd.DataFrame:
    rows = []
    for code, v in m.items():
        u = U.get((v["basis"], v["key"] if v["basis"] == "ETF" else ind.get(code)))
        b = load_bars(LONG_HISTORY, code)
        if u is None or b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c = (b[k].to_numpy(float) for k in ("open", "high", "close"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 61):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            k = int(u["idx"].searchsorted(idx[t]))
            if k < 90 or k >= len(u["idx"]) or u["idx"][k] != idx[t] or not np.isfinite(u["ma50"][k]):
                continue
            last, e = t, t + 1
            j = next((q for q in range(e, min(e + MAXH, n - 1)) if c[q] < ma50[q]), min(e + MAXH, n - 1) - 1)
            peak = np.maximum.accumulate(h[e:e + 20])
            d50 = c[t] / ma50[t] - 1
            sg = u["c"][k] / u["ma50"][k] - 1
            rows.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "basis": v["basis"], "D": d50,
                         "S1": any(q in u["brk"] for q in range(max(k - WIN, 0), k + WIN + 1)), "S2": sg, "S3": d50 - sg,
                         "H2": (o[j + 1] if j + 1 < n else c[j]) / o[e] - 1, "dd20": float((c[e:e + 20] / peak - 1).min())})
    return pd.DataFrame(rows)


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        out[pn] = {"n": 0} if not len(d) else {"n": int(len(d)), "H2 평균%": round(float(d.H2.mean() * 100), 2), "H2 중앙%": round(float(d.H2.median() * 100), 2),
                                                "상승 비율": round(float((d.H2 > 0).mean()), 3), "꼬리(≥+20%) 비율": round(float((d.H2 >= 0.20).mean()), 3),
                                                "되돌림 중앙%": round(float(d.dd20.median() * 100), 1)}
    return out


def frame(x):
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x.H2 * 100})


def analyze(x: pd.DataFrame, rng) -> dict:
    out = {"n": int(len(x))}
    out["S1 섹터 동반 돌파"] = {"동반": stat(x[x.S1]), "단독": stat(x[~x.S1]), "동반 − 단독": judge_diff(frame(x[x.S1]), frame(x[~x.S1]), rng)}
    b2 = np.searchsorted(S2_CUT, x.S2, side="right")
    out["S2 섹터 50일선 이격"] = {nm: stat(x[b2 == i]) for i, nm in enumerate(S2_N)}
    out["S2 섹터 50일선 이격"]["≥5% − <0"] = judge_diff(frame(x[b2 >= 2]), frame(x[b2 == 0]), rng)
    b3 = np.searchsorted(S3_CUT, x.S3, side="right")
    out["S3 섹터 대비 상대 이격"] = {nm: stat(x[b3 == i]) for i, nm in enumerate(S3_N)}
    out["S3 섹터 대비 상대 이격"]["<5%p − ≥15%p"] = judge_diff(frame(x[b3 == 0]), frame(x[b3 == 2]), rng)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    m, ind = sector_map.load(), sectors()
    U = units(m, ind)
    ev = collect(regime(), m, ind, U)
    print("사건", len(ev), "섹터 단위", len(U), flush=True)
    res = {"사건": int(len(ev)), "동반 비율": round(float(ev.S1.mean()), 3), "집합": {}}
    for rg in ("횡보·전환", "상승장", "하락장"):
        x = ev[ev.reg == rg]
        res["집합"][f"{rg} · 전체"] = analyze(x, rng)
        res["집합"][f"{rg} · 이격 ≥ 20%"] = analyze(x[x.D >= 0.20], rng)
        for sn in (f"{rg} · 전체", f"{rg} · 이격 ≥ 20%"):
            a = res["집합"][sn]
            print(sn, a["n"], a["S1 섹터 동반 돌파"]["동반 − 단독"].get("판정"), a["S2 섹터 50일선 이격"]["≥5% − <0"].get("판정"),
                  a["S3 섹터 대비 상대 이격"]["<5%p − ≥15%p"].get("판정"), flush=True)
    (results_dir() / "sector_hold.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
