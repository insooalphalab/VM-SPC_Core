"""9.204 박스 10분할 진입 높이별 성과(손절 박스 하단 × 0.98) — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_box_decile.py   → results/fail_box_decile.json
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

import validate_box as vb
from box_rules import BOX
from rejudge_top_rules import judge, judge_diff, pf
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HOLD, MAX_STAY, MIN_DEPTH, RECOVER, REGS, SPLIT, START, clean
from validate_fail_stop_hold import sim_hold
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SHRINK, LAG, WAIT, STOP_K = 0.7, 20, 10, 0.98
KS = range(10)


def collect(reg):
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        Hs, Ls = b["high"].rolling(BOX).max().shift(1), b["low"].rolling(BOX).min().shift(1)
        W = (Hs / Ls - 1).to_numpy()
        H, L = Hs.to_numpy(), Ls.to_numpy()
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
            res = sim_hold(o, h, l, c, e, stop, tgt, None)
            busy, depth, stay = e + HOLD, 1 - stop / Lb, r - bb
            rg = reg.get(idx[r])
            if rg in REGS and depth >= MIN_DEPTH and stay <= MAX_STAY and res[1] > e - 1:
                sq = bool(W[bb] <= SHRINK * W[bb - LAG]) if np.isfinite(W[bb]) and np.isfinite(W[bb - LAG]) else None
                row = {"code": code, "rec_date": idx[r], "entry_date": idx[e], "reg": rg, "sq": sq, "sp": max(1 - stop / o[e], 0.01),
                       "net": res[0] - vb.COST, "exit": res[2]}
                s = Lb * STOP_K
                for kk in KS:
                    lvl = Lb + kk / 10 * (Hb - Lb)
                    t = None
                    for k in range(r, min(r + 1 + WAIT, n - 1)):
                        if k > r and l[k] <= s:
                            break
                        if c[k] >= lvl:
                            t = k
                            break
                    if t is not None and s < o[t + 1] < tgt:
                        mr = sim_hold(o, h, l, c, t + 1, s, tgt, None)
                        row[f"d{kk}"], row[f"sp{kk}"], row[f"n{kk}"], row[f"x{kk}"] = idx[t + 1], max(1 - s / o[t + 1], 0.01), mr[0] - vb.COST, mr[2]
                rows.append(row)
            bb = r + 1
    return pd.DataFrame(rows)


def stat(x, dcol, ncol, scol, ecol):
    out = {}
    for pn, d in (("앞", x[x[dcol] < SPLIT]), ("최근", x[x[dcol] >= SPLIT])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        r = d[ncol] / d[scol]
        out[pn] = {"n": int(len(d)), "순수익%": round(float(d[ncol].mean() * 100), 2), "R": round(float(r.mean()), 2), "승률": round(float((r > 0).mean()), 3),
                   "PF": pf(r), "손절률": round(float(d[ecol].str.contains("손절").mean()), 3), "목표률": round(float(d[ecol].str.contains("목표").mean()), 3),
                   "평균 손절 거리%": round(float(d[scol].mean() * 100), 2)}
    return out


def frame(x, dcol, ncol, scol, pct=False):
    return pd.DataFrame({"code": x.code, "entry_date": x[dcol], "sp": x[scol], "R": x[ncol] * 100 if pct else x[ncol] / x[scol]})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ref = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str}, parse_dates=["rec_date", "entry_date"])
    m = ev.merge(ref[["code", "rec_date", "net"]], on=["code", "rec_date"], suffixes=("", "_ref"))
    diff = float((m.net - m.net_ref).abs().max())
    print("사건", len(ev), "참조", len(ref), "일치", len(m), "최대 차이", round(diff, 6), flush=True)
    ns = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(ns, on=["code", "rec_date"], how="left")
    res = {"사건": int(len(ev)), "참조 일치": [len(m), len(ref), round(diff, 6)], "칸": {}}
    cells = {"주: 횡보·전환 비대량 · 응축": (ev.reg == "횡보·전환") & (ev.ns < 20) & (ev.sq == True),
             "참고: 횡보·전환 비대량 · 비응축": (ev.reg == "횡보·전환") & (ev.ns < 20) & (ev.sq == False),
             "참고: 하락장 비대량 · 응축": (ev.reg == "하락장") & (ev.ns < 20) & (ev.sq == True)}
    for cn, mk in cells.items():
        x = ev[mk].reset_index(drop=True)
        cur, cur_p = frame(x, "entry_date", "net", "sp"), frame(x, "entry_date", "net", "sp", True)
        d = {"n": int(len(x)), "현행 진입(전체)": {"통계": stat(x, "entry_date", "net", "sp", "exit"), "판정": judge(cur, rng)}, "k": {}}
        for kk in KS:
            y = x[x[f"d{kk}"].notna()] if f"d{kk}" in x else x.iloc[:0]
            a = (f"d{kk}", f"n{kk}", f"sp{kk}")
            d["k"][f"{kk * 10}%"] = {"진입 비율": round(float(len(y) / len(x)), 3), "통계": stat(y, *a, f"x{kk}"), "판정": judge(frame(y, *a), rng),
                                    "− 현행 R": judge_diff(frame(y, *a), cur, rng), "− 현행 순수익%": judge_diff(frame(y, *a, True), cur_p, rng)}
        res["칸"][cn] = d
        print(cn, {k: (v["판정"].get("판정"), v["− 현행 R"].get("판정")) for k, v in d["k"].items()}, flush=True)
    (results_dir() / "fail_box_decile.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
