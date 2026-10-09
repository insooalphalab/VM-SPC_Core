"""9.205 가짜 이탈 복귀 뒤 박스 20% 매수 · 80% 익절 · 0% 손절 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_box_2080.py   → results/fail_box_2080.json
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

SHRINK, LAG, WAIT, BUY, TAKE = 0.7, 20, 10, 0.2, 0.8


def sim_limit(o, h, l, c, k, px, stop, tgt):
    if l[k] <= stop:
        return stop / px - 1, k, "손절"
    for j in range(k + 1, min(k + HOLD, len(c))):
        if o[j] <= stop:
            return o[j] / px - 1, j, "시가 갭 손절"
        if o[j] >= tgt:
            return o[j] / px - 1, j, "시가 갭 목표"
        if l[j] <= stop:
            return stop / px - 1, j, "손절"
        if h[j] >= tgt:
            return tgt / px - 1, j, "목표"
    j = min(k + HOLD, len(c)) - 1
    return c[j] / px - 1, j, "20일 만기"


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
                p20, p80 = Lb + BUY * (Hb - Lb), Lb + TAKE * (Hb - Lb)
                t = None
                for k in range(r, min(r + 1 + WAIT, n - 1)):
                    if k > r and l[k] <= Lb:
                        break
                    if c[k] >= p20:
                        t = k
                        break
                if t is not None and Lb < o[t + 1] < p80:
                    g = sim_hold(o, h, l, c, t + 1, Lb, p80, None)
                    row.update({"a_date": idx[t + 1], "a_sp": max(1 - Lb / o[t + 1], 0.01), "a_net": g[0] - vb.COST, "a_exit": g[2]})
                for k in range(r + 1, min(r + 1 + WAIT, n)):
                    if o[k] <= Lb:
                        break
                    px = o[k] if o[k] <= p20 else (p20 if l[k] <= p20 else None)
                    if px is None:
                        continue
                    g = sim_limit(o, h, l, c, k, px, Lb, p80)
                    row.update({"b_date": idx[k], "b_sp": max(1 - Lb / px, 0.01), "b_net": g[0] - vb.COST, "b_exit": g[2]})
                    break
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
        yrs = max((d[dcol].max() - d[dcol].min()).days / 365.25, 1e-9)
        out[pn] = {"n": int(len(d)), "연평균 건수": round(len(d) / yrs, 1), "순수익%": round(float(d[ncol].mean() * 100), 2), "합계 순수익%": round(float(d[ncol].sum() * 100), 1),
                   "R": round(float(r.mean()), 2), "승률": round(float((r > 0).mean()), 3), "PF": pf(r),
                   "손절률": round(float(d[ecol].str.contains("손절").mean()), 3), "목표률": round(float(d[ecol].str.contains("목표").mean()), 3),
                   "만기율": round(float(d[ecol].str.contains("만기").mean()), 3), "평균 손절 거리%": round(float(d[scol].mean() * 100), 2)}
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
    base = (ev.ns < 20)
    cells = {"주: 횡보·전환 비대량": base & (ev.reg == "횡보·전환"),
             "참고: 횡보·전환 비대량 · 응축": base & (ev.reg == "횡보·전환") & (ev.sq == True),
             "참고: 횡보·전환 비대량 · 비응축": base & (ev.reg == "횡보·전환") & (ev.sq == False),
             "참고: 하락장 비대량": base & (ev.reg == "하락장")}
    for cn, mk in cells.items():
        x = ev[mk].reset_index(drop=True)
        cur, cur_p = frame(x, "entry_date", "net", "sp"), frame(x, "entry_date", "net", "sp", True)
        d = {"n": int(len(x)), "현행 진입(전체)": {"통계": stat(x, "entry_date", "net", "sp", "exit"), "판정": judge(cur, rng), "판정 순수익%": judge(cur_p, rng)}}
        for nm, p in (("가 종가 확인", "a"), ("나 지정가", "b")):
            y = x[x[f"{p}_date"].notna()]
            a = (f"{p}_date", f"{p}_net", f"{p}_sp")
            d[nm] = {"진입 비율": round(float(len(y) / len(x)), 3), "통계": stat(y, *a, f"{p}_exit"), "판정": judge(frame(y, *a), rng),
                     "판정 순수익%": judge(frame(y, *a, True), rng),
                     "− 현행 R": judge_diff(frame(y, *a), cur, rng), "− 현행 순수익%": judge_diff(frame(y, *a, True), cur_p, rng)}
        res["칸"][cn] = d
        print(cn, d["n"], {nm: (d[nm]["진입 비율"], d[nm]["판정"].get("판정"), d[nm]["판정 순수익%"].get("판정")) for nm in ("가 종가 확인", "나 지정가")}, flush=True)
    (results_dir() / "fail_box_2080.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
