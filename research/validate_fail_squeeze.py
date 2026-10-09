"""9.200 비대량 복귀일 가짜 이탈 중 30일 박스 응축 뒤 사건 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_squeeze.py   → results/fail_squeeze.json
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
from v2_compression import _trailing_pct, compression_frame
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

PCT, SHRINK, LAG = 0.20, 0.7, 20


def collect(reg):
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        H, L = b["high"].rolling(BOX).max().shift(1), b["low"].rolling(BOX).min().shift(1)
        W = (H / L - 1)
        Wp = _trailing_pct(W).to_numpy()
        Wn, Hn, Ln = W.to_numpy(), H.to_numpy(), L.to_numpy()
        comp = compression_frame(b)["compressed"].fillna(False).to_numpy()
        busy, bb = -1, max(int(idx.searchsorted(START)), BOX + 1)
        while bb < n - 2:
            if bb <= busy or not np.isfinite(Ln[bb]) or not (c[bb] < Ln[bb] and c[bb - 1] >= Ln[bb - 1]):
                bb += 1
                continue
            Lb, Hb = Ln[bb], Hn[bb]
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
                A = bool(Wp[bb] <= PCT) if np.isfinite(Wp[bb]) else None
                B = bool(Wn[bb] <= SHRINK * Wn[bb - LAG]) if np.isfinite(Wn[bb]) and np.isfinite(Wn[bb - LAG]) else None
                rows.append({"code": code, "rec_date": idx[r], "entry_date": idx[e], "reg": rg, "sp": max(1 - stop / o[e], 0.01),
                             "net": res[0] - vb.COST, "exit": res[2], "A": A, "B": B, "C": bool(comp[bb - 1]), "W": Wn[bb], "exit_date": idx[res[1]], "bb_date": idx[bb], "post20": (c[res[1] + 20] / c[res[1]] - 1) if res[1] + 20 < n else np.nan,
                             **{f"r{g}": (Wn[bb] / Wn[bb - g] if np.isfinite(Wn[bb]) and np.isfinite(Wn[bb - g]) else np.nan) for g in (10, 20, 30)}})
            bb = r + 1
    return pd.DataFrame(rows)


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        r = d.R
        out[pn] = {"n": int(len(d)), "순수익%": round(float(d.net.mean() * 100), 2), "R": round(float(r.mean()), 2), "승률": round(float((r > 0).mean()), 3),
                   "PF": pf(r), "손절률": round(float(d.exit.str.contains("손절").mean()), 3), "평균 박스폭%": round(float(d.W.mean() * 100), 1)}
    return out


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
    ev["R"] = ev.net / ev.sp
    keys = ["code", "entry_date", "sp", "R"]
    res = {"사건": int(len(ev)), "참조 일치": [len(m), len(ref), round(diff, 6)], "집합": {}}
    for sn, reg in (("주: 횡보·전환 비대량", "횡보·전환"), ("참고: 하락장 비대량", "하락장")):
        x = ev[(ev.reg == reg) & (ev.ns < 20)].reset_index(drop=True)
        d = {"n": int(len(x)), "전체": {"통계": stat(x), "판정": judge(x[keys], rng)}, "정의": {}}
        for nm in ("A", "B", "C"):
            v = x[x[nm].notna()]
            yes, no = v[v[nm] == True], v[v[nm] == False]
            d["정의"][nm] = {"응축 비율": round(float((v[nm] == True).mean()), 3), "판정 가능 n": int(len(v)),
                           "응축": {"통계": stat(yes), "판정": judge(yes[keys], rng)}, "나머지": {"통계": stat(no), "판정": judge(no[keys], rng)},
                           "응축 − 나머지": judge_diff(yes[keys], no[keys], rng)}
            print(sn, nm, d["정의"][nm]["응축 비율"], len(yes), d["정의"][nm]["응축"]["판정"].get("판정"), d["정의"][nm]["응축 − 나머지"].get("판정"), flush=True)
        res["집합"][sn] = d
    (results_dir() / "fail_squeeze.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
