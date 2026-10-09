"""9.198 칼만 관리선 이탈 → 복귀(현행 가짜 이탈과 같은 틀) — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_kalman_fail.py   → results/kalman_fail.json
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
from rejudge_top_rules import judge, judge_diff, pf
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HOLD, MAX_STAY, RECOVER, REGS, SPLIT, START, clean
from validate_fail_stop_hold import sim_hold
from v2_config import LONG_HISTORY, Params, results_dir
from v2_datastore import load_bars
from v2_signals import kalman_features

BAND = 2.0
CELLS = [(rc, tg) for rc in ("고정", "움직이는") for tg in ("UCL", "C")]


def collect(reg, rc, tg, feats):
    rows = []
    for code, (b, C, LCL, UCL) in feats.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        busy, bb = -1, max(int(idx.searchsorted(START)), 2)
        while bb < n - 2:
            if bb <= busy or not (np.isfinite(LCL[bb]) and np.isfinite(LCL[bb - 1])) or not (c[bb] < LCL[bb] and c[bb - 1] >= LCL[bb - 1]):
                bb += 1
                continue
            line = LCL[bb]
            r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > (line if rc == "고정" else LCL[k])), None)
            if r is None:
                bb += 1
                continue
            e, stop, tgt = r + 1, l[bb:r + 1].min(), (UCL if tg == "UCL" else C)[bb]
            if not stop < o[e] < tgt:
                bb = r + 1
                continue
            ret, x, how = sim_hold(o, h, l, c, e, stop, tgt, None)
            busy = e + HOLD
            rg = reg.get(idx[r])
            if rg in REGS and r - bb <= MAX_STAY:
                rows.append({"code": code, "entry_date": idx[e], "reg": rg, "sp": max(1 - stop / o[e], 0.01), "net": ret - vb.COST, "exit": how})
            bb = r + 1
    d = pd.DataFrame(rows)
    d["R"] = d.net / d.sp
    return d


def stat(x: pd.DataFrame) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
        r = d.R
        out[pn] = {"n": int(len(d)), "순수익%": round(float(d.net.mean() * 100), 2), "R": round(float(r.mean()), 2), "승률": round(float((r > 0).mean()), 3),
                   "PF": pf(r), "손절률": round(float(d.exit.str.contains("손절").mean()), 3), "하위1% R": round(float(r.quantile(0.01)), 2),
                   "평균 손절 거리%": round(float(d.sp.mean() * 100), 2)}
    return out


def overlap(k: pd.DataFrame, box: pd.DataFrame, cal) -> float:
    pos = lambda s: cal.searchsorted(s)
    bx = box.assign(p=pos(box.entry_date)).groupby("code").p.apply(np.array).to_dict()
    hit = [len(bx.get(cd, [])) and np.abs(bx[cd] - p).min() <= 5 for cd, p in zip(k.code, pos(k.entry_date))]
    return round(float(np.mean(hit)), 3)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    cal = load_bars(LONG_HISTORY, "069500").index
    feats = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        f = kalman_features(b, Params())
        pred, sig = (np.log(f["close"]) - f["innov"]).to_numpy(), f["sigma"].to_numpy()
        feats[code] = (b, np.exp(pred), np.exp(pred - BAND * sig), np.exp(pred + BAND * sig))
    print("종목", len(feats), flush=True)
    box = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str}, parse_dates=["entry_date"])
    box["R"] = box.net / box.sp
    keys = ["code", "entry_date", "sp", "R"]
    res = {"박스 기준": {}, "칸": {}}
    for rg in REGS:
        bx = box[box.reg == rg]
        res["박스 기준"][rg] = {"통계": stat(bx), "판정": judge(bx[keys], rng)}
    for rc, tg in CELLS:
        ev = collect(reg, rc, tg, feats)
        cell = {}
        for rg in REGS:
            x, bx = ev[ev.reg == rg], box[box.reg == rg]
            cell[rg] = {"통계": stat(x), "판정": judge(x[keys], rng), "박스 대비": judge_diff(x[keys], bx[keys], rng), "박스와 겹침": overlap(x, bx, cal)}
        res["칸"][f"{rc} · {tg}"] = cell
        print(rc, tg, {rg: (cell[rg]["통계"]["최근"]["n"], cell[rg]["판정"].get("판정"), cell[rg]["박스 대비"]["판정"]) for rg in REGS}, flush=True)
    (results_dir() / "kalman_fail.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
