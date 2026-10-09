"""9.225 박스 상단 돌파 뒤 보유 성과를 PBR 위치가 가르는가 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_pbr_hold.py   → results/pbr_hold.json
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

from box_rules import BOX
from client import dart_dir
from rejudge_top_rules import judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, START, clean
from validate_sector_hold import frame, stat
from validate_target_gap import spearman_ci
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, MAXH = 20, 120
P1_CUT, P1_N = [0.2, 0.5, 0.8, 0.95], ["<20%", "20–50%", "50–80%", "80–95%", "≥95%"]
P2_CUT, P2_N = [-0.3, -0.1, 0.0], ["< −30%", "−30 – −10%", "−10 – 0%", "> 0%(밸류 신고가)"]


def collect(reg) -> pd.DataFrame:
    funda = stock_fundamentals(pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str}))
    rows = []
    for code in validation_codes():
        f = funda.get(code, {})
        b = load_bars(LONG_HISTORY, code)
        if "eq" not in f or b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c = (b[k].to_numpy(float) for k in ("open", "high", "close"))
        idx, n = b.index, len(c)
        eq = _asof(f["eq"], "equity", idx)
        pbr = (b["close"] / eq.where(eq > 0)).to_numpy()
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 61):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            w = pbr[max(0, t - 1250):t + 1]
            w = w[np.isfinite(w)]
            if len(w) < 250 or not np.isfinite(pbr[t]):
                continue
            last, e = t, t + 1
            j = next((q for q in range(e, min(e + MAXH, n - 1)) if c[q] < ma50[q]), min(e + MAXH, n - 1) - 1)
            peak = np.maximum.accumulate(h[e:e + 20])
            rows.append({"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "D": c[t] / ma50[t] - 1,
                         "P1": float((w <= pbr[t]).mean()), "P2": float(pbr[t] / w[:-1].max() - 1) if len(w) > 1 else np.nan,
                         "H2": (o[j + 1] if j + 1 < n else c[j]) / o[e] - 1, "dd20": float((c[e:e + 20] / peak - 1).min())})
    return pd.DataFrame(rows)


def analyze(x: pd.DataFrame, rng) -> dict:
    out = {"n": int(len(x))}
    b1 = np.searchsorted(P1_CUT, x.P1, side="right")
    out["P1 5년 백분위"] = {nm: stat(x[b1 == i]) for i, nm in enumerate(P1_N)}
    out["P1 5년 백분위"]["≥80% − <20%"] = judge_diff(frame(x[b1 >= 3]), frame(x[b1 == 0]), rng)
    b2 = np.searchsorted(P2_CUT, x.P2, side="right")
    out["P2 5년 최고 대비"] = {nm: stat(x[b2 == i]) for i, nm in enumerate(P2_N)}
    out["P2 5년 최고 대비"]["> 0% − < −30%"] = judge_diff(frame(x[b2 == 3]), frame(x[b2 == 0]), rng)
    out["순위 상관 P1 − H2"] = {pn: spearman_ci(z, "P1", "H2", rng) for pn, z in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]))}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    print("사건", len(ev), flush=True)
    res = {"사건": int(len(ev)), "집합": {}}
    for rg in ("횡보·전환", "상승장", "하락장"):
        x = ev[ev.reg == rg]
        for sn, y in ((f"{rg} · 전체", x), (f"{rg} · 이격 ≥ 20%", x[x.D >= 0.20])):
            a = analyze(y, rng)
            res["집합"][sn] = a
            print(sn, a["n"], a["P1 5년 백분위"]["≥80% − <20%"].get("판정"), a["P2 5년 최고 대비"]["> 0% − < −30%"].get("판정"),
                  {pn: v.get("ρ") for pn, v in a["순위 상관 P1 − H2"].items()}, flush=True)
    (results_dir() / "pbr_hold.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
