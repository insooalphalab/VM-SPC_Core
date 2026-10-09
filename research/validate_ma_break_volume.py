"""9.233 60 · 120일선 하향 이탈 — 대량 거래 이탈 vs 거래량 없는 이탈 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_ma_break_volume.py   → results/ma_break_volume.json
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

from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT, START, clean
from validate_volume_climax import REGS, fr, sel, spaced
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HEAVY, QUIET = 2.0, 0.8
GROUPS = ("대량", "보통", "거래량 없음")


def collect(reg) -> pd.DataFrame:
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c, v = (b[k].to_numpy(float) for k in ("open", "high", "close", "volume"))
        idx, n = b.index, len(c)
        cs = b["close"]
        M = (b["volume"] / b["volume"].rolling(20).mean().shift(1)).to_numpy()
        for w in (60, 120):
            ma = cs.rolling(w).mean()
            above = (cs > ma).astype(int).rolling(20).sum().shift(1).to_numpy() == 20
            mv = ma.to_numpy()
            for t in spaced(above & (c < mv), max(int(idx.searchsorted(START)), w + 25), n - 61):
                e = t + 1
                peak = np.maximum.accumulate(h[e:e + 60])
                m = M[t]
                rows.append({"ma": w, "code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "M": m,
                             "grp": "대량" if m >= HEAVY else "거래량 없음" if m <= QUIET else "보통",
                             "hold20": c[e + 19] / o[e] - 1, "hold60": c[e + 59] / o[e] - 1,
                             "restore5": bool((c[e:e + 5] > mv[e:e + 5]).any()), "dd60": float((c[e:e + 60] / peak - 1).min())})
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    print("이탈", len(ev), ev.groupby(["ma", "grp"]).size().to_dict(), flush=True)
    res = {"사건": int(len(ev)), "칸": {}}
    for w in (60, 120):
        for rg in REGS:
            x = sel(ev[ev.ma == w], rg)
            cell = {}
            for g in GROUPS:
                y = x[x.grp == g]
                d = {"n": int(len(y))}
                for pn, z in (("앞", y[y.entry_date < SPLIT]), ("최근", y[y.entry_date >= SPLIT])):
                    d[pn] = {"n": int(len(z)), "보유20 평균%": round(float(z.hold20.mean() * 100), 2), "보유20 중앙%": round(float(z.hold20.median() * 100), 2),
                             "보유60 평균%": round(float(z.hold60.mean() * 100), 2), "5일 안 복원": round(float(z.restore5.mean()), 3),
                             "60일 최대 하락 중앙%": round(float(z.dd60.median() * 100), 1)} if len(z) else {"n": 0}
                d["판 쪽 이득 20일"] = judge(fr(y, "hold20", -100), rng)
                d["판 쪽 이득 60일"] = judge(fr(y, "hold60", -100), rng)
                cell[g] = d
            q, hv = x[x.grp == "거래량 없음"], x[x.grp == "대량"]
            cell["거래량 없음 − 대량 20일"] = judge_diff(fr(q, "hold20", 100), fr(hv, "hold20", 100), rng)
            cell["거래량 없음 − 대량 60일"] = judge_diff(fr(q, "hold60", 100), fr(hv, "hold60", 100), rng)
            res["칸"][f"{w}일선 | {rg}"] = cell
            print(w, rg, {g: (cell[g]["n"], cell[g]["앞"].get("보유20 평균%"), cell[g]["최근"].get("보유20 평균%"), cell[g]["최근"].get("5일 안 복원"),
                              cell[g]["판 쪽 이득 20일"].get("판정")) for g in GROUPS},
                  "| 없음−대량", cell["거래량 없음 − 대량 20일"]["앞"], cell["거래량 없음 − 대량 20일"]["최근"], cell["거래량 없음 − 대량 20일"]["판정"], flush=True)
    (results_dir() / "ma_break_volume.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
