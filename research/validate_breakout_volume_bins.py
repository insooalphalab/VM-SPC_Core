"""상승장 RS ≥ 70 돌파 — 돌파일 거래량 수준별 7구간 — docs/검증/04_돌파.md 9.114 사전 등록 그대로.

  python research/validate_breakout_volume_bins.py   → results/breakout_volume_bins.json  (먼저 validate_sideways_breakout.py)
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

import validate_rebreakout as vr
from build_winrate_table import pf
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
EDGES = [0, 0.8, 1.2, 1.5, 2, 3, 5, np.inf]
LAB = ["< 0.8", "0.8–1.2", "1.2–1.5", "1.5–2", "2–3", "3–5", "≥ 5"]
T = 0.15


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6), R=lambda z: z.R2)
    vx = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        v = b["volume"].to_numpy(float)
        va = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
        pos = b.index.searchsorted(g.entry_date) - 1                      # 돌파일 = 진입 전날
        vx += list(zip(g.index, [v[p] / va[p] if p >= 20 and va[p] > 0 else np.nan for p in pos]))
    d["vx"] = pd.Series(dict(vx))
    d = d.dropna(subset=["vx"])
    d["bin"] = pd.cut(d.vx, EDGES, labels=LAB, right=False)
    d.to_csv(results_dir() / "breakout_volume_bins_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    res, signs = {"건수": len(d)}, []
    for lab in LAB:
        a, b = d[d.bin == lab], d[d.bin != lab]
        o = vr.diff_ci(per(a, pd.Timestamp("2000-01-01"), SPLIT), per(b, pd.Timestamp("2000-01-01"), SPLIT), rng)
        r = vr.diff_ci(per(a, SPLIT, END), per(b, SPLIT, END), rng)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b, HALF, END).R.mean())
        excl = lambda q: q[1] > 0 or q[2] < 0
        if abs(r[0]) >= T and abs(o[0]) >= T and np.sign(o[0]) == np.sign(r[0]) and excl(o) and excl(r):
            v = "검증됨"
        elif abs(r[0]) >= T and excl(r) and np.sign(h1) == np.sign(h2) == np.sign(r[0]) and min(abs(h1), abs(h2)) >= T / 2:
            v = "최근경향"
        else:
            v = "아님"
        signs.append((lab, v, np.sign(r[0])))
        res[lab] = {"건수 앞/최근": [len(per(a, pd.Timestamp("2000-01-01"), SPLIT)), len(per(a, SPLIT, END))],
                    "R 앞 / 최근": [round(float(per(a, pd.Timestamp("2000-01-01"), SPLIT).R.mean()), 2), round(float(per(a, SPLIT, END).R.mean()), 2)],
                    "나머지와 차이 앞 [CI]": [round(q, 2) for q in o], "차이 최근 [CI]": [round(q, 2) for q in r], "반쪽": [round(h1, 2), round(h2, 2)],
                    "승률": round(float((a.R > 0).mean()), 3), "수익 배수": pf(a.R), "판정": v}
    passed = [i for i, (_, v, _) in enumerate(signs) if v != "아님"]
    ok = bool(passed) and all(signs[i][2] == signs[passed[0]][2] for i in range(passed[0], passed[-1] + 1)) and \
        all(signs[i][1] != "아님" for i in range(passed[0], passed[-1] + 1))
    res["화면 반영 조건(붙은 구간 · 같은 부호)"] = ok
    (results_dir() / "breakout_volume_bins.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
