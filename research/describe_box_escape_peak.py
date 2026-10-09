"""서술 — 30일 박스 상단 첫 돌파 뒤 고점(되돌림 시작점)은 박스 상단에서 몇 % · 돌파 며칠 뒤인가, 확장 구간별 되돌림 확률(장세별).

  python research/describe_box_escape_peak.py   → results/box_escape_peak.json
되돌림 = 돌파 뒤 60거래일 안에 종가가 박스 상단(돌파 기준선) 이하로 돌아옴. 고점 = 그 전까지의 최고 종가.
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

from box_rules import BOX
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

WIN = 60
BINS = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, np.inf]
LAB = ["0–5%", "5–10%", "10–15%", "15–20%", "20–30%", "30–50%", "50%+"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    rows, reach = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        c, idx = b["close"].to_numpy(float), b.index
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        n, last = len(c), -10 ** 9
        for t in range(max(int(idx.searchsorted(START)), BOX + 2), n - WIN - 1):
            if t - last < 20 or not (np.isfinite(H[t]) and c[t] > H[t] and c[t - 1] <= H[t - 1]):
                continue
            last = t
            top = H[t]
            path = c[t:t + WIN + 1]
            back = np.flatnonzero(path[1:] <= top)
            end = back[0] + 1 if len(back) else WIN + 1                 # 되돌림 날(경로 위치) 또는 창 끝
            seg = path[:end]
            p = int(np.argmax(seg))
            rg = reg.get(idx[t])
            rows.append({"reg": rg, "ret": bool(len(back)), "ext": seg[p] / top - 1, "peak_day": p, "back_day": int(back[0] + 1) if len(back) else np.nan,
                         "brk": c[t] / top - 1})
            # 확장 구간 도달 → 그 뒤 20일 안 박스 상단 복귀 확률
            ext_path = path / top - 1
            for lo, lab in zip(BINS[:-1], LAB):
                hit = np.flatnonzero(ext_path >= lo) if lo > 0 else np.array([0])
                if not len(hit):
                    continue
                h0 = int(hit[0])
                fut = path[h0 + 1:h0 + 21]
                if len(fut) < 20:
                    continue
                reach.append({"reg": rg, "bin": lab, "day": h0, "back20": bool((fut <= top).any()),
                              "dd20": float(fut.min() / path[h0] - 1)})
    d, r = pd.DataFrame(rows), pd.DataFrame(reach)
    res = {"사건": int(len(d))}
    q = lambda s: [round(float(s.quantile(x)) * (100 if s.name == "ext" else 1), 1) for x in (0.1, 0.25, 0.5, 0.75, 0.9)]
    for rg in ("횡보·전환", "상승장", "하락장"):
        x = d[d.reg == rg]
        rr = x[x.ret]
        res[rg] = {"n": int(len(x)), "60일 안 박스 상단 복귀 비율": round(float(x.ret.mean()), 3),
                   "복귀한 사건 — 고점 확장 % (10 · 25 · 50 · 75 · 90%)": q(rr.ext), "복귀한 사건 — 고점까지 일수": q(rr.peak_day),
                   "복귀한 사건 — 복귀까지 일수": q(rr.back_day), "복귀 안 한 사건 — 60일 안 최고 확장 %": q(x[~x.ret].ext),
                   "고점 확장 구간 분포(복귀한 사건)": rr.ext.pipe(lambda s: pd.cut(s, BINS, labels=LAB, right=False)).value_counts(normalize=True).reindex(LAB).round(3).to_dict(),
                   "고점 확장 구간별 고점까지 일수 중앙(복귀한 사건)": rr.groupby(pd.cut(rr.ext, BINS, labels=LAB, right=False)).peak_day.median().round(1).to_dict()}
        y = r[r.reg == rg]
        res[rg]["확장 구간 도달 → 20일 안 박스 상단 복귀 확률"] = {lab: {"n": int((g := y[y.bin == lab]).shape[0]), "복귀 확률": round(float(g.back20.mean()), 3) if len(g) else None,
                                                                "도달 일수 중앙": float(g.day.median()) if len(g) else None,
                                                                "도달 뒤 20일 최대 하락 중앙%": round(float(g.dd20.median() * 100), 1) if len(g) else None} for lab in LAB}
    (results_dir() / "box_escape_peak.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
