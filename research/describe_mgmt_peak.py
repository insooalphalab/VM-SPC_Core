"""관리선(칼만 예측 +2σ) 상단을 넘은 뒤 고점은 몇 σ 위, 며칠 안에 오는가 — docs/검증/03_가짜이탈.md 9.176 서술(판정 없음).

  python research/describe_mgmt_peak.py   → results/mgmt_peak.json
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

import validate_fail_doe_market as m
from universe_all import validation_codes
from v2_config import LONG_HISTORY, Params, results_dir
from v2_datastore import load_bars
from v2_signals import kalman_features
from validate_compression_regime import regime
from validate_rs_accel import rs_panel

W = 20
KS = (0.0, 1.5, 2.0, 3.0)
CTRL = 0.02
START = pd.Timestamp("2016-01-01")


def q(x):
    return [round(float(v), 2) for v in np.nanpercentile(x, [25, 50, 75, 90])]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    RS = rs_panel()
    reg = regime()
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        f = kalman_features(b, Params())
        z = f["band_z"].to_numpy()
        sig = f["sigma"].to_numpy()
        lc = np.log(f["close"].to_numpy(float))
        pred = lc - f["innov"].to_numpy()
        idx = b.index
        n = len(idx)
        for k in KS:
            if k == 0.0:
                rng = np.random.default_rng(int(code))
                hit = np.where(np.isfinite(z) & (z < 1.5) & (rng.random(n) < CTRL))[0]
            else:
                hit = np.where(np.isfinite(z) & (z >= k))[0]
            last = -99
            for t in hit:
                first = (t - last > 10) or k == 0.0
                last = t
                if not first or idx[t] < START or t + W >= n or not np.isfinite(sig[t]) or sig[t] <= 0:
                    continue
                seg = lc[t:t + W + 1]
                pk = int(np.argmax(seg))
                rows.append({"k": k, "code": code, "date": idx[t], "peak_sig": (seg[pk] - pred[t]) / sig[t], "peak_day": pk,
                             "peak_pct_close": float(np.exp(seg[pk] - lc[t]) - 1), "end_pct": float(np.exp(seg[-1] - lc[t]) - 1),
                             "z0": z[t], "over_sig": (lc[t] - pred[t]) / sig[t]})
    d = pd.DataFrame(rows)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.date), method="pad").to_numpy()
    rsv = [RS.at[dt, c] if (dt in RS.index and c in RS.columns) else np.nan for dt, c in zip(d.date, d.code)]
    d["rs"] = rsv
    out = {}
    def desc(g):
        pdn = g.peak_day
        return {"n": int(len(g)), "고점 σ(25/50/75/90%)": q(g.peak_sig), "고점까지 일수(25/50/75/90%)": q(pdn),
                "당일이 고점": round(float((pdn == 0).mean()), 3), "≤2일": round(float((pdn <= 2).mean()), 3),
                "≤5일": round(float((pdn <= 5).mean()), 3), "≤10일": round(float((pdn <= 10).mean()), 3),
                "고점이 당일 종가 대비 +%(중앙/75%)": [round(float(g.peak_pct_close.median()) * 100, 1), round(float(g.peak_pct_close.quantile(.75)) * 100, 1)],
                "20일 뒤 종가 − 당일 종가 중앙 %": round(float(g.end_pct.median()) * 100, 1),
                "20일 뒤 당일보다 낮음": round(float((g.end_pct < 0).mean()), 3)}
    for k in KS:
        dk = d[d.k == k]
        out[f"k={k}"] = {"전체": desc(dk)}
        for rg in ("상승장", "횡보·전환", "하락장"):
            out[f"k={k}"][rg] = desc(dk[dk.reg == rg])
        out[f"k={k}"]["상승장 · RS≥70"] = desc(dk[(dk.reg == "상승장") & (dk.rs >= 70)])
        out[f"k={k}"]["앞"] = desc(dk[dk.date < m.SPLIT])
        out[f"k={k}"]["최근"] = desc(dk[dk.date >= m.SPLIT])
    (results_dir() / "mgmt_peak.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        for nm, x in v.items():
            print(k, nm, json.dumps(x, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
