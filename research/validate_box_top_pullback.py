"""9.220 박스 상단 돌파 뒤 되돌림 — 흔한 되돌림 · 하락 기준별 계속 보유 기대수익(거래량 동반 여부) — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_box_top_pullback.py   → results/box_top_pullback.json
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
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HALF, SPLIT, START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP, MAXH = 20, 120
TRIG = [("A 고점 대비", x) for x in (0.05, 0.08, 0.10, 0.15, 0.20)] + [("B 박스 상단 아래", y) for y in (0.0, 0.03, 0.05)]
VOL = {"상관없음": lambda r: True, "거래량 동반(≥1.5배)": lambda r: r >= 1.5, "마른 하락(<1배)": lambda r: r < 1.0}
REGS = ("상승장", "횡보·전환", "하락장")


def collect(reg):
    ev, trig = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, c, v = (b[k].to_numpy(float) for k in ("open", "high", "close", "volume"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma50 = b["close"].rolling(50).mean().to_numpy()
        av20 = b["volume"].rolling(20).mean().shift(1).to_numpy()
        last = -GAP
        for t in range(max(int(idx.searchsorted(START)), 120), n - 61):
            if not (np.isfinite(H[t]) and np.isfinite(H[t - 1]) and c[t] > H[t] and c[t - 1] <= H[t - 1]) or t - last < GAP:
                continue
            last, e = t, t + 1
            j = next((k for k in range(e, min(e + MAXH, n - 1)) if c[k] < ma50[k]), min(e + MAXH, n - 1) - 1)
            px = o[j + 1] if j + 1 < n else c[j]
            peak = np.maximum.accumulate(h[e:j + 1])
            dd = c[e:j + 1] / peak - 1
            w = min(e + 20, j + 1)
            ev.append({"code": code, "date": idx[t], "entry_date": idx[e], "reg": reg.get(idx[t]), "hold_ret": px / o[e] - 1,
                       "dd20": float(dd[:w - e].min()), "low20": float(c[e:w].min() / o[e] - 1), "ddall": float(dd.min()), "lowall": float(c[e:j + 1].min() / o[e] - 1)})
            for nm, x in TRIG:
                hit = dd <= -x if nm.startswith("A") else c[e:j + 1] < H[t] * (1 - x)
                for vn, vf in VOL.items():
                    k = next((e + i for i in np.flatnonzero(hit) if av20[e + i] > 0 and vf(v[e + i] / av20[e + i])), None)
                    if k is None or k >= j:
                        continue
                    trig.append({"code": code, "entry_date": idx[k + 1], "reg": reg.get(idx[k]), "trig": f"{nm} {x:.0%}", "vol": vn,
                                 "fwd": px / o[k + 1] - 1, "so_far": o[k + 1] / o[e] - 1, "days": k - e})
    return pd.DataFrame(ev), pd.DataFrame(trig)


def stat(x: pd.DataFrame, col: str) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]),
                  ("최근1", x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)]), ("최근2", x[x.entry_date >= HALF])):
        v = d[col].dropna()
        out[pn] = {"n": int(len(v))} if not len(v) else {"n": int(len(v)), "평균%": round(float(v.mean() * 100), 2), "중앙%": round(float(v.median() * 100), 2),
                                                         "상승 비율": round(float((v > 0).mean()), 3)}
    return out


def frame(x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": -x.fwd * 100})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev, tr = collect(regime())
    print("사건", len(ev), "트리거", len(tr), flush=True)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    res = {"사건": int(len(ev)), "① 흔한 되돌림(백분위 10 · 25 · 50 · 75 · 90, %)": {}, "② 트리거": {}}
    for rg in REGS:
        x = ev[ev.reg == rg]
        res["① 흔한 되돌림(백분위 10 · 25 · 50 · 75 · 90, %)"][rg] = {
            k: {pn: [round(float(v) * 100, 1) for v in d[k].quantile(q)] for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT]))}
            for k in ("dd20", "low20", "ddall", "lowall")}
        res["① 흔한 되돌림(백분위 10 · 25 · 50 · 75 · 90, %)"][rg]["n"] = int(len(x))
    for rg in REGS:
        base_n = {pn: int(len(d)) for pn, d in (("앞", ev[(ev.reg == rg) & (ev.entry_date < SPLIT)]), ("최근", ev[(ev.reg == rg) & (ev.entry_date >= SPLIT)]))}
        res["② 트리거"][rg] = {}
        for nm, x in TRIG:
            tn = f"{nm} {x:.0%}"
            cell = {}
            for vn in VOL:
                y = tr[(tr.reg == rg) & (tr.trig == tn) & (tr.vol == vn)]
                cell[vn] = {"보유 기대수익": stat(y, "fwd"), "판 쪽 이득 판정": judge(frame(y), rng),
                            "트리거까지 수익 중앙%": round(float(y.so_far.median() * 100), 1) if len(y) else None,
                            "트리거까지 일수 중앙": float(y.days.median()) if len(y) else None}
            a, d_ = tr[(tr.reg == rg) & (tr.trig == tn) & (tr.vol == "거래량 동반(≥1.5배)")], tr[(tr.reg == rg) & (tr.trig == tn) & (tr.vol == "마른 하락(<1배)")]
            cell["거래량 동반 − 마른 하락(판 쪽 이득)"] = judge_diff(frame(a), frame(d_), rng)
            res["② 트리거"][rg][tn] = cell
            print(rg, tn, {vn: (cell[vn]["보유 기대수익"]["앞"].get("평균%"), cell[vn]["보유 기대수익"]["최근"].get("평균%"), cell[vn]["판 쪽 이득 판정"].get("판정")) for vn in VOL}, flush=True)
        res["② 트리거"][rg]["돌파 사건 수(트리거일 장세 아님, 참고)"] = base_n
    (results_dir() / "box_top_pullback.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
