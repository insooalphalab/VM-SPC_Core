"""9.258 박스 안 거래량 폭발 양봉 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_box_volume_candle.py   → results/box_volume_candle.json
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
from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_disclosure_events import Fwd
from validate_factor_shape import panel
from validate_fail_doe_market import START, clean
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
VMS = (2.0, 1.5, 3.0)
POS = ("하단 1/3", "중간 1/3", "상단 1/3")
REGS = ("전체", "상승장", "횡보·전환", "하락장")
GAP = 10


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    F = Fwd(panel())
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400 or code not in F.cols:
            continue
        b = clean(b)
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        idx, n = b.index, len(c)
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        L = b["low"].rolling(BOX).min().shift(1).to_numpy()
        va = b["volume"].rolling(20).mean().shift(1).to_numpy()
        rng_ = h - l
        bull = (c > o) & (rng_ > 0) & ((c - o) >= 0.5 * rng_)
        inbox = (c > L) & (c <= H)
        last = {k: -10 ** 9 for k in ("ctl",) + VMS}
        t0 = max(int(idx.searchsorted(START)), BOX + 21)
        for t in range(t0, n - 22):
            if not (bull[t] and inbox[t] and np.isfinite(va[t]) and va[t] > 0 and H[t] > L[t]):
                continue
            vm = v[t] / va[t]
            kinds = [k for k in VMS if vm >= k] + (["ctl"] if vm < 1.0 else [])
            if not kinds:
                continue
            ti = int(F.idx.searchsorted(idx[t]))
            if ti >= len(F.idx) or F.idx[ti] != idx[t] or ti + 21 >= len(F.idx):
                continue
            pos = (c[t] - L[t]) / (H[t] - L[t])
            e = t + 1
            fut = c[e:e + 20]
            up20 = bool((fut > H[t]).any())
            dn20 = bool((fut < L[t]).any())
            # 매매형: 다음날 시가, 손절 양봉 저가, 목표 박스 상단, 20일
            entry, stop, tgt = o[e], l[t], H[t]
            ret, R = np.nan, np.nan
            if stop < entry < tgt:
                px = c[min(e + 19, n - 1)]
                for j in range(e, min(e + 20, n)):
                    if j > e and o[j] <= stop:
                        px = o[j]; break
                    if j > e and o[j] >= tgt:
                        px = o[j]; break
                    if l[j] <= stop:
                        px = stop; break
                    if h[j] >= tgt:
                        px = tgt; break
                ret = px / entry - 1 - COST
                R = ret / max(1 - stop / entry, 0.01)
            base = {"code": code, "entry_date": idx[e], "reg": reg.get(idx[t]), "pos": POS[min(int(pos * 3), 2)], "vm": vm,
                    "ex5": F.ex(code, ti + 1, ti + 5), "ex10": F.ex(code, ti + 1, ti + 10), "ex20": F.ex(code, ti + 1, ti + 20),
                    "up20": up20, "dn20": dn20, "net": ret, "R": R, "sp": max(1 - stop / entry, 0.01) if entry > 0 else np.nan}
            for k in kinds:
                if t - last[k] >= GAP:
                    last[k] = t
                    rows.append({**base, "kind": k})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "box_volume_candle_events.csv", index=False)
    print("사건", d.kind.value_counts().to_dict(), flush=True)
    fr = lambda x, col: pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0 if col != "R" else x.sp, "R": x[col]}).dropna(subset=["R"])
    res = {}
    for vmk in VMS:
        for rg in REGS:
            for p in POS + ("전체",):
                sel = lambda x: x[((x.reg == rg) if rg != "전체" else pd.Series(True, index=x.index)) & ((x.pos == p) if p != "전체" else pd.Series(True, index=x.index))]
                a, b_ = sel(d[d.kind == vmk]), sel(d[d.kind == "ctl"])
                if not len(a):
                    continue
                jd = judge_diff(fr(a, "ex20"), fr(b_, "ex20"), rng)
                jr = judge(fr(a, "R"), rng)
                cell = {"n": int(len(a)), "대조 n": int(len(b_)), "20일 초과 사건 / 대조": [round(float(a.ex20.mean()), 2), round(float(b_.ex20.mean()), 2)],
                        "사건 − 대조 20일": jd, "10일 차이": judge_diff(fr(a, "ex10"), fr(b_, "ex10"), rng)["최근"],
                        "20일 안 상단 돌파 사건 / 대조": [round(float(a.up20.mean()), 3), round(float(b_.up20.mean()), 3)],
                        "20일 안 하단 이탈 사건 / 대조": [round(float(a.dn20.mean()), 3), round(float(b_.dn20.mean()), 3)],
                        "매매형 R": jr, "매매형 승률": round(float((a.net > 0).mean()), 3), "매매형 수익 배수": pf(a.R.dropna())}
                res[f"{vmk}배 | {rg} | {p}"] = cell
                if vmk == 2.0 or p == "전체":
                    print(f"{vmk}배 {rg} {p}", len(a), cell["20일 초과 사건 / 대조"], "| 차이", jd["앞"], jd["최근"], jd["최근 CI"], jd["판정"],
                          "| 상단돌파", cell["20일 안 상단 돌파 사건 / 대조"], "하단이탈", cell["20일 안 하단 이탈 사건 / 대조"],
                          "| 매매형 R", jr.get("R 앞"), jr.get("R 최근"), jr.get("판정"), "승률", cell["매매형 승률"], "배수", cell["매매형 수익 배수"], flush=True)
    (results_dir() / "box_volume_candle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
