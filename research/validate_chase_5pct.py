"""9.256 박스 상단 +5% 이상 치고 올라간 종목 추격 매수 · 박스 복귀 시 손절 — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_chase_5pct.py   → results/chase_5pct.json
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

from box_rules import BOX, EXIT_MA
from build_winrate_table import pf
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
XS = (0.05, 0.03, 0.10)
EXITS = {"30일선": (True, 120), "20일 고정": (False, 20), "60일 고정": (False, 60)}
REGS = ("전체", "상승장", "횡보·전환", "하락장")


def trade(o, c, ma, H, e, entry, use_ma, maxh):
    """e일부터 보유(e일 = 진입 다음 첫 판단일). 종가 ≤ H → 그날 종가, 종가 < 이평 → 그날 종가, 아니면 maxh일째 종가. (수익, 보유일, 손절여부)."""
    n = len(c)
    last = min(e + maxh - 1, n - 1)
    for j in range(e, last + 1):
        if c[j] <= H:
            return c[j] / entry - 1, j - e + 1, True
        if use_ma and c[j] < ma[j]:
            return c[j] / entry - 1, j - e + 1, False
    return c[last] / entry - 1, last - e + 1, False


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    bars = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= 400:
            bars[code] = clean(b)
    C = pd.DataFrame({k: b["close"] for k, b in bars.items()}).sort_index()
    r_ = lambda k: C / C.shift(k) - 1
    RS = (0.4 * r_(63) + 0.2 * r_(126) + 0.2 * r_(189) + 0.2 * r_(252)).rank(axis=1, pct=True)
    rows = []
    for code, b in bars.items():
        o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
        idx, n = b.index, len(c)
        Hs = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma = pd.Series(c).rolling(EXIT_MA).mean().to_numpy()
        rs = RS[code].reindex(idx).to_numpy()
        for x in XS:
            busy = -1
            for t in range(max(int(idx.searchsorted(START)), BOX + 2), n - 130):
                if t <= busy or not (np.isfinite(Hs[t]) and c[t] > Hs[t] and c[t - 1] <= Hs[t - 1]):
                    continue
                H = Hs[t]
                s = None
                for k in range(t, min(t + 20, n - 125)):
                    if c[k] <= H and k > t:
                        break
                    if c[k] >= H * (1 + x):
                        s = k
                        break
                if s is None:
                    continue
                for mode, entry, e0 in (("A 종가", c[s], s + 1), ("B 다음날 시가", o[s + 1], s + 1)):
                    if not entry > H:
                        continue
                    sp = 1 - H / entry
                    for en, (use_ma, maxh) in EXITS.items():
                        ret, hold, stopped = trade(o, c, ma, H, e0, entry, use_ma, maxh)
                        rows.append({"code": code, "x": x, "mode": mode, "exit": en, "entry_date": idx[e0], "reg": reg.get(idx[s]), "rs": rs[s],
                                     "sp": sp, "net": ret - COST, "R": (ret - COST) / max(sp, 0.01), "hold": hold, "stopped": stopped, "s_day": s - t})
                        if mode == "A 종가" and en == "30일선":
                            busy = e0 + hold                      # 같은 종목 · 같은 x 거래 겹침 없음(주 규칙 기준)
                busy = max(busy, s)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "chase_5pct_events.csv", index=False)
    base = pd.read_csv(results_dir() / "exit_ma_grid_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    base = base[base["N"].astype(str) == "30(120일 상한)"]
    cols = ["code", "entry_date", "sp", "R"]
    res = {}
    for x in XS:
        for mode in ("A 종가", "B 다음날 시가"):
            for en in EXITS:
                y0 = d[(d.x == x) & (d["mode"] == mode) & (d.exit == en)]
                for rg in REGS:
                    for rsn, y in (("전체", y0), ("RS ≥ 70", y0[y0.rs >= 0.70])):
                        z = y if rg == "전체" else y[y.reg == rg]
                        j = judge(z[cols], rng)
                        cell = {"n": int(len(z)), "판정": j, "승률": round(float((z.net > 0).mean()), 3) if len(z) else None, "수익 배수": pf(z.R) if len(z) else None,
                                "손절 비율": round(float(z.stopped.mean()), 3) if len(z) else None, "평균 손절 폭%": round(float(z.sp.mean() * 100), 1) if len(z) else None,
                                "진 거래 평균%": round(float(z.net[z.net <= 0].mean() * 100), 1) if len(z) else None, "이긴 거래 평균%": round(float(z.net[z.net > 0].mean() * 100), 1) if len(z) else None,
                                "보유일": round(float(z.hold.mean()), 1) if len(z) else None, "거래당 순수익%": round(float(z.net.mean() * 100), 2) if len(z) else None}
                        if rg == "상승장" and rsn == "RS ≥ 70" and len(z) >= 30:
                            cell["− 현행 RS 70 돌파(30일선)"] = judge_diff(z[cols], base[cols], rng)
                        key = f"+{int(x * 100)}% | {mode} | {en} | {rg} | {rsn}"
                        res[key] = cell
                        if en == "30일선" or (x == 0.05 and mode == "A 종가"):
                            dv = cell.get("− 현행 RS 70 돌파(30일선)") or {}
                            print(key, len(z), j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"), j.get("상위1주 뺀 최근"), j.get("판정"),
                                  "| 승률", cell["승률"], "배수", cell["수익 배수"], "손절", cell["손절 비율"], "손절폭", cell["평균 손절 폭%"], "진", cell["진 거래 평균%"],
                                  "이긴", cell["이긴 거래 평균%"], "거래당", cell["거래당 순수익%"], "보유", cell["보유일"], "| 현행 대비", dv.get("앞"), dv.get("최근"), dv.get("판정"), flush=True)
    (results_dir() / "chase_5pct.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
