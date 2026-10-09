"""9.252 가짜 이탈 박스 기간 20 – 120일 · 장세별 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_box_length_grid.py   → results/box_length_grid.json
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

from build_winrate_table import pf
from describe_2022_sideways_sim import sim
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HOLD, MAX_STAY, MIN_DEPTH, RECOVER, START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
LS = (20, 30, 40, 50, 60, 80, 100, 120)
REGS = ("상승장", "횡보·전환", "하락장")


def events(b: pd.DataFrame, L: int, reg) -> list[dict]:
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, idx = len(c), b.index
    H, Lo = b["high"].rolling(L).max().shift(1).to_numpy(), b["low"].rolling(L).min().shift(1).to_numpy()
    out, busy, bb = [], -1, max(int(idx.searchsorted(START)), L + 1)
    while bb < n - 2:
        if bb <= busy or not np.isfinite(Lo[bb]) or not (c[bb] < Lo[bb] and c[bb - 1] >= Lo[bb - 1]):
            bb += 1
            continue
        Lb, Hb = Lo[bb], H[bb]
        r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > Lb), None)
        if r is None:
            bb += 1
            continue
        e = r + 1
        stop, tgt = l[bb:r + 1].min(), Hb
        if not stop < o[e] < tgt:
            bb = r + 1
            continue
        ret, j, why = sim(o, h, l, c, e, stop, tgt)
        busy, depth, stay = e + HOLD, 1 - stop / Lb, r - bb
        rg = reg.get(idx[r])
        if rg in REGS and depth >= MIN_DEPTH and stay <= MAX_STAY:
            sp = max(1 - stop / o[e], 0.01)
            out.append({"rec_date": idx[r], "entry_date": idx[e], "reg": rg, "net": ret - COST, "R": (ret - COST) / sp, "sp": sp, "exit": why})
        bb = r + 1
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    mass = {pd.Timestamp(d) for d in json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8"))}
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        for L in LS:
            for x in events(b, L, reg):
                rows.append({"code": code, "L": L, **x})
    d = pd.DataFrame(rows)
    d["mass"] = d.rec_date.isin(mass)
    print("사건", d.groupby("L").size().to_dict(), flush=True)
    res = {}
    cols = ["code", "entry_date", "sp", "R"]
    scopes = {"횡보·하락 대량 복귀일(현행 전략)": lambda x: x.reg.isin(["횡보·전환", "하락장"]) & x.mass,
              "횡보·전환 평소 날": lambda x: (x.reg == "횡보·전환") & ~x.mass, "하락장 평소 날": lambda x: (x.reg == "하락장") & ~x.mass,
              "상승장 전체": lambda x: x.reg == "상승장", "횡보·전환 전체": lambda x: x.reg == "횡보·전환", "하락장 전체": lambda x: x.reg == "하락장"}
    for sn, f in scopes.items():
        base = d[(d.L == 30) & f(d)]
        cell = {}
        for L in LS:
            x = d[(d.L == L) & f(d)]
            j = judge(x[cols], rng)
            dif = judge_diff(x[cols], base[cols], rng) if L != 30 and len(x) >= 30 else None
            cell[str(L)] = {"판정": j, "− 30일": dif, "승률": round(float((x.net > 0).mean()), 3) if len(x) else None, "수익 배수": pf(x.R) if len(x) else None,
                            "목표 도달 비율": round(float(x.exit.str.contains("목표").mean()), 3) if len(x) else None}
            dd = dif or {}
            print(sn, L, j.get("n 앞/최근"), j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"), j.get("상위1주 뺀 최근"),
                  cell[str(L)]["승률"], cell[str(L)]["수익 배수"], j.get("판정"), "| −30", dd.get("앞"), dd.get("최근"), dd.get("최근 CI"), dd.get("판정"), flush=True)
        res[sn] = cell
    (results_dir() / "box_length_grid.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
