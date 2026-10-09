"""9.218 대량 복귀일 안에서 투매 배수로 매수 순서 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_mass_dump_rank.py   → results/mass_dump_rank.json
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

import validate_position_sizing as vps
from rejudge_top_rules import judge, judge_diff
from validate_combined_account import PERIODS, cut
from validate_fail_doe_market import K, SPLIT, clean
from validate_recover_sector import load_events
from validate_squeeze_t2_pbr import stat
from validate_target_gap import spearman_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

KEYS = ["code", "entry_date", "sp", "R"]
N_SHUF = 30


def dump(ev: pd.DataFrame) -> pd.Series:
    out = {}
    for code, g in ev.groupby("code"):
        b = clean(load_bars(LONG_HISTORY, code))
        v = b["volume"].to_numpy(float)
        for i, x in g.iterrows():
            bb, r = int(b.index.searchsorted(x.bb_date)), int(b.index.searchsorted(x.rec_date))
            base = v[bb - 20:bb].mean() if bb >= 20 else np.nan
            if base > 0:
                out[i] = v[bb:r + 1].max() / base
    return pd.Series(out)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events()
    ev = ev[ev.ns >= 20].reset_index(drop=True)
    ev["V"] = dump(ev)
    ev = ev.dropna(subset=["V"]).reset_index(drop=True)
    ev["exit"] = ev["exit"].astype(str)
    g = ev.groupby("rec_date").V
    ev["vr"] = g.rank(pct=True)
    ev["day_n"] = g.transform("count")
    res = {"사건": int(len(ev)), "대량 복귀일 수": int(ev.rec_date.nunique()), "V 중앙값": round(float(ev.V.median()), 2)}
    res["① 순위 상관"] = {pn: spearman_ci(z, "V", "R", rng) for pn, z in (("앞", ev[ev.entry_date < SPLIT]), ("최근", ev[ev.entry_date >= SPLIT]))}
    top, bot = ev[ev.vr > 2 / 3], ev[ev.vr <= 1 / 3]
    res["② 같은 날 상위 1/3 vs 하위 1/3"] = {"상위": {"통계": stat(top), "판정": judge(top[KEYS], rng)}, "하위": {"통계": stat(bot), "판정": judge(bot[KEYS], rng)},
                                         "가운데": {"통계": stat(ev[(ev.vr > 1 / 3) & (ev.vr <= 2 / 3)])},
                                         "상위 − 하위 R": judge_diff(top[KEYS], bot[KEYS], rng)}
    res["③ 계좌"] = {}
    for per, (lo, hi) in PERIODS.items():
        x = cut(ev.sort_values("entry_date").reset_index(drop=True), lo, hi)
        if len(x) < 5:
            continue
        cal, pth = vps.paths(x)
        d = x.entry_date.to_numpy().astype("int64")
        mult = np.minimum(1, K / x.sp.to_numpy())
        keys = ("총수익", "연수익", "낙폭", "연수익÷낙폭", "진입", "슬롯 부족으로 못 산 사건")
        run = lambda order: {k: round(float(v), 4) for k, v in vps.account(cal, pth, mult, order, detail=True).items() if k in keys}
        sh = [run(np.lexsort((rng.random(len(x)), d))) for _ in range(N_SHUF)]
        res["③ 계좌"][per] = {"가 손절 거리 작은 순": run(np.lexsort((x.sp.to_numpy(), d))), "나 투매 배수 큰 순": run(np.lexsort((-x.V.to_numpy(), d))),
                             "다 무작위 중앙값": {k: round(float(np.median([s[k] for s in sh])), 4) for k in keys}}
        print(per, {k: (v["연수익"], v["낙폭"], v["연수익÷낙폭"]) for k, v in res["③ 계좌"][per].items()}, flush=True)
    print(res["① 순위 상관"], res["② 같은 날 상위 1/3 vs 하위 1/3"]["상위 − 하위 R"].get("판정"), flush=True)
    (results_dir() / "mass_dump_rank.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
