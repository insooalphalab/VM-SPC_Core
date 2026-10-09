"""9.170 R이 아니라 순수익률 · 15칸 계좌 기준으로 영역 순위를 다시 세운다 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_net_account.py   → results/net_account.json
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
from rejudge_top_rules import read
from validate_fail_doe_market import K, SPLIT
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

N_SHUF = 30
KEEP = ("총수익", "연수익", "낙폭", "연수익÷낙폭", "진입", "슬롯 부족으로 못 산 사건")


def breakout_stops(ex: pd.DataFrame) -> pd.DataFrame:
    """validate_breakout_exits.py와 같은 식: 손절 = 돌파 전날 종가 − ATR14, 거리 = max(1 − 손절 ÷ 진입 시가, 1%)."""
    sp = {}
    for code, g in ex.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = np.r_[np.nan, c[:-1]]
        tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        for d in g.entry_date:
            e = int(b.index.searchsorted(d))
            t = e - 1
            sp[(code, d)] = max(1 - (c[t] - atr[t]) / o[e], 0.01)
    out = ex.copy()
    out["sp"] = [sp[(c, d)] for c, d in zip(out.code, out.entry_date)]
    out["net"] = out.R * out.sp
    out["hold"] = out["E2 50일선|hold"]
    return out


def pick(a: dict) -> dict:
    return {k: round(float(a[k]), 4) if isinstance(a[k], (float, np.floating)) else int(a[k]) for k in KEEP}


def event_stats(x: pd.DataFrame) -> dict:
    if not len(x):
        return {"n": 0}
    slot = x.net * np.minimum(1, K / x.sp)
    t99 = slot[slot < slot.quantile(0.99)]
    return {"n": int(len(x)), "순수익 평균%": round(float(x.net.mean() * 100), 2), "칸 수익 평균%": round(float(slot.mean() * 100), 2),
            "상위1% 뺀 칸 수익%": round(float(t99.mean() * 100), 2), "승률": round(float((x.net > 0).mean()), 2), "R": round(float(x.R.mean()), 2)}


def account(x: pd.DataFrame, rng) -> dict:
    x = x.reset_index(drop=True)
    cal, pth = vps.paths(x)
    d = x.entry_date.to_numpy().astype("int64")
    order = np.lexsort((x.sp.to_numpy(), d))
    mult = np.minimum(1, K / x.sp.to_numpy())
    out = {"칸 K/손절": pick(vps.account(cal, pth, mult, order, detail=True)),
           "칸 균등": pick(vps.account(cal, pth, np.ones(len(x)), order, detail=True))}
    sh = [vps.account(cal, pth, mult, np.lexsort((rng.random(len(x)), d)), detail=True) for _ in range(N_SHUF)]
    out["무작위 순서 총수익 중앙 [5, 95]"] = [round(float(np.median([s["총수익"] for s in sh])), 4), round(float(np.quantile([s["총수익"] for s in sh], .05)), 4), round(float(np.quantile([s["총수익"] for s in sh], .95)), 4)]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events()
    fund = read("fail_fundamental_events")[["code", "entry_date", "pbr_low"]]
    evf = ev.merge(fund, on=["code", "entry_date"], how="inner")
    sp = read("spring_breakout_events")
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    ex = ex.merge(sp[["code", "entry_date", "depth"]], on=["code", "entry_date"])
    ex = breakout_stops(ex.dropna(subset=["R"]))
    sets = {"1 대량 복귀일": ev[ev.ns >= 20], "1c 그 밖의 날 복귀": ev[ev.ns < 20],
            "5 PBR 하위 10% (횡보·하락)": evf[evf.pbr_low == 1], "5c 나머지 (횡보·하락)": evf[evf.pbr_low != 1],
            "4 스프링 뒤 돌파": ex[ex.depth.notna()], "4c 스프링 없는 돌파": ex[ex.depth.isna()],
            "6 상승장 RS 70 돌파": ex}
    res = {"사건 수": {k: len(v) for k, v in sets.items()}}
    for name, x in sets.items():
        e, r = x[x.entry_date < SPLIT], x[x.entry_date >= SPLIT]
        res[name] = {"평균 손절 거리 최근": round(float(r.sp.mean()), 3), "사건 앞": event_stats(e), "사건 최근": event_stats(r),
                     "계좌 앞": account(e, rng), "계좌 최근": account(r, rng)}
        print(name, "done", flush=True)
    (results_dir() / "net_account.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
