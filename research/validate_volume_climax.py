"""9.230 장기 하락 바닥권 거래량 폭발(투매 흡수) · 9.231 천장권 거래량 폭발(분산)
— docs/검증/02_패턴_레벨.md(9.230) · 06_보유판단.md(9.231) 사전 등록 그대로.

  python research/validate_volume_climax.py   → results/volume_climax.json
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
from validate_box import COST
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

GAP = 20
REGS = ("전체", "상승장", "횡보·전환", "하락장")


def atr(b: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = b["close"].shift(1)
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def stop_trade(o, l, c, e: int, stop: float, hold: int):
    """e일 시가 매수 → hold일째 종가 청산, 장중 손절(갭이면 시가). (순수익, 손절 거리) 또는 None."""
    entry = o[e]
    if not stop < entry:
        return None
    end = e + hold - 1
    px = c[end]
    for k in range(e, end + 1):
        if l[k] <= stop:
            px = o[k] if (k > e and o[k] <= stop) else stop
            break
    return px / entry - 1 - COST, 1 - stop / entry


def spaced(flags: np.ndarray, start: int, stop: int) -> list[int]:
    out, last = [], -GAP
    for t in np.flatnonzero(flags):
        if start <= t < stop and t - last >= GAP:
            out.append(int(t))
            last = t
    return out


def collect(reg):
    bot, bot_ctl, top, top_ctl = [], [], [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        idx, n = b.index, len(c)
        cs = b["close"]
        a = atr(b).to_numpy()
        rng_ = h - l
        ret = cs.pct_change().to_numpy()
        vmax120 = b["volume"].rolling(120).max().shift(1).to_numpy()
        vavg20 = b["volume"].rolling(20).mean().shift(1).to_numpy()
        ma120 = cs.rolling(120).mean()
        hi250 = cs.rolling(250).max().shift(1).to_numpy()
        lo60 = cs.rolling(60).min().shift(1).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            down = (c < ma120.to_numpy()) & (ma120 < ma120.shift(20)).to_numpy() & (c / hi250 - 1 <= -0.30)
            lower = (np.minimum(o, c) - l >= 0.5 * rng_) & (rng_ >= 1.5 * a)
            upper = (h - np.maximum(o, c) >= 0.5 * rng_) & (rng_ >= 1.5 * a)
            bot_candle = (ret <= -0.05) | lower
            top_candle = (ret >= 0.05) | upper
            vhist = v >= vmax120
            v3 = v >= 3 * vavg20
            run = c / lo60
        s0, s1 = max(int(idx.searchsorted(START)), 260), n - 61
        # 9.230 바닥권
        for nm, vf in (("주 120일 최대", vhist), ("DOE 20일 평균 3배", v3)):
            for t in spaced(down & bot_candle & vf, s0, s1):
                r20 = stop_trade(o, l, c, t + 1, l[t] * 0.99, 20)
                r60 = stop_trade(o, l, c, t + 1, l[t] * 0.99, 60)
                if r20 is None:
                    continue
                bot.append({"def": nm, "code": code, "entry_date": idx[t + 1], "reg": reg.get(idx[t]), "net20": r20[0], "sp": r20[1],
                            "R20": r20[0] / r20[1], "R60": r60[0] / r60[1] if r60 else np.nan,
                            "pct20": c[t + 20] / o[t + 1] - 1 - COST, "pct60": c[t + 60] / o[t + 1] - 1 - COST})
        for t in range(s0, s1):
            if t % 10 == 0 and down[t] and not (bot_candle[t] or vhist[t] or v3[t]):
                bot_ctl.append({"code": code, "entry_date": idx[t + 1], "reg": reg.get(idx[t]),
                                "pct20": c[t + 20] / o[t + 1] - 1 - COST, "pct60": c[t + 60] / o[t + 1] - 1 - COST})
        # 9.231 천장권
        for k in (1.5, 2.0, 3.0):
            up = run >= k
            for t in spaced(up & top_candle & vhist, s0, s1):
                e = t + 1
                peak = np.maximum.accumulate(h[e:e + 20])
                top.append({"k": k, "code": code, "entry_date": idx[e], "reg": reg.get(idx[t]),
                            "hold20": c[e + 19] / o[e] - 1, "hold60": c[e + 59] / o[e] - 1, "dd20": float((c[e:e + 20] / peak - 1).min())})
            for t in range(s0, s1):
                if t % 5 == 0 and up[t] and not (top_candle[t] and vhist[t]):
                    e = t + 1
                    top_ctl.append({"k": k, "code": code, "entry_date": idx[e], "reg": reg.get(idx[t]),
                                    "hold20": c[e + 19] / o[e] - 1, "hold60": c[e + 59] / o[e] - 1})
    return tuple(pd.DataFrame(x) for x in (bot, bot_ctl, top, top_ctl))


def fr(x: pd.DataFrame, col: str, scale: float = 1.0, sp=None) -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": x[sp] if sp else 1.0, "R": x[col] * scale})


def sel(x: pd.DataFrame, rg: str) -> pd.DataFrame:
    return x if rg == "전체" else x[x.reg == rg]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    bot, bot_ctl, top, top_ctl = collect(regime())
    print("바닥", len(bot), "대조", len(bot_ctl), "천장", len(top), "대조", len(top_ctl), flush=True)
    res = {"9.230 바닥권 투매": {}, "9.231 천장권 분산": {}}
    for d in ("주 120일 최대", "DOE 20일 평균 3배"):
        for rg in REGS:
            x, y = sel(bot[bot["def"] == d], rg), sel(bot_ctl, rg)
            cell = {"n": int(len(x)), "R20 판정": judge(fr(x, "R20", sp="sp"), rng), "R60 판정": judge(fr(x, "R60", sp="sp"), rng),
                    "순수익20% 평균 앞/최근": [round(float(x[x.entry_date < pd.Timestamp('2021-06-01')].pct20.mean() * 100), 2) if len(x) else None,
                                         round(float(x[x.entry_date >= pd.Timestamp('2021-06-01')].pct20.mean() * 100), 2) if len(x) else None],
                    "− 대조 20일%": judge_diff(fr(x, "pct20", 100), fr(y, "pct20", 100), rng),
                    "− 대조 60일%": judge_diff(fr(x, "pct60", 100), fr(y, "pct60", 100), rng)}
            res["9.230 바닥권 투매"][f"{d} | {rg}"] = cell
            j = cell["R20 판정"]
            print("9.230", d, rg, len(x), j.get("R 앞"), j.get("R 최근"), j.get("승률(R>0)"), j.get("수익 배수"), j.get("판정"),
                  "| 차이", cell["− 대조 20일%"]["앞"], cell["− 대조 20일%"]["최근"], cell["− 대조 20일%"]["판정"], flush=True)
    for k in (1.5, 2.0, 3.0):
        for rg in REGS:
            x, y = sel(top[top.k == k], rg), sel(top_ctl[top_ctl.k == k], rg)
            cell = {"n": int(len(x)), "판 쪽 이득 20일": judge(fr(x, "hold20", -100), rng), "판 쪽 이득 60일": judge(fr(x, "hold60", -100), rng),
                    "대조 − 사건 20일": judge_diff(fr(y, "hold20", 100), fr(x, "hold20", 100), rng),
                    "대조 − 사건 60일": judge_diff(fr(y, "hold60", 100), fr(x, "hold60", 100), rng),
                    "사건 보유20 평균/중앙%": [round(float(x.hold20.mean() * 100), 2), round(float(x.hold20.median() * 100), 2)] if len(x) else None,
                    "대조 보유20 평균/중앙%": [round(float(y.hold20.mean() * 100), 2), round(float(y.hold20.median() * 100), 2)] if len(y) else None,
                    "20일 최대 하락 중앙%": round(float(x.dd20.median() * 100), 1) if len(x) else None}
            res["9.231 천장권 분산"][f"{k}배 | {rg}"] = cell
            j, dj = cell["판 쪽 이득 20일"], cell["대조 − 사건 20일"]
            print("9.231", k, rg, len(x), j.get("R 앞"), j.get("R 최근"), j.get("판정"), "| 대조−사건", dj["앞"], dj["최근"], dj["판정"], flush=True)
    (results_dir() / "volume_climax.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
