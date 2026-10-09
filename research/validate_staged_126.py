"""1:2:6 단계 매수(RSI 30 회복 → MACD 골든크로스 → 일목 구름 돌파 · 지지) — docs/검증/02_패턴_레벨.md 9.139 사전 등록 그대로.

  python research/validate_staged_126.py   → results/staged_126.json · results/staged_126_events.csv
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
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_sector_basis import judge
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
START, SPLIT, HALF, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01")
W = (1, 2, 6)
WIN2, WIN3, CAP, LOOK = 40, 60, 120, 20


def indicators(b: pd.DataFrame) -> dict:
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cs = b["close"]
    d = cs.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100).to_numpy()
    macd = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    hh, ll = b["high"], b["low"]
    tenkan = (hh.rolling(9).max() + ll.rolling(9).min()) / 2
    kijun = (hh.rolling(26).max() + ll.rolling(26).min()) / 2
    A = ((tenkan + kijun) / 2).shift(26)
    Bs = ((hh.rolling(52).max() + ll.rolling(52).min()) / 2).shift(26)
    return {"idx": b.index, "o": o, "h": h, "l": l, "c": c, "rsi": rsi, "macd": macd.to_numpy(), "sig": sig.to_numpy(),
            "top": np.fmax(A, Bs).to_numpy(), "bot": np.fmin(A, Bs).to_numpy()}


def campaigns(a: dict, reg: pd.Series) -> list[dict]:
    idx, o, h, l, c, rsi, macd, sig, top, bot = (a[k] for k in ("idx", "o", "h", "l", "c", "rsi", "macd", "sig", "top", "bot"))
    n = len(c)
    gc = np.r_[False, (macd[:-1] <= sig[:-1]) & (macd[1:] > sig[1:])]
    dc = np.r_[False, (macd[:-1] >= sig[:-1]) & (macd[1:] < sig[1:])]
    above = c > top
    out, t = [], max(int(idx.searchsorted(START)), 80)
    while t < n - 1:
        if not (rsi[t - 1] <= 30 < rsi[t]):
            t += 1
            continue
        s1, e1 = t, t + 1
        stop = l[max(s1 - LOOK + 1, 0):s1 + 1].min()
        last = min(e1 + CAP, n) - 1                           # 1단계 진입부터 120거래일
        # 2단계
        s2 = next((j for j in range(s1, min(s1 + WIN2 + 1, last)) if gc[j]), None)
        s3 = None
        if s2 is not None:
            for j in range(max(s2, 2), min(s2 + WIN3 + 1, last)):
                if above[j] and above[j - 1] and above[j - 2] and (~above[max(j - 12, 0):j - 2]).any():
                    s3 = j
                    break
        entries = [(0, e1)] + ([(1, s2 + 1)] if s2 is not None else []) + ([(2, s3 + 1)] if s3 is not None else [])
        # 손절 먼저 닿는 날(이후 단계 매수 취소)
        stop_day = next((j for j in range(e1, last + 1) if (j > e1 and o[j] <= stop) or l[j] <= stop), None)
        cond = [rsi < 30, dc, c < bot]
        legs = []
        for k, e in entries:
            if e > last or (stop_day is not None and e > stop_day) or not o[e] > stop:
                continue
            x, px, why = last, c[last], "120일"
            for j in range(e, last + 1):
                if j > e and o[j] <= stop:
                    x, px, why = j, o[j], "손절"
                    break
                if l[j] <= stop:
                    x, px, why = j, stop, "손절"
                    break
                if cond[k][j]:
                    x, px, why = j, c[j], "신호 소멸"
                    break
            legs.append({"k": k, "e": e, "x": x, "ret": px / o[e] - 1 - COST, "why": why})
        if not legs:
            t = s1 + 1
            continue
        endx = max(g["x"] for g in legs)
        # 서술 변형: 신호가 사라지는 순서대로 1 → 2 → 6
        ev = sorted({next((j for j in range(e1, last + 1) if cnd[j]), last) for cnd in cond})
        ev = (ev + [last] * 3)[:3]
        seq = []
        for g in legs:
            e = g["e"]
            x = max(ev[g["k"]], e)
            px = c[x]
            sd = next((j for j in range(e, x + 1) if (j > e and o[j] <= stop) or l[j] <= stop), None)
            if sd is not None:
                x, px = sd, (o[sd] if sd > e and o[sd] <= stop else stop)
            seq.append(px / o[e] - 1 - COST)
        wsum = sum(W[g["k"]] for g in legs)
        ret = sum(W[g["k"]] * g["ret"] for g in legs) / wsum
        p_end = (1 + legs[-1]["ret"] + COST) * o[legs[-1]["e"]]         # 마지막으로 산 비중의 청산 가격
        row = {"entry_date": idx[e1], "sig_date": idx[s1], "reg": reg.get(idx[s1]), "stage": max(g["k"] for g in legs) + 1,
               "s2": s2 is not None, "s3": s3 is not None, "hold": endx - e1 + 1, "ret126": ret, "committed": wsum,
               "ret_seq": sum(W[g["k"]] * r for g, r in zip(legs, seq)) / wsum, "stop_pct": 1 - stop / o[e1],
               "all1": c[endx] / o[e1] - 1 - COST, "end_i": endx, "e1_i": e1,
               "stopped": any(g["why"] == "손절" for g in legs)}
        if any(g["k"] == 2 for g in legs):
            e3 = next(g["e"] for g in legs if g["k"] == 2)
            row["h1"] = p_end / o[e3] - p_end / o[e1]
            row["all3"] = p_end / o[e3] - 1 - COST
            row["all1_same"] = p_end / o[e1] - 1 - COST
        out.append(row)
        t = max(endx, s1 + 1, (s2 or s1) + 1, (s3 or s1) + 1) + 1
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        a = indicators(b)
        ri = pd.Series(a["idx"]).map(reg).to_numpy()
        for r in campaigns(a, reg):
            # 대조: 같은 종목 · 같은 기간 구분 · 같은 장세 아무 날 시가 → 같은 길이 뒤 종가
            nh = r["hold"] - 1
            lo, hi = (START, SPLIT) if r["entry_date"] < SPLIT else (SPLIT, END)
            ok = (ri == r["reg"]) & (a["idx"] >= lo) & (a["idx"] < hi)
            ok[len(ok) - nh - 1:] = False
            ii = np.flatnonzero(ok)
            r["ctrl"] = float(np.mean(a["c"][ii + nh] / a["o"][ii] - 1) - COST) if len(ii) else np.nan
            r["code"] = code
            rows.append(r)
    d = pd.DataFrame(rows)
    d["h2"] = d.ret126 - d.ctrl
    d.to_csv(results_dir() / "staged_126_events.csv", index=False)
    per = lambda q, a_, b_: q[(q.entry_date >= a_) & (q.entry_date < b_)]
    res = {"캠페인": len(d), "2단계 도달": round(float(d.s2.mean()), 3), "3단계 도달": round(float(d.s3.mean()), 3),
           "손절로 끝남": round(float(d.stopped.mean()), 3), "평균 보유일": round(float(d.hold.mean()), 1),
           "H1 3단계 진입 − 1단계 진입(같은 끝)": judge(d.dropna(subset=["h1"]), "h1", rng), "H2 1:2:6 − 대조": judge(d, "h2", rng)}
    lv = {}
    for pn, a_, b_ in (("앞", START, SPLIT), ("최근", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END)):
        q = per(d, a_, b_)
        q3 = q.dropna(subset=["h1"])
        lv[pn] = {"캠페인": len(q), "1:2:6 투입 돈당": f"{q.ret126.mean():+.2%}", "승률": round(float((q.ret126 > 0).mean()), 3), "배수": pf(q.ret126),
                  "대조": f"{q.ctrl.mean():+.2%}", "1단계에 전부": f"{q.all1.mean():+.2%}", "순서 매도 변형": f"{q.ret_seq.mean():+.2%}",
                  "3단계 도달 캠페인": len(q3), "그중 1단계 전부 / 3단계 전부 / 1:2:6": [f"{q3.all1_same.mean():+.2%}", f"{q3.all3.mean():+.2%}", f"{q3.ret126.mean():+.2%}"]}
    res["수준"] = lv
    res["서술 장세별(1단계 신호일)"] = {k: [len(g), f"{g.ret126.mean():+.2%}", f"{g.ctrl.mean():+.2%}", f"{g.h2.mean():+.2%}", round(float(g.s3.mean()), 3)]
                                  for k, g in d.groupby("reg")}
    res["서술 도달 단계별 1:2:6 투입 돈당"] = {int(k): [len(g), f"{g.ret126.mean():+.2%}", f"{g.h2.mean():+.2%}"] for k, g in d.groupby("stage")}
    (results_dir() / "staged_126.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
