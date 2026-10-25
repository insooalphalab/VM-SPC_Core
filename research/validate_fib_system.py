"""9.316 피보나치 되돌림 매매 시스템(TMGM 아카데미 글 규칙) — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_fib_system.py   → results/fib_system.json · fib_system_trades.csv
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

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge, judge_diff, pf
from trend_lines import pivots
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_fibonacci import K, START, swings
from validate_hub_themes2 import bh
from validate_rsi_corr import rsi14
from validate_trendlines import diff_p

vb.BLOCK = 63
COST, MAX_DAYS, WAIT = 0.003, 60, 3
SYSTEMS = {"V0 피보나치": {0.382: 0.5, 0.5: 0.618, 0.618: 0.786},
           "V1 가짜 −0.05": {0.332: 0.45, 0.45: 0.568, 0.568: 0.736},
           "V1 가짜 +0.05": {0.432: 0.55, 0.55: 0.668, 0.668: 0.836}}
CONF = ("RSI 반등", "MACD 히스토그램 상승", "ADX > 20", "거래량 1.5배", "주봉 20주선 위")


def indicators(b: pd.DataFrame) -> dict:
    o, h, l, c, v = (b[k] for k in ("open", "high", "low", "close", "volume"))
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    w = lambda x: pd.Series(x, index=b.index).ewm(alpha=1 / 14, adjust=False).mean()
    atr = w(tr)
    pdi, ndi = 100 * w(pdm) / atr, 100 * w(ndm) / atr
    adx = w((100 * (pdi - ndi).abs() / (pdi + ndi)).fillna(0))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    wk = c.resample("W-FRI").last().dropna()
    wok = (wk > wk.rolling(20).mean()).astype(float).where(wk.rolling(20).mean().notna()).shift(1)
    lab = b.index + pd.to_timedelta((4 - b.index.weekday) % 7, unit="D")
    return {"ma50": c.rolling(50).mean().to_numpy(), "rsi": rsi14(c).to_numpy(), "hist": hist.to_numpy(), "adx": adx.to_numpy(),
            "vavg": v.rolling(20).mean().shift(1).to_numpy(), "wk": wok.reindex(lab).to_numpy()}


def candle(o, h, l, c, u) -> bool:
    body, rng = abs(c[u] - o[u]), h[u] - l[u]
    if rng <= 0:
        return False
    hammer = (min(o[u], c[u]) - l[u]) >= 2 * max(body, 1e-9) and c[u] >= l[u] + rng * 2 / 3
    engulf = u >= 1 and c[u] > o[u] and c[u - 1] < o[u - 1] and o[u] <= c[u - 1] and c[u] >= o[u - 1]
    return bool(hammer or engulf)


def trend_ok(ph, pl, h, l, c, ma50, u) -> bool:
    hs, ls = ph[ph + K <= u], pl[pl + K <= u]
    return len(hs) >= 2 and len(ls) >= 2 and h[hs[-1]] > h[hs[-2]] and l[ls[-1]] > l[ls[-2]] and c[u] > ma50[u]


def sim(o, h, l, c, e, stop, tgt):
    """(순수익, 보유일, 끝). 하루 순서: 갭 손절 → 장중 손절 → 갭 목표 → 장중 목표 → 만기."""
    entry = o[e]
    last = min(e + MAX_DAYS, len(c)) - 1
    for j in range(e, last + 1):
        if j > e and o[j] <= stop:
            return o[j] / entry - 1 - COST, j - e + 1, "손절"
        if l[j] <= stop:
            return stop / entry - 1 - COST, j - e + 1, "손절"
        if j > e and o[j] >= tgt:
            return o[j] / entry - 1 - COST, j - e + 1, "목표"
        if h[j] >= tgt:
            return tgt / entry - 1 - COST, j - e + 1, "목표"
    return c[last] / entry - 1 - COST, last - e + 1, "만기"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        idx, n = b.index, len(c)
        ind = indicators(b)
        ph, pl = pivots(h, K, True), pivots(l, K, False)

        def add(sysname, i2, u, stop, tgt, L, H, lv):
            e = u + 1
            if e + MAX_DAYS >= n or not (stop < o[e] < tgt):
                return
            risk = 1 - stop / o[e]
            net, hold, how = sim(o, h, l, c, e, stop, tgt)
            row = {"sys": sysname, "code": code, "entry_date": idx[e], "lv": lv, "R": net / risk, "net": net, "risk": risk, "hold": hold, "exit": how}
            if sysname == "V0 피보나치":
                t2 = L + 1.618 * (H - L)
                n2, _, how2 = sim(o, h, l, c, e, stop, t2) if t2 > o[e] else (net, 0, how)
                r_ = ind["rsi"]
                row.update({"R161": n2 / risk, "exit161": how2,
                            "RSI 반등": bool(np.nanmin(r_[max(u - 4, 0):u + 1]) <= 40 and r_[u] > r_[u - 1]),
                            "MACD 히스토그램 상승": bool(ind["hist"][u] > ind["hist"][u - 1]),
                            "ADX > 20": bool(ind["adx"][u] > 20),
                            "거래량 1.5배": bool(ind["vavg"][u] > 0 and v[u] >= 1.5 * ind["vavg"][u]),
                            "주봉 20주선 위": bool(ind["wk"][u] == 1)})
            rows.append(row)

        for i1, i2, L, H, end, depth, kind in swings(h, l, c):
            if idx[i2] < START:
                continue
            s, R = i2 + K, H - L
            pre = l[i2 + 1:s].min() if s > i2 + 1 else np.inf
            for sysname, ladder in SYSTEMS.items():
                best = None
                for x, sx in ladder.items():
                    P, stop = H - x * R, (H - sx * R) * 0.995
                    if pre <= P:
                        continue
                    t0 = next((t for t in range(s, min(end + 1, n)) if l[t] <= P), None)
                    if t0 is None:
                        continue
                    for u in range(t0, min(t0 + WAIT, end + 1, n - 1)):
                        if l[t0:u + 1].min() <= stop:
                            break
                        if c[u] >= P and candle(o, h, l, c, u) and trend_ok(ph, pl, h, l, c, ind["ma50"], u):
                            if best is None or u < best[0]:
                                best = (u, stop, x)
                            break
                if best:
                    add(sysname, i2, best[0], best[1], H, L, H, best[2])
            # V2 레벨 없음 — 눌림 중 아무 날
            mn = np.inf
            for u in range(i2 + 1, min(end, n - 1)):
                mn = min(mn, l[u])
                if u >= s and c[u] < H and candle(o, h, l, c, u) and trend_ok(ph, pl, h, l, c, ind["ma50"], u):
                    add("V2 레벨 없음", i2, u, mn * 0.995, H, L, H, None)
                    break
    d = pd.DataFrame(rows)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    d.to_csv(results_dir() / "fib_system_trades.csv", index=False, encoding="utf-8-sig")
    d["sys2"] = d.sys.where(~d.sys.str.startswith("V1"), "V1 가짜 레벨")

    def stats(x):
        r = x[x.entry_date >= m.SPLIT]
        return {"n 앞/최근": [int((x.entry_date < m.SPLIT).sum()), int(len(r))],
                "R 앞/최근": [round(float(x[x.entry_date < m.SPLIT].R.mean()), 2), round(float(r.R.mean()), 2)],
                "승률 최근": round(float((r.net > 0).mean()), 3), "수익 배수 최근": pf(r.R),
                "손절 거리 중앙": round(float(x.risk.median()), 3), "끝 비율": x.exit.value_counts(normalize=True).round(3).to_dict(),
                "평균 보유일": round(float(x.hold.mean()), 1)}
    KEYS = ["code", "entry_date", "R"]
    res = {"시스템 요약": {s: stats(g) for s, g in d.groupby("sys2")}, "판정": [], "확인 지표": []}
    v0, v1, v2 = d[d.sys2 == "V0 피보나치"], d[d.sys2 == "V1 가짜 레벨"], d[d.sys2 == "V2 레벨 없음"]
    for rg in ("전체", "상승장", "횡보·전환", "하락장"):
        x = v0 if rg == "전체" else v0[v0.reg == rg]
        j = judge(x[KEYS], rng)
        res["판정"].append({"칸": f"1 V0 단독 · {rg}", **{k: j.get(k) for k in ("n 앞/최근", "R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "승률(R>0)", "수익 배수", "판정")}, "p": None})
    diffs = [("2 V0 − V1 가짜 레벨", v0, v1), ("3 V0 − V2 레벨 없음", v0, v2),
             ("4 V3 161.8% 목표 − V0 (짝)", v0.assign(R=v0.R161), v0)]
    for c_ in CONF:
        flag = v0[c_].astype(bool)
        diffs.append((f"5 {c_}: 맞음 − 안 맞음", v0[flag], v0[~flag]))
    cells = []
    for name, a, bb in diffs:
        j = judge_diff(a[KEYS], bb[KEYS], rng)
        cells.append({"칸": name, "n 앞/최근": [[int((a.entry_date < m.SPLIT).sum()), int((a.entry_date >= m.SPLIT).sum())],
                                               [int((bb.entry_date < m.SPLIT).sum()), int((bb.entry_date >= m.SPLIT).sum())]],
                      "R 앞/최근": [[round(float(a[a.entry_date < m.SPLIT].R.mean()), 2), round(float(a[a.entry_date >= m.SPLIT].R.mean()), 2)],
                                   [round(float(bb[bb.entry_date < m.SPLIT].R.mean()), 2), round(float(bb[bb.entry_date >= m.SPLIT].R.mean()), 2)]],
                      **{f"차이 {k}": v for k, v in j.items() if k != "판정"}, "판정": j["판정"], "p": diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng)})
    for r, q in zip(cells, bh([x["p"] for x in cells])):
        r["q"] = q
    res["판정"] += cells
    res["V0 레벨별"] = {str(k): stats(g) for k, g in v0.groupby("lv")}
    res["V0 장세별"] = {k: stats(g) for k, g in v0.groupby("reg")}
    (results_dir() / "fib_system.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res["시스템 요약"], ensure_ascii=False))
    for r in res["판정"]:
        print({k: v for k, v in r.items() if k != "p"})
    print(json.dumps(res["V0 레벨별"], ensure_ascii=False))
    print(json.dumps(res["V0 장세별"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
