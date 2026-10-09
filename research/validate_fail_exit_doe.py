"""가짜 이탈 매수의 손절 · 익절 확장 DOE — docs/검증/03_가짜이탈.md 9.131 사전 등록 그대로.

  python research/validate_fail_exit_doe.py   → results/fail_exit_doe.json  (먼저 validate_fail_refined.py)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd

from box_rules import BOX
from build_winrate_table import pf
from reclassify_recent import level_ci
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
STOPS = ("이탈 저점", "−12%", "−15%")
PARTS = ((1.5, 0.30), (2.0, 0.50))
TRAILS = ("고점 −12%", "고점 −15%", "20일선")
DURS = ("20일", "신고가 동안")


def run(o, h, l, c, ma20, e, stop, tgt, part, trail, dur):
    """(수익률, 손절로 끝났나). part=None → 현행(목표 전량 · 20일)."""
    entry = o[e]
    n = len(c)
    if part is None:
        last = min(e + 20, n) - 1
        for j in range(e, last + 1):
            if j > e and o[j] <= stop:
                return o[j] / entry - 1, True
            if j > e and o[j] >= tgt:
                return o[j] / entry - 1, False
            if l[j] <= stop:
                return stop / entry - 1, True
            if h[j] >= tgt:
                return tgt / entry - 1, False
        return c[last] / entry - 1, False
    k, frac = part
    r1 = entry - stop
    ptgt = entry + k * r1
    taken, pret, peak, last_new = False, 0.0, entry, e
    cap = min(e + (20 if dur == "20일" else 120), n) - 1
    for j in range(e, cap + 1):
        line = stop
        if trail != "20일선":
            line = max(line, peak * (0.88 if trail == "고점 −12%" else 0.85))
        if j > e and o[j] <= line:
            rest = o[j] / entry - 1
            return (frac * pret + (1 - frac) * rest if taken else rest), not taken and line == stop
        if l[j] <= line:
            rest = line / entry - 1
            return (frac * pret + (1 - frac) * rest if taken else rest), not taken and line == stop
        if not taken and h[j] >= ptgt:
            taken, pret = True, max(ptgt, o[j]) / entry - 1
        if trail == "20일선" and j > e and np.isfinite(ma20[j]) and c[j] < ma20[j]:
            rest = c[j] / entry - 1
            return (frac * pret + (1 - frac) * rest if taken else rest), False
        if h[j] > peak:
            peak, last_new = h[j], j
        if dur == "신고가 동안" and j - last_new >= 20:
            rest = c[j] / entry - 1
            return (frac * pret + (1 - frac) * rest if taken else rest), False
    rest = c[cap] / entry - 1
    return (frac * pret + (1 - frac) * rest if taken else rest), False


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = pd.read_csv(results_dir() / "fail_refined_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    ev = ev[(ev.depth >= 0.035) & (ev.stay <= 3)].assign(code=lambda z: z.code.str.zfill(6))
    combos = [(s, None, None, None) for s in STOPS] + [(s, p, t, d) for s, p, t, d in itertools.product(STOPS, PARTS, TRAILS, DURS)]
    names = [f"{s} · 현행 청산" if p is None else f"{s} · +{p[0]}R {int(p[1] * 100)}% · {t} · {d}" for s, p, t, d in combos]
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        H = b["high"].rolling(BOX).max().shift(1).to_numpy()
        ma20 = pd.Series(c).rolling(20).mean().to_numpy()
        for _, x in g.iterrows():
            e = int(b.index.searchsorted(x.entry_date))
            if e >= len(b) or b.index[e] != x.entry_date:
                continue
            r = e - 1
            bk = r - int(x.stay)
            stop0, tgt = l[bk:r + 1].min(), H[bk]
            row = {"code": code, "entry_date": x.entry_date, "reg": x.reg}
            for nm, (s, p, t, d) in zip(names, combos):
                stop = stop0 if s == "이탈 저점" else o[e] * (0.88 if s == "−12%" else 0.85)
                if not stop < o[e]:
                    row[nm] = np.nan
                    continue
                ret, stopped = run(o, h, l, c, ma20, e, stop, tgt, p, t, d)
                row[nm] = (ret - COST) / max(1 - stop / o[e], 0.01)
                row[nm + "|ret"] = ret - COST
                row[nm + "|stop"] = stopped
            # 털리고 올라감: 현행 손절에서 털린 거래 중 진입 20일 안에 박스 상단 도달
            j = min(e + 20, len(c))
            row["shaken"] = bool(row.get(names[0] + "|stop")) and bool((h[e:j] >= tgt).any())
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "fail_exit_doe_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    base = names[0]
    res = {"사건": len(d), "현행 손절에서 털린 비율": round(float(d[base + "|stop"].mean()), 3),
           "털린 거래 중 20일 안 박스 상단 도달(털리고 올라감)": round(float(d.shaken.sum() / max(d[base + "|stop"].sum(), 1)), 3)}
    for scope, x in (("주: 횡보·전환 + 하락장", d[d.reg.isin(["횡보·전환", "하락장"])]), ("서술: 횡보·전환", d[d.reg == "횡보·전환"]),
                     ("서술: 하락장", d[d.reg == "하락장"])):
        tab = []
        for nm in names:
            y = x.dropna(subset=[nm])
            pair = y.assign(R=y[nm] - y[base])
            oc = level_ci(per(pair, OLD, SPLIT), rng) if len(per(pair, OLD, SPLIT)) >= 30 else (np.nan,) * 3
            rc = level_ci(per(pair, SPLIT, END), rng) if len(per(pair, SPLIT, END)) >= 30 else (np.nan,) * 3
            h1, h2 = float(per(pair, SPLIT, HALF).R.mean()), float(per(pair, HALF, END).R.mean())
            cut = y[nm].quantile(0.99)
            yt = y[y[nm] <= cut].assign(R=lambda z: z[nm] - z[base])
            tr = [float(per(yt, OLD, SPLIT).R.mean()), float(per(yt, SPLIT, END).R.mean())]
            excl = lambda q: q[1] > 0 or q[2] < 0
            if nm == base:
                v = "기준"
            elif oc[0] >= 0.10 and rc[0] >= 0.10 and excl(oc) and excl(rc) and min(tr) > 0:
                v = "검증됨"
            elif rc[0] >= 0.10 and excl(rc) and h1 > 0 and h2 > 0 and tr[1] > 0:
                v = "최근경향"
            else:
                v = "아님"
            tab.append({"조합": nm, "R 앞 / 최근": [round(float(per(y, OLD, SPLIT)[nm].mean()), 3), round(float(per(y, SPLIT, END)[nm].mean()), 3)],
                        "현행 대비 앞 [CI]": [round(q, 3) for q in oc], "최근 [CI]": [round(q, 3) for q in rc], "반쪽": [round(h1, 3), round(h2, 3)],
                        "상위 1% 뺀 차이 앞 / 최근": [round(q, 3) for q in tr],
                        "승률": round(float((y[nm] > 0).mean()), 3), "손절률": round(float(y[nm + "|stop"].astype(float).mean()), 3),
                        "거래당 % 수익": f"{y[nm + '|ret'].mean():+.2%}", "수익 배수": pf(y[nm]), "판정": v})
        res[scope] = tab
    (results_dir() / "fail_exit_doe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if not isinstance(v, list)})
    for t in res["주: 횡보·전환 + 하락장"]:
        print(t["조합"], t["R 앞 / 최근"], t["현행 대비 앞 [CI]"][0], t["최근 [CI]"], t["상위 1% 뺀 차이 앞 / 최근"], t["승률"], t["손절률"], t["거래당 % 수익"], t["수익 배수"], t["판정"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
