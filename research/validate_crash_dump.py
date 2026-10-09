"""9.273 급락일 외인 + 기관 투매를 개인이 받았을 때 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_crash_dump.py   → results/crash_dump.json · results/crash_dump_events.csv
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

from collect_investor_detail import load_detail
from collect_program import load_program
from rejudge_top_rules import judge_diff
from stock_track.data import kospi_codes, market_of
from universe_all import validation_codes
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

H, COOL, N_BOOT = 20, 10, 2000
SPLIT = pd.Timestamp("2021-06-01")
REGS = ("상승장", "횡보·전환", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    kos = kospi_codes()
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    cal = bench["KOSPI"].index
    base_n, base_y = {g: 0 for g in REGS}, {g: 0 for g in REGS}
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        prog, inv = load_program(code), load_detail(code)
        if b is None or len(b) < 300 or prog is None or prog.empty or inv is None or inv.empty:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, c, l = b["open"], b["close"], b["low"]
        iv, val = inv.reindex(b.index), prog["value"].reindex(b.index)
        F = ((iv["외국인"] + iv["기관합계"]) * 1e6 / val).replace([np.inf, -np.inf], np.nan)
        bm = bench[market_of(code, kos)].reindex(c.index)
        ex = ((c.shift(-1 - H) / c.shift(-1) - 1) - (bm.shift(-1 - H) / bm.shift(-1) - 1)) * 100
        rg = reg.reindex(b.index)
        ok = F.notna() & ex.notna()
        for g in REGS:
            m = ok & (rg == g)
            base_n[g] += int(m.sum())
            base_y[g] += int((ex[m] > 0).sum())
        ret = c.pct_change()
        sd = ret.rolling(60, min_periods=50).std().shift(1)
        crash = (c < o) & ((ret <= -0.05) | (ret <= -2.5 * sd)) & ok
        fmin, fmax = F.rolling(20, min_periods=15).min(), F.rolling(20, min_periods=15).max()
        brk = (c < l.rolling(30).min().shift(1)) | (c < c.rolling(60).min().shift(1))
        last = -10 ** 9
        for i in np.flatnonzero(crash.to_numpy()):
            if i - last < COOL:
                continue
            last = i
            f = float(F.iloc[i])
            grp = "투매" if f < 0 and f <= fmin.iloc[i] else "흡수" if f > 0 and f >= fmax.iloc[i] else "그 밖"
            rows.append({"code": code, "entry_date": b.index[i], "reg": rg.iloc[i], "F": f, "grp": grp, "R": float(ex.iloc[i]),
                         "ret": float(ret.iloc[i]), "brk": bool(brk.iloc[i])})
    ev = pd.DataFrame(rows)
    ev.to_csv(results_dir() / "crash_dump_events.csv", index=False, encoding="utf-8-sig")
    base = {g: base_y[g] / base_n[g] for g in REGS}
    print("사건", len(ev), ev.groupby(["reg", "grp"]).size().to_dict(), "평소", {g: round(v, 4) for g, v in base.items()}, flush=True)
    ev["blk"] = cal.searchsorted(ev.entry_date) // H

    def hitci(q: pd.DataFrame) -> list:
        blk = q.assign(y=(q.R > 0).astype(float)).groupby("blk").agg(s=("y", "sum"), n=("y", "count")).to_numpy()
        idx = rng.integers(0, len(blk), (N_BOOT, len(blk)))
        return [round(float(x), 4) for x in np.percentile(blk[idx, 0].sum(1) / blk[idx, 1].sum(1), [2.5, 97.5])]

    def summ(q: pd.DataFrame) -> dict:
        e, r = q[q.entry_date < SPLIT], q[q.entry_date >= SPLIT]
        return {"n": int(len(q)), "초과%": round(float(q.R.mean()), 2), "이김": round(float((q.R > 0).mean()), 4),
                "앞 이김": round(float((e.R > 0).mean()), 4) if len(e) else None, "최근 이김": round(float((r.R > 0).mean()), 4) if len(r) else None,
                "앞 초과%": round(float(e.R.mean()), 2) if len(e) else None, "최근 초과%": round(float(r.R.mean()), 2) if len(r) else None,
                "이탈일 겹침": round(float(q.brk.mean()), 3)}

    res = {"평소 이김": {g: round(v, 4) for g, v in base.items()}}
    for g in REGS:
        x = ev[ev.reg == g].copy()
        d, a = x[x.grp == "투매"], x[x.grp == "흡수"]
        sd_, ci = summ(d), hitci(d)
        up = all(sd_[k] is not None and sd_[k] > base[g] for k in ("앞 이김", "최근 이김"))
        dn = all(sd_[k] is not None and sd_[k] < base[g] for k in ("앞 이김", "최근 이김"))
        v1 = "개인 받기 엣지" if up and ci[0] > base[g] else "받으면 손해" if dn and ci[1] < base[g] else "엣지 없음"
        x["q"] = pd.qcut(x.F.rank(method="first"), 5, labels=False)
        qs = {int(k): summ(q) for k, q in x.groupby("q")}
        j2 = judge_diff(x[x.q == 4], x[x.q == 0], rng)
        cell = {"투매(개인이 받음)": {**sd_, "이김 CI": ci}, "판정 ① 엣지": v1, "흡수": summ(a), "그 밖": summ(x[x.grp == "그 밖"]),
                "흡수 − 투매": judge_diff(a, d, rng), "F 5분위(0 = 최대 순매도 · 4 = 최대 순매수)": qs, "판정 ② 최대 순매수 − 최대 순매도": j2}
        res[g] = cell
        print(g, json.dumps(cell, ensure_ascii=False, default=str), flush=True)
    (results_dir() / "crash_dump.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
