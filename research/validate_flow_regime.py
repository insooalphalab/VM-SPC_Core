"""9.268 수급 × 추세 강도 겹침을 세 장세 모두 + 기관 종류별 CUSUM 경보(9.21 · 9.22)를 장세별로
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_regime.py   → results/flow_regime.json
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
from flow_alarm import flow_cusum, onsets
from stock_track.data import kospi_codes, market_of
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_holding_factors import sample_days, spreads
from validate_inst_type_holding import judge, within
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT = pd.Timestamp("2021-06-01")
REGS = ("상승장", "횡보·전환", "하락장")
HOLD_SRC = ["기관(금융투자 제외)", "연기금", "기관합계", "외국인"]
ALARM_SRC = ["외국인", "기관합계", "연기금", "투신", "사모", "금융투자", "기타법인", "은행", "보험", "기타금융", "프로그램"]
REF = {"은행", "보험", "기타금융"}
H, N_BOOT = 20, 2000


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    kos = kospi_codes()
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    cal = bench["KOSPI"].index
    days = sample_days()
    hold, feats, fwd_all, events = [], {k: {} for k in ("ma60", "ma120", "hi52", "rs")}, {}, []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        prog, inv = load_program(code), load_detail(code)
        if b is None or len(b) < 300 or prog is None or prog.empty or inv is None or inv.empty:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        c, h = b["close"], b["high"]
        pr, iv = prog.reindex(b.index), inv.reindex(b.index)
        iv["기관(금융투자 제외)"] = iv["기관합계"] - iv["금융투자"]
        feats["ma60"][code] = c / c.rolling(60).mean() - 1
        feats["ma120"][code] = c / c.rolling(120).mean() - 1
        feats["hi52"][code] = c / h.rolling(252).max() - 1
        feats["rs"][code] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
        # ① 20일 누적 · 주간 표본
        val = pr["value"].rolling(20, min_periods=15).sum()
        f = pd.DataFrame({t: iv[t].rolling(20, min_periods=15).sum() * 1e6 / val for t in HOLD_SRC}, index=b.index)
        f["fwd20"] = c.shift(-20) / c - 1
        f = f.loc[b.index.intersection(days)].replace([np.inf, -np.inf], np.nan)
        f["code"] = code
        hold.append(f)
        # ② 경보 · 다음 날 종가 진입 20일 시장 대비
        bm = bench[market_of(code, kos)].reindex(c.index)
        ex = (c.shift(-1 - H) / c.shift(-1) - 1) - (bm.shift(-1 - H) / bm.shift(-1) - 1)
        src = {t: iv[t] for t in ALARM_SRC if t in iv.columns}
        src["프로그램"] = pr["prog_net"]
        start = min(s.first_valid_index() for s in src.values() if s.first_valid_index() is not None)
        fwd_all[code] = ex.loc[start:]
        for name, s in src.items():
            s = s.loc[s.first_valid_index():s.last_valid_index()].dropna() if s.first_valid_index() is not None else s.dropna()
            if len(s) < 300:
                continue
            up, dn = onsets(flow_cusum(s))
            for kind, flag in (("매수", up), ("매도", dn)):
                for d in flag[flag].index:
                    events.append((name, kind, code, d, ex.get(d, np.nan)))
    print("종목", len(fwd_all), "경보", len(events), flush=True)

    # 추세 강도(9.81) — 매일 전 종목 안 백분위 평균
    rk = [pd.DataFrame(feats[k]).rank(axis=1, pct=True) for k in feats]
    trend = sum(rk) / 4
    tert = trend.apply(lambda r: pd.qcut(r.rank(method="first"), 3, labels=False) if r.notna().sum() > 30 else r * np.nan, axis=1)

    res = {"① 수급 × 추세 강도 겹침(20일 누적)": {}, "② CUSUM 경보 × 장세": {}}
    # ① 겹침
    d = pd.concat(hold)
    d.index.name = "date"
    d["x20"] = d["fwd20"] - d.groupby(level=0)["fwd20"].transform("mean")
    tl = trend.stack().rename("trend")
    tl.index.names = ["date", "code"]
    d = d.reset_index().merge(tl.reset_index(), on=["date", "code"], how="left").set_index("date")
    d["reg"] = reg.reindex(d.index).to_numpy()
    for g in REGS:
        x0 = d[d.reg == g]
        cell = {"9.81 추세 강도 상위 − 하위(이 표본)": judge(spreads(x0.dropna(subset=["trend"]), "trend", "x20"), rng)}
        print("①", g, "추세 강도", cell["9.81 추세 강도 상위 − 하위(이 표본)"], flush=True)
        for t in HOLD_SRC:
            x = x0[[t, "trend", "x20"]].dropna()
            ic = x.groupby(level=0).apply(lambda q: q[t].rank().corr(q["trend"].rank()) if len(q) > 50 else np.nan).dropna()
            b_, c_ = within(x, "trend", t), within(x, t, "trend")
            cell[t] = {"같은 날 순위 상관(평균)": round(float(ic.mean()), 3),
                       "통제 없음": judge(spreads(x, t, "x20"), rng),
                       "추세 3분위 안 수급 상위 − 하위": judge(b_, rng),
                       "분위별 평균(약 · 중 · 강)": [round(float(b_[k].mean()) * 100, 2) for k in ("t1", "t2", "t3")],
                       "수급 3분위 안 추세 강도 상위 − 하위": judge(c_, rng)}
            print("①", g, t, json.dumps(cell[t], ensure_ascii=False), flush=True)
        res["① 수급 × 추세 강도 겹침(20일 누적)"][g] = cell

    # ② 경보 × 장세 — 평소 비율은 같은 장세(· 추세 3분위)의 전 종목 · 전 날
    fw = pd.DataFrame(fwd_all)
    base_long = fw.stack().rename("ex").reset_index()
    base_long.columns = ["date", "code", "ex"]
    base_long["reg"] = reg.reindex(base_long.date).to_numpy()
    tt = tert.stack().rename("t3").reset_index()
    tt.columns = ["date", "code", "t3"]
    base_long = base_long.merge(tt, on=["date", "code"], how="left")
    base_long["y"] = (base_long.ex > 0).astype(float)
    base_reg = base_long.groupby("reg").y.mean()
    base_rt = base_long.dropna(subset=["t3"]).groupby(["reg", "t3"]).y.mean()
    res["② CUSUM 경보 × 장세"]["평소 비율(장세)"] = {k: round(float(v), 4) for k, v in base_reg.items()}
    res["② CUSUM 경보 × 장세"]["평소 비율(장세 × 추세 3분위 약 · 중 · 강)"] = {g: [round(float(base_rt.get((g, k), np.nan)), 4) for k in range(3)] for g in REGS}
    print("② 평소", res["② CUSUM 경보 × 장세"]["평소 비율(장세)"], res["② CUSUM 경보 × 장세"]["평소 비율(장세 × 추세 3분위 약 · 중 · 강)"], flush=True)

    ev = pd.DataFrame(events, columns=["src", "kind", "code", "date", "ex"]).dropna(subset=["ex"])
    ev["reg"] = reg.reindex(ev.date).to_numpy()
    ev = ev.merge(tt, on=["date", "code"], how="left")
    ev["y"] = (ev.ex > 0).astype(float)
    ev["exp"] = [base_rt.get((r, t), np.nan) for r, t in zip(ev.reg, ev.t3)]
    ev["blk"] = cal.searchsorted(ev.date) // H
    cells = []
    for (src, kind, g), q in ev[ev.reg.isin(REGS)].groupby(["src", "kind", "reg"]):
        base = float(base_reg[g])
        blk = q.groupby("blk").agg(s=("y", "sum"), n=("y", "count")).to_numpy()
        idx = rng.integers(0, len(blk), (N_BOOT, len(blk)))
        bs = blk[idx, 0].sum(1) / blk[idx, 1].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        hit = float(q.y.mean())
        good = (lambda v: v > base) if kind == "매수" else (lambda v: v < base)
        per = {}
        for pn, m in (("앞", q.date < SPLIT), ("최근", q.date >= SPLIT)):
            per[pn] = {"n": int(m.sum()), "hit": round(float(q.y[m].mean()), 4) if m.any() else None, "평균 초과%": round(float(q.ex[m].mean()) * 100, 2) if m.any() else None}
        sign_ok = all(per[p]["hit"] is not None and good(per[p]["hit"]) for p in per)
        ex_ok = all(per[p]["평균 초과%"] is not None and ((per[p]["평균 초과%"] > 0) == (kind == "매수")) for p in per)
        ci_ok = lo > base if kind == "매수" else hi < base
        qa = q.dropna(subset=["exp"])
        qa = qa.assign(r=qa.y - qa.exp)
        b2 = qa.groupby("blk").agg(s=("r", "sum"), n=("r", "count")).to_numpy()
        i2 = rng.integers(0, len(b2), (N_BOOT, len(b2)))
        bs2 = b2[i2, 0].sum(1) / b2[i2, 1].sum(1)
        adj = {"차이": round(float(qa.r.mean()), 4), "CI": [round(float(x), 4) for x in np.percentile(bs2, [2.5, 97.5])],
               "앞": round(float(qa.r[qa.date < SPLIT].mean()), 4), "최근": round(float(qa.r[qa.date >= SPLIT].mean()), 4)}
        verdict = "통과" if (ci_ok and sign_ok and ex_ok) else ("같은 쪽(약함)" if sign_ok else "없음")
        cells.append({"원천": src + (" (참고)" if src in REF else ""), "경보": kind, "장세": g, "n": int(len(q)), "독립 블록": int(len(blk)),
                      "이김 비율": round(hit, 4), "CI": [round(lo, 4), round(hi, 4)], "평소": round(base, 4), "기간": per,
                      "추세 맞춤(이김 − 기댓값)": adj, "판정": verdict})
        print("②", src, kind, g, len(q), round(hit, 4), [round(lo, 4), round(hi, 4)], round(base, 4), per, adj, verdict, flush=True)
    res["② CUSUM 경보 × 장세"]["칸"] = cells
    (results_dir() / "flow_regime.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
