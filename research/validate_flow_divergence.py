"""9.269 가격 · 수급 괴리 — A 매물 흡수 · B 차익 분산 · A2 가짜 이탈 필터 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_divergence.py   → results/flow_divergence.json · results/flow_divergence_events.csv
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

H, COOL = 20, 10
REGS = ("상승장", "횡보·전환", "하락장")


def dedupe(idx: np.ndarray) -> list[int]:
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= COOL:
            out.append(i)
            last = i
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    kos = kospi_codes()
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    rows, flowF, feats = [], {}, {k: {} for k in ("ma60", "ma120", "hi52", "rs")}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        prog, inv = load_program(code), load_detail(code)
        if b is None or len(b) < 300 or prog is None or prog.empty or inv is None or inv.empty:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, c, h, l = b["open"], b["close"], b["high"], b["low"]
        iv, val = inv.reindex(b.index), prog["value"].reindex(b.index)
        F = ((iv["외국인"] + iv["기관합계"]) * 1e6 / val).replace([np.inf, -np.inf], np.nan)
        flowF[code] = F
        feats["ma60"][code] = c / c.rolling(60).mean() - 1
        feats["ma120"][code] = c / c.rolling(120).mean() - 1
        feats["hi52"][code] = c / h.rolling(252).max() - 1
        feats["rs"][code] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
        bm = bench[market_of(code, kos)].reindex(c.index)
        ex = ((c.shift(-1 - H) / c.shift(-1) - 1) - (bm.shift(-1 - H) / bm.shift(-1) - 1)) * 100
        ret = c.pct_change()
        sd = ret.rolling(60, min_periods=50).std().shift(1)
        fmax, fmin = F.rolling(20, min_periods=15).max(), F.rolling(20, min_periods=15).min()
        back5 = pd.concat([c.shift(-k) for k in range(1, 6)], axis=1).min(axis=1) < c.shift(1)
        has = F.notna() & ex.notna()
        priceA = (c < o) & ((c < l.rolling(30).min().shift(1)) | (c < c.rolling(60).min().shift(1))) & has
        priceB = (c > o) & ((ret >= 0.08) | (ret >= 2.5 * sd)) & has
        groups = {("A", "흡수"): priceA & (F > 0) & (F >= fmax), ("A", "순매도"): priceA & (F < 0),
                  ("B", "분산"): priceB & (F < 0) & (F <= fmin), ("B", "순매수"): priceB & (F > 0)}
        for (kind, g), m in groups.items():
            for i in dedupe(np.flatnonzero(m.to_numpy())):
                d = b.index[i]
                rows.append({"set": kind, "grp": g, "code": code, "date": d, "R": float(ex.iloc[i]), "F": float(F.iloc[i]),
                             "ret": float(ret.iloc[i]), "back5": bool(back5.iloc[i])})
    ev = pd.DataFrame(rows)
    ev["entry_date"] = pd.DatetimeIndex(ev.date)
    ev["reg"] = reg.reindex(ev.entry_date).to_numpy()
    rk = [pd.DataFrame(feats[k]).rank(axis=1, pct=True) for k in feats]
    trend = sum(rk) / 4
    tert = trend.apply(lambda r: pd.qcut(r.rank(method="first"), 3, labels=False) if r.notna().sum() > 30 else r * np.nan, axis=1)
    tt = tert.stack().rename("t3").reset_index()
    tt.columns = ["entry_date", "code", "t3"]
    ev = ev.merge(tt, on=["entry_date", "code"], how="left")
    ev.to_csv(results_dir() / "flow_divergence_events.csv", index=False, encoding="utf-8-sig")
    print("사건", ev.groupby(["set", "grp"]).size().to_dict(), flush=True)

    def summ(x: pd.DataFrame) -> dict:
        return {"n": int(len(x)), "평균 초과%": round(float(x.R.mean()), 2), "시장 이김": round(float((x.R > 0).mean()), 3),
                "앞": round(float(x.R[x.entry_date < "2021-06-01"].mean()), 2), "최근": round(float(x.R[x.entry_date >= "2021-06-01"].mean()), 2)}

    def tert_diff(a: pd.DataFrame, b_: pd.DataFrame) -> list:
        return [round(float(a.R[a.t3 == k].mean() - b_.R[b_.t3 == k].mean()), 2) for k in range(3)]

    res = {}
    for kind, good, bad in (("A", "흡수", "순매도"), ("B", "순매수", "분산")):
        out = {}
        for g in REGS:
            x = ev[(ev.set == kind) & (ev.reg == g)]
            a, b_ = x[x.grp == good], x[x.grp == bad]
            j = judge_diff(a, b_, rng)
            cell = {good: summ(a), bad: summ(b_), f"{good} − {bad}": j, "추세 3분위별 차이(약 · 중 · 강)": tert_diff(a, b_)}
            if kind == "B":
                cell["5일 안 급등 전 아래 되돌림"] = {good: round(float(a.back5.mean()), 3), bad: round(float(b_.back5.mean()), 3)}
            out[g] = cell
            print(kind, g, json.dumps(cell, ensure_ascii=False), flush=True)
        res["A 흡수(흡수 − 순매도)" if kind == "A" else "B 분산(순매수 − 분산)"] = out

    # A2 가짜 이탈 필터
    fr = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str})
    fr = fr[fr.code.isin(flowF.keys())].copy()
    Fm = pd.DataFrame(flowF)
    fmax = Fm.rolling(20, min_periods=15).max()
    st = Fm.stack()
    fr["Fbb"] = [st.get((pd.Timestamp(d), c), np.nan) for d, c in zip(fr.bb_date, fr.code)]
    fr["Fmax"] = [fmax.at[pd.Timestamp(d), c] if pd.Timestamp(d) in fmax.index else np.nan for d, c in zip(fr.bb_date, fr.code)]
    fr["Fsum"] = [Fm.loc[pd.Timestamp(a):pd.Timestamp(r), c].sum(min_count=1) for a, r, c in zip(fr.bb_date, fr.rec_date, fr.code)]
    fr["entry_date"] = pd.to_datetime(fr.entry_date)
    out = {}
    for g in ("횡보·전환", "하락장", "전체"):
        x = fr if g == "전체" else fr[fr.reg == g]
        a, b_ = x[(x.Fbb > 0) & (x.Fbb >= x.Fmax)], x[x.Fbb < 0]
        s1, s0 = x[x.Fsum > 0], x[x.Fsum < 0]
        pf = lambda r: round(float(r[r > 0].sum() / -r[r < 0].sum()), 2) if (r < 0).any() else None
        cs = lambda y: {"n": int(len(y)), "R": round(float(y.R.mean()), 2), "승률": round(float((y.R > 0).mean()), 3), "수익 배수": pf(y.R)}
        out[g] = {"이탈일 흡수": cs(a), "이탈일 순매도": cs(b_), "흡수 − 순매도": judge_diff(a, b_, rng),
                  "(서술) 이탈~복귀 F 합 > 0": cs(s1), "(서술) F 합 < 0": cs(s0)}
        print("A2", g, json.dumps(out[g], ensure_ascii=False), flush=True)
    res["A2 가짜 이탈 필터(이탈일 흡수 − 순매도, R)"] = out
    (results_dir() / "flow_divergence.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
