"""9.272 수급 기울기의 급변 · 가속 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_accel.py   → results/flow_accel.json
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
from stock_track.data import kospi_codes, market_of
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_holding_factors import sample_days, spreads
from validate_inst_type_holding import judge, within
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT = pd.Timestamp("2021-06-01")
REGS = ("상승장", "횡보·전환", "하락장")
WHO = ["외국인", "기관합계", "연기금", "개인"]
ACC = ("G1", "G2")
H, N_BOOT, COOL, ZWIN = 20, 2000, 10, 120


def tert_of(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda r: pd.qcut(r.rank(method="first"), 3, labels=False) if r.notna().sum() > 30 else r * np.nan, axis=1)


def long_of(df: pd.DataFrame, name: str) -> pd.DataFrame:
    s = df.stack().rename(name).reset_index()
    s.columns = ["date", "code", name]
    return s


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    kos = kospi_codes()
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    cal = bench["KOSPI"].index
    days = sample_days()
    hold, events, fwd_all, r5_all, persist_base = [], [], {}, {}, {w: [] for w in WHO}
    feats = {k: {} for k in ("ma60", "ma120", "hi52", "rs")}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        prog, inv = load_program(code), load_detail(code)
        if b is None or len(b) < 300 or prog is None or prog.empty or inv is None or inv.empty:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        c, h = b["close"], b["high"]
        iv, val = inv.reindex(b.index), prog["value"].reindex(b.index)
        feats["ma60"][code] = c / c.rolling(60).mean() - 1
        feats["ma120"][code] = c / c.rolling(120).mean() - 1
        feats["hi52"][code] = c / h.rolling(252).max() - 1
        feats["rs"][code] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
        r5 = c / c.shift(5) - 1
        r5_all[code] = r5
        bm = bench[market_of(code, kos)].reindex(c.index)
        ex = (c.shift(-1 - H) / c.shift(-1) - 1) - (bm.shift(-1 - H) / bm.shift(-1) - 1)
        f = pd.DataFrame(index=b.index)
        f["fwd20"] = c.shift(-20) / c - 1
        f["r5"] = r5
        v5, v20 = val.rolling(5, min_periods=4).sum(), val.rolling(20, min_periods=15).sum()
        first = None
        for w in WHO:
            x = iv[w]
            s5 = (x.rolling(5, min_periods=4).sum() * 1e6 / v5).replace([np.inf, -np.inf], np.nan)
            s20 = (x.rolling(20, min_periods=15).sum() * 1e6 / v20).replace([np.inf, -np.inf], np.nan)
            nxt = x[::-1].rolling(20, min_periods=15).sum()[::-1].shift(-1)          # 다음 20일 순매수 합
            g = {"G1": s5 - s20, "G2": s5 - s5.shift(5)}
            ok = x.notna() & ex.notna()
            first = ok if first is None else first | ok
            persist_base[w].append(np.sign(nxt[ok & nxt.notna()]).to_numpy())
            for a, gg in g.items():
                f[f"{w}|{a}"] = gg
                mu, sd = gg.rolling(ZWIN, min_periods=90).mean().shift(1), gg.rolling(ZWIN, min_periods=90).std().shift(1)
                z = (gg - mu) / sd
                for kind, flag in (("매수", (z >= 2) & (z.shift(1) < 2)), ("매도", (z <= -2) & (z.shift(1) > -2))):
                    last = -10 ** 9
                    for i in np.flatnonzero((flag & ok).to_numpy()):
                        if i - last < COOL:
                            continue
                        last = i
                        events.append((w, a, kind, code, b.index[i], float(ex.iloc[i]), float(np.sign(nxt.iloc[i])) if nxt.iloc[i] == nxt.iloc[i] else np.nan))
        fwd_all[code] = ex.where(first).astype("float32")
        hold.append(f.loc[b.index.intersection(days)].assign(code=code))
    print("종목", len(fwd_all), "사건", len(events), flush=True)

    rk = [pd.DataFrame(feats[k]).rank(axis=1, pct=True) for k in feats]
    trend = (sum(rk) / 4).astype("float32")
    del feats
    R5 = pd.DataFrame(r5_all)
    res = {"(a) 종목 간 순위": {}, "(b) 자기 기준 급변 사건": {}}

    # (a)
    d = pd.concat(hold)
    d.index.name = "date"
    d["x20"] = d["fwd20"] - d.groupby(level=0)["fwd20"].transform("mean")
    d = d.reset_index().merge(long_of(trend, "trend"), on=["date", "code"], how="left").set_index("date")
    d["reg"] = reg.reindex(d.index).to_numpy()
    for g in REGS:
        x0 = d[d.reg == g]
        out = {}
        for w in WHO:
            for a in ACC:
                col = f"{w}|{a}"
                x = x0[[col, "r5", "trend", "x20"]].dropna()
                cell = {"통제 없음": judge(spreads(x, col, "x20"), rng),
                        "5일 수익률 3분위 안": judge(within(x, "r5", col), rng),
                        "추세 강도 3분위 안": judge(within(x, "trend", col), rng)}
                out[f"{w} {a}"] = cell
                print("(a)", g, w, a, {k: (v.get("앞", [None])[0], v.get("최근", [None])[0], v.get("verdict")) for k, v in cell.items()}, flush=True)
        res["(a) 종목 간 순위"][g] = out

    # (b) — 평소 비율은 날짜 × 종목 행렬로(메모리 절약)
    del d, hold
    EX = pd.DataFrame(fwd_all).astype("float32")
    del fwd_all
    T3 = tert_of(trend).reindex(index=EX.index, columns=EX.columns).to_numpy(np.float32)
    R3 = tert_of(R5).reindex(index=EX.index, columns=EX.columns).to_numpy(np.float32)
    del rk, R5
    Y = np.where(np.isnan(EX.to_numpy()), np.nan, (EX.to_numpy() > 0).astype(np.float32))
    rg = reg.reindex(EX.index).to_numpy()
    base_reg, base_t, base_r = {}, {}, {}
    for g in REGS:
        m = rg == g
        yy = Y[m]
        base_reg[g] = float(np.nanmean(yy))
        for k in range(3):
            base_t[(g, k)] = float(np.nanmean(np.where(T3[m] == k, yy, np.nan)))
            base_r[(g, k)] = float(np.nanmean(np.where(R3[m] == k, yy, np.nan)))
    pb = {w: {"다음 20일 순매수 > 0 비율": round(float((np.concatenate(v) > 0).mean()), 3)} for w, v in persist_base.items()}
    res["(b) 자기 기준 급변 사건"]["평소"] = {"장세": {k: round(v, 4) for k, v in base_reg.items()},
                                         "장세 × 추세 3분위": {g: [round(base_t[(g, k)], 4) for k in range(3)] for g in REGS},
                                         "장세 × 5일 수익률 3분위": {g: [round(base_r[(g, k)], 4) for k in range(3)] for g in REGS}, "흐름": pb}
    print("(b) 평소", res["(b) 자기 기준 급변 사건"]["평소"], flush=True)
    ev = pd.DataFrame(events, columns=["who", "acc", "kind", "code", "date", "ex", "nsign"]).dropna(subset=["ex"])
    del events
    ev["reg"] = reg.reindex(ev.date).to_numpy()
    ri, ci = EX.index.get_indexer(ev.date), EX.columns.get_indexer(ev.code)
    okk = (ri >= 0) & (ci >= 0)
    ev["t3"] = np.where(okk, T3[ri.clip(0), ci.clip(0)], np.nan)
    ev["r3"] = np.where(okk, R3[ri.clip(0), ci.clip(0)], np.nan)
    ev["y"] = (ev.ex > 0).astype(float)
    ev["exp_t"] = [base_t.get((r, t), np.nan) for r, t in zip(ev.reg, ev.t3)]
    ev["exp_r"] = [base_r.get((r, t), np.nan) for r, t in zip(ev.reg, ev.r3)]
    ev["blk"] = cal.searchsorted(ev.date) // H
    cells = []
    for (w, a, kind, g), q in ev[ev.reg.isin(REGS)].groupby(["who", "acc", "kind", "reg"]):
        base = float(base_reg[g])
        blk = q.groupby("blk").agg(s=("y", "sum"), n=("y", "count")).to_numpy()
        idx = rng.integers(0, len(blk), (N_BOOT, len(blk)))
        lo, hi = np.percentile(blk[idx, 0].sum(1) / blk[idx, 1].sum(1), [2.5, 97.5])
        good = (lambda v: v > base) if kind == "매수" else (lambda v: v < base)
        per = {}
        for pn, m in (("앞", q.date < SPLIT), ("최근", q.date >= SPLIT)):
            per[pn] = {"n": int(m.sum()), "hit": round(float(q.y[m].mean()), 4) if m.any() else None,
                       "평균 초과%": round(float(q.ex[m].mean()) * 100, 2) if m.any() else None}
        sign_ok = all(per[p]["hit"] is not None and good(per[p]["hit"]) for p in per)
        ex_ok = all(per[p]["평균 초과%"] is not None and ((per[p]["평균 초과%"] > 0) == (kind == "매수")) for p in per)
        ci_ok = lo > base if kind == "매수" else hi < base
        adj = lambda col: (round(float((q.y - q[col]).mean()), 4), round(float((q.y - q[col])[q.date < SPLIT].mean()), 4), round(float((q.y - q[col])[q.date >= SPLIT].mean()), 4))
        want = 1.0 if kind == "매수" else -1.0
        cells.append({"주체": w, "가속": a, "사건": kind, "장세": g, "n": int(len(q)), "이김": round(float(q.y.mean()), 4), "CI": [round(lo, 4), round(hi, 4)],
                      "평소": round(base, 4), "기간": per, "5일 수익률 맞춤(전체 · 앞 · 최근)": adj("exp_r"), "추세 맞춤(전체 · 앞 · 최근)": adj("exp_t"),
                      "흐름 지속(다음 20일 같은 방향)": round(float((q.nsign == want).mean()), 3),
                      "판정": "통과" if (ci_ok and sign_ok and ex_ok) else ("같은 쪽(약함)" if sign_ok else "없음")})
        print("(b)", json.dumps(cells[-1], ensure_ascii=False), flush=True)
    res["(b) 자기 기준 급변 사건"]["칸"] = cells
    (results_dir() / "flow_accel.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
