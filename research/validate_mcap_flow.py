"""9.274 누적 순매수의 시가총액 대비 절대량 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_mcap_flow.py   → results/mcap_flow.json · results/mcap_flow_events.csv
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
from rejudge_top_rules import judge
from stock_track.data import kospi_codes, market_of
from universe_all import validation_codes
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

WHO = ("외국인", "기관합계", "연기금")
WINS = (60, 120, 250)
QS = (0.10, 0.05, 0.02, 0.01)
COOL, START = 60, pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    kos = kospi_codes()
    shares = pd.read_csv(data_dir() / "_dart" / "shares.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    per, feats = {}, {k: {} for k in ("ma60", "ma120", "hi52", "rs")}
    for code in validation_codes():
        if code not in shares.index:
            continue
        b = load_bars(LONG_HISTORY, code)
        inv = load_detail(code)
        if b is None or len(b) < 300 or inv is None or inv.empty:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        c, h = b["close"], b["high"]
        feats["ma60"][code] = c / c.rolling(60).mean() - 1
        feats["ma120"][code] = c / c.rolling(120).mean() - 1
        feats["hi52"][code] = c / h.rolling(252).max() - 1
        feats["rs"][code] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
        iv = inv.reindex(b.index)
        mcap = c * float(shares[code])
        bm = bench[market_of(code, kos)].reindex(c.index)
        f = pd.DataFrame(index=b.index)
        for hz in (20, 60):
            f[f"ex{hz}"] = (c.shift(-1 - hz) / c.shift(-1) - 1) - (bm.shift(-1 - hz) / bm.shift(-1) - 1)
        for w in WHO:
            for n in WINS:
                f[f"{w}|{n}"] = iv[w].rolling(n, min_periods=int(n * 0.9)).sum() * 1e6 / mcap
        f = f[f.index >= START].astype("float32")
        per[code] = f
    print("종목", len(per), flush=True)
    rk = [pd.DataFrame(feats[k]).rank(axis=1, pct=True) for k in feats]
    trend = sum(rk) / 4
    del feats, rk
    T3 = trend.apply(lambda r: pd.qcut(r.rank(method="first"), 3, labels=False) if r.notna().sum() > 30 else r * np.nan, axis=1)

    allv = pd.concat(per.values())
    allv["reg"] = reg.reindex(allv.index).to_numpy()
    cols = [f"{w}|{n}" for w in WHO for n in WINS]
    thr = {col: {"매수": {q: float(allv[col].quantile(1 - q)) for q in QS}, "매도": {q: float(allv[col].quantile(q)) for q in QS}} for col in cols}
    base = {hz: allv.groupby("reg")[f"ex{hz}"].mean().to_dict() for hz in (20, 60)}
    del allv
    # 장세 × 추세 3분위 평균
    bt = {20: {}, 60: {}}
    acc = {}
    for code, f in per.items():
        t3 = T3[code].reindex(f.index) if code in T3 else pd.Series(np.nan, index=f.index)
        rr = reg.reindex(f.index)
        for hz in (20, 60):
            g = pd.DataFrame({"x": f[f"ex{hz}"], "r": rr, "t": t3}).dropna()
            for (r_, t_), s in g.groupby(["r", "t"]).x:
                k = (hz, r_, int(t_))
                a = acc.setdefault(k, [0.0, 0])
                a[0] += float(s.sum()); a[1] += len(s)
    for (hz, r_, t_), (s, n) in acc.items():
        bt[hz][(r_, t_)] = s / n
    print("문턱", {k: {d: {q: round(v * 100, 2) for q, v in x.items()} for d, x in vv.items()} for k, vv in thr.items()}, flush=True)

    rows = []
    for code, f in per.items():
        t3 = T3[code].reindex(f.index) if code in T3 else pd.Series(np.nan, index=f.index)
        rr = reg.reindex(f.index).to_numpy()
        for col in cols:
            x = f[col].to_numpy()
            prev = np.r_[np.nan, x[:-1]]
            for side in ("매수", "매도"):
                for q in QS:
                    th = thr[col][side][q]
                    hit = (x >= th) & (prev < th) if side == "매수" else (x <= th) & (prev > th)
                    last = -10 ** 9
                    for i in np.flatnonzero(hit):
                        if i - last < COOL:
                            continue
                        last = i
                        rows.append({"cell": col, "side": side, "q": q, "code": code, "entry_date": f.index[i], "reg": rr[i],
                                     "t3": t3.iloc[i], "ex20": f.ex20.iloc[i], "ex60": f.ex60.iloc[i]})
    ev = pd.DataFrame(rows)
    ev = ev[ev.reg.isin(REGS)]
    for hz in (20, 60):
        ev[f"a{hz}"] = (ev[f"ex{hz}"] - ev.reg.map(base[hz])) * 100
        ev[f"t{hz}"] = (ev[f"ex{hz}"] - [bt[hz].get((r_, int(t_)), np.nan) if t_ == t_ else np.nan for r_, t_ in zip(ev.reg, ev.t3)]) * 100
    ev.to_csv(results_dir() / "mcap_flow_events.csv", index=False, encoding="utf-8-sig")
    print("사건", len(ev), flush=True)

    def jj(x: pd.DataFrame, col: str) -> dict:
        y = x.assign(R=x[col]).dropna(subset=["R"])
        jp, jn = judge(y, rng), judge(y.assign(R=-y.R), rng)
        sign = "+" if jp.get("판정") in ("검증됨", "최근경향", "약함") else "−" if jn.get("판정") in ("검증됨", "최근경향", "약함") else ""
        j = jp if sign != "−" else jn
        return {"n": int(len(y)), "평균": round(float(y.R.mean()), 2), "앞": jp.get("R 앞"), "최근1": jp.get("R 최근1"), "최근2": jp.get("R 최근2"),
                "최근 CI": jp.get("최근 CI"), "판정": (sign + " " + j.get("판정")) if sign else "아님"}

    res = {"문턱(시총 %)": {k: {d: {str(q): round(v * 100, 3) for q, v in x.items()} for d, x in vv.items()} for k, vv in thr.items()},
           "장세 평균 초과%": {str(hz): {k: round(v * 100, 2) for k, v in base[hz].items()} for hz in base}}
    for g in REGS + ("전체",):
        out = {}
        for col in cols:
            for side in ("매수", "매도"):
                for q in QS:
                    x = ev[(ev.cell == col) & (ev.side == side) & (ev.q == q) & ((ev.reg == g) if g != "전체" else True)]
                    cell = {f"{hz}일": jj(x, f"a{hz}") for hz in (20, 60)}
                    cell |= {f"{hz}일 추세 맞춤": jj(x, f"t{hz}") for hz in (20, 60)}
                    out[f"{col} {side} 상위 {int(q * 100)}%"] = cell
                    print(g, col, side, q, {k: (v["n"], v["평균"], v["앞"], v["최근1"], v["최근2"], v["판정"]) for k, v in cell.items()}, flush=True)
        res[g] = out
    (results_dir() / "mcap_flow.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
