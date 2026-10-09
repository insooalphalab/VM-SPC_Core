"""9.275 Golden 트래커 발굴 규칙(5대 시그널 중 4개) · 탈락 트리거 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_tracker_signals.py   → results/tracker_signals.json · results/tracker_signals_events.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

from sector import load_reports
from stock_track.data import kospi_codes, market_of
from universe_all import validation_codes
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

HALF, START = pd.Timestamp("2026-03-01"), pd.Timestamp("2025-08-01")
COOL, N_BOOT = 20, 2000
SIGS = ("① 언급 급증", "③ TP 상향", "④ 신규 커버", "⑤ 의견 분열")


def signals(g: pd.DataFrame, d: pd.Timestamp) -> dict:
    w7 = g[(g.date > d - pd.Timedelta(days=7)) & (g.date <= d)]
    prior = g[(g.date > d - pd.Timedelta(days=98)) & (g.date <= d - pd.Timedelta(days=7))]
    n7 = w7.broker.nunique()
    today = g[g.date == d]
    tp = g[(g.date > d - pd.Timedelta(days=120)) & (g.date <= d) & g.tp.notna() & (g.tp > 0)].sort_values("date").groupby("broker").tp.last()
    spread = (tp.max() - tp.min()) / tp.median() if len(tp) >= 3 else np.nan
    return {"① 언급 급증": bool(n7 >= 3 and n7 >= 3 * len(prior) / 13),
            "③ TP 상향": bool((today.dir == "up").any()),
            "④ 신규 커버": bool((today.dir == "new").any()),
            "⑤ 의견 분열": bool(spread == spread and spread >= 0.25),
            "tp 분열": spread, "리포트 수": int(len(today))}


def wk_ci(x: pd.DataFrame, col: str, rng) -> list:
    """주 단위 블록 부트스트랩 평균 CI."""
    g = x.groupby(x.entry_date.dt.to_period("W"))[col].agg(["sum", "count"]).to_numpy()
    if len(g) < 5:
        return [None, None]
    idx = rng.integers(0, len(g), (N_BOOT, len(g)))
    bs = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]


def verdict(a: pd.DataFrame, b: pd.DataFrame, col: str, rng) -> dict:
    """a − b 평균 차이: 월 고정(같은 달 비교 평균을 뺀 값)으로 두 반쪽 · 주 블록 CI."""
    if len(a) < 10 or len(b) < 10:
        return {"n": [len(a), len(b)], "판정": "표본 부족"}
    mb = b.groupby(b.entry_date.dt.to_period("M"))[col].mean()
    y = a.assign(adj=a[col] - a.entry_date.dt.to_period("M").map(mb)).dropna(subset=["adj"])
    h1, h2 = y[y.entry_date < HALF].adj.mean(), y[y.entry_date >= HALF].adj.mean()
    ci = wk_ci(y, "adj", rng)
    pos = h1 > 0 and h2 > 0
    v = "최근경향" if pos and ci[0] is not None and ci[0] > 0 else "약함" if pos else "아님"
    return {"n": [len(a), len(b)], "후보 평균%": round(float(a[col].mean()), 2), "비교 평균%": round(float(b[col].mean()), 2),
            "차이(월 고정)%": round(float(y.adj.mean()), 2), "반쪽 1 / 2": [round(float(h1), 2), round(float(h2), 2)], "CI": ci, "판정": v}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    kos = kospi_codes()
    rep = load_reports()
    v = set(validation_codes())
    rep = rep[rep.code.isin(v) & (rep.date >= START)].copy()
    rep["tp"] = pd.to_numeric(rep.tp, errors="coerce")
    bench = {"KOSPI": load_bars(LONG_HISTORY, "069500")["close"], "KOSDAQ": load_bars(LONG_HISTORY, "229200")["close"]}
    cal = bench["KOSPI"].index
    shares = pd.read_csv(data_dir() / "_dart" / "shares.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
    rows = []
    for code, g in rep.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 80:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, c = b["open"], b["close"]
        bm = bench[market_of(code, kos)].reindex(b.index).ffill()
        days = sorted(set(g.date))
        last = {"cand": -10 ** 9, "base": -10 ** 9}
        for d in days:
            t = int(b.index.searchsorted(d))                 # 휴장일 작성 → 다음 거래일 종가
            if t >= len(b):
                continue
            s = signals(g, d)
            score = sum(s[k] for k in SIGS)
            grp = "cand" if score >= 2 else "base"
            if t - last[grp] < COOL:
                continue
            last[grp] = t
            row = {"code": code, "date": d, "entry_date": b.index[t], "grp": grp, "score": score, **{k: s[k] for k in SIGS},
                   "tp 분열": s["tp 분열"], "리포트 수": s["리포트 수"], "ret0": float(c.iloc[t] / c.iloc[t - 1] - 1) if t > 0 else np.nan,
                   "mcap": float(c.iloc[t] * shares.get(code, np.nan))}
            for hz in (20, 60):
                if t + hz < len(b):
                    row[f"x{hz}"] = float((c.iloc[t + hz] / c.iloc[t] - 1) - (bm.iloc[t + hz] / bm.iloc[t] - 1)) * 100
                    row[f"o{hz}"] = float((c.iloc[t + hz] / o.iloc[t + 1] - 1) - (bm.iloc[t + hz] / bm.iloc[t] - 1)) * 100 if t + 1 < len(b) else np.nan
            if grp == "cand":                                # 탈락 트리거 — 식별일 뒤 60거래일 안
                post = g[(g.date > d)]
                post_t = post.assign(t=b.index.searchsorted(post.date))
                post_t = post_t[post_t.t <= t + 60].sort_values("t")
                for nm, rule in (("탈락 원안", "orig"), ("탈락 개정안", "rev")):
                    dn = up = 0
                    hit = None
                    for _, r in post_t.iterrows():
                        dn += r.dir == "down"
                        up += r.dir == "up"
                        if dn >= 2 and (rule == "orig" or dn > up):
                            hit = int(r.t)
                            break
                    if hit is not None and hit + 1 < len(b) and t + 60 < len(b):
                        k = min(hit + 1, t + 60)
                        row[nm] = float((c.iloc[k] / c.iloc[t] - 1) - (bm.iloc[k] / bm.iloc[t] - 1)) * 100
                    elif t + 60 < len(b):
                        row[nm] = row.get("x60")
                    row[nm + " 발동"] = hit is not None
            rows.append(row)
    ev = pd.DataFrame(rows)
    ev.to_csv(results_dir() / "tracker_signals_events.csv", index=False, encoding="utf-8-sig")
    MCAP_RANK = ev.groupby("code").mcap.median().rank(ascending=False).to_dict()   # 대형주 = 리포트 종목 중 시총(현재 주식수 × 종가) 상위 50
    cand, base = ev[ev.grp == "cand"], ev[ev.grp == "base"]
    print("후보", len(cand), "비교", len(base), "점수", cand.score.value_counts().to_dict(), flush=True)
    res = {"건수": {"후보": int(len(cand)), "비교": int(len(base))}}
    for hz in (20, 60):
        res[f"{hz}일 · 식별일 종가(주)"] = verdict(cand.dropna(subset=[f"x{hz}"]), base.dropna(subset=[f"x{hz}"]), f"x{hz}", rng)
        res[f"{hz}일 · 다음 날 시가"] = verdict(cand.dropna(subset=[f"o{hz}"]), base.dropna(subset=[f"o{hz}"]), f"o{hz}", rng)
        for k in SIGS:
            a = ev[ev[k]].dropna(subset=[f"x{hz}"])
            res[f"{hz}일 · 시그널 하나: {k}"] = verdict(a, ev[~ev[k] & (ev.grp == "base")].dropna(subset=[f"x{hz}"]), f"x{hz}", rng)
        cap3 = cand.sort_values(["entry_date", "score", "리포트 수"], ascending=[True, False, False]).groupby("entry_date").head(3)
        res[f"{hz}일 · 일 3종목 상한"] = verdict(cap3.dropna(subset=[f"x{hz}"]), base.dropna(subset=[f"x{hz}"]), f"x{hz}", rng)
        res[f"{hz}일 · 대형주(상위 50) 뺌"] = verdict(cand[cand.code.map(MCAP_RANK).fillna(999) > 50].dropna(subset=[f"x{hz}"]), base.dropna(subset=[f"x{hz}"]), f"x{hz}", rng)
        res[f"{hz}일 · 급등일(+10%) 뺌"] = verdict(cand[cand.ret0 < 0.10].dropna(subset=[f"x{hz}"]), base.dropna(subset=[f"x{hz}"]), f"x{hz}", rng)
        for k, val in res.items():
            if k.startswith(f"{hz}일"):
                print(k, val, flush=True)
    for nm in ("탈락 원안", "탈락 개정안"):
        x = cand.dropna(subset=[nm, "x60"])
        d_ = x.assign(adj=x[nm] - x.x60)
        h1, h2 = d_[d_.entry_date < HALF].adj.mean(), d_[d_.entry_date >= HALF].adj.mean()
        res[nm] = {"후보": int(len(x)), "발동": int(x[nm + " 발동"].sum()), "편출 − 60일 보유(전체 평균%)": round(float(d_.adj.mean()), 2),
                   "발동한 것만": round(float(d_[d_[nm + " 발동"]].adj.mean()), 2) if d_[nm + " 발동"].any() else None,
                   "반쪽 1 / 2": [round(float(h1), 2), round(float(h2), 2)], "CI": wk_ci(d_, "adj", rng),
                   "판정": "최근경향" if h1 > 0 and h2 > 0 and (wk_ci(d_, "adj", rng)[0] or -1) > 0 else "약함" if h1 > 0 and h2 > 0 else "아님"}
        print(nm, res[nm], flush=True)
    (results_dir() / "tracker_signals.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
