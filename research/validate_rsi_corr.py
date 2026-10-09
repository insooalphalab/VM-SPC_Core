"""9.193 RSI(14)와 현행 규칙 성과의 관계 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_rsi_corr.py   → results/rsi_corr.json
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

from rejudge_top_rules import pf, read
from validate_combined_account import PERIODS
from validate_fail_doe_market import clean
from validate_gap_strategy import cut
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

PS = ("앞", "최근", "최근1", "최근2")
BANDS = [(-1, 40, "<40"), (40, 50, "40–50"), (50, 60, "50–60"), (60, 70, "60–70"), (70, 80, "70–80"), (80, 101, "≥80")]
N_BOOT, BLOCK = 2000, 60


def rsi14(c: pd.Series) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def attach(ev: pd.DataFrame, sig_col: str | None, bars: dict) -> pd.DataFrame:
    out = []
    for code, g in ev.groupby("code"):
        b = bars.get(code)
        if b is None:
            continue
        idx, c = b.index, b["close"]
        r = rsi14(c).to_numpy()
        e20, e60 = (c / c.rolling(n).mean() - 1 for n in (20, 60))
        if sig_col:
            pos = idx.searchsorted(pd.DatetimeIndex(g[sig_col]))
            ok = (pos < len(idx)) & (idx[np.minimum(pos, len(idx) - 1)] == pd.DatetimeIndex(g[sig_col]))
        else:
            pos = idx.searchsorted(pd.DatetimeIndex(g.entry_date)) - 1
            ok = pos >= 0
        pos = np.where(ok, pos, 0)
        gg = g.assign(rsi=np.where(ok, r[pos], np.nan), e20=np.where(ok, e20.to_numpy()[pos], np.nan), e60=np.where(ok, e60.to_numpy()[pos], np.nan))
        out.append(gg)
    return pd.concat(out).dropna(subset=["rsi", "R"]).reset_index(drop=True)


def blocks(x: pd.DataFrame) -> np.ndarray:
    return np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // BLOCK


def spearman_ci(x: pd.DataFrame, a: str, b: str, rng) -> dict:
    if len(x) < 30:
        return {"n": int(len(x))}
    ra, rb = x[a].rank().to_numpy(), x[b].rank().to_numpy()
    bl = blocks(x)
    keys, inv = np.unique(bl, return_inverse=True)
    S = np.zeros((len(keys), 6))
    for j, v in enumerate((np.ones(len(x)), ra, rb, ra * ra, rb * rb, ra * rb)):
        S[:, j] = np.bincount(inv, weights=v, minlength=len(keys))
    def corr(s):
        n, sa, sb, saa, sbb, sab = s
        return (n * sab - sa * sb) / np.sqrt((n * saa - sa * sa) * (n * sbb - sb * sb))
    pt = corr(S.sum(0))
    bs = S[rng.integers(0, len(keys), (N_BOOT, len(keys)))].sum(1)
    n, sa, sb, saa, sbb, sab = bs.T
    cs = (n * sab - sa * sb) / np.sqrt((n * saa - sa * sa) * (n * sbb - sb * sb))
    lo, hi = np.nanpercentile(cs, [2.5, 97.5])
    return {"n": int(len(x)), "ρ": round(float(pt), 3), "CI": [round(float(lo), 3), round(float(hi), 3)]}


def band_stats(x: pd.DataFrame) -> dict:
    out = {}
    for lo, hi, nm in BANDS:
        s = x[(x.rsi >= lo) & (x.rsi < hi)]
        out[nm] = {"n": int(len(s))} if len(s) < 30 else {"n": int(len(s)), "R": round(float(s.R.mean()), 2), "승률": round(float((s.R > 0).mean()), 3), "PF": pf(s.R)}
    return out


def diff_ci(hi: pd.DataFrame, lo: pd.DataFrame, rng) -> dict:
    if len(hi) < 30 or len(lo) < 30:
        return {"n": [len(hi), len(lo)]}
    both = pd.concat([hi.assign(h=1), lo.assign(h=0)])
    keys, inv = np.unique(blocks(both), return_inverse=True)
    S = np.zeros((len(keys), 4))
    for j, v in enumerate((both.R.to_numpy() * both.h.to_numpy(), both.h.to_numpy(), both.R.to_numpy() * (1 - both.h.to_numpy()), 1 - both.h.to_numpy())):
        S[:, j] = np.bincount(inv, weights=v, minlength=len(keys))
    pt = S[:, 0].sum() / S[:, 1].sum() - S[:, 2].sum() / S[:, 3].sum()
    bs = S[rng.integers(0, len(keys), (N_BOOT, len(keys)))].sum(1)
    d = bs[:, 0] / bs[:, 1] - bs[:, 2] / bs[:, 3]
    lo_, hi_ = np.nanpercentile(d, [2.5, 97.5])
    return {"n": [len(hi), len(lo)], "상위R": round(float(hi.R.mean()), 2), "하위R": round(float(lo.R.mean()), 2), "차이": round(float(pt), 2), "CI": [round(float(lo_), 2), round(float(hi_), 2)]}


def analyse(x: pd.DataFrame, rng, extra: list[str]) -> dict:
    cuts = {p: cut(x, *PERIODS[p]) for p in PS}
    q1, q2 = x[x.entry_date < PERIODS["최근"][0]].rsi.quantile([1 / 3, 2 / 3])
    res = {"RSI 분포(앞/최근)": {p: [round(float(v), 1) for v in cuts[p].rsi.quantile([0.1, 0.5, 0.9])] for p in ("앞", "최근")},
           "3분위 경계(앞)": [round(float(q1), 1), round(float(q2), 1)],
           "스피어만 RSI−R": {p: spearman_ci(cuts[p], "rsi", "R", rng) for p in PS},
           "구간": {p: band_stats(cuts[p]) for p in PS},
           "상위−하위 1/3": {p: diff_ci(cuts[p][cuts[p].rsi >= q2], cuts[p][cuts[p].rsi <= q1], rng) for p in PS}}
    r = cuts["최근"]
    t99 = r[r.R < r.R.quantile(0.99)]
    res["스피어만 최근(상위1% 뺀)"] = spearman_ci(t99, "rsi", "R", rng)
    res["서술 스피어만"] = {}
    for p in ("앞", "최근"):
        d = {"RSI−이격60": round(float(cuts[p].rsi.corr(cuts[p].e60, method="spearman")), 3),
             "RSI−이격20": round(float(cuts[p].rsi.corr(cuts[p].e20, method="spearman")), 3),
             "이격60−R": round(float(cuts[p].e60.corr(cuts[p].R, method="spearman")), 3)}
        for e in extra:
            d[f"RSI−{e}"] = round(float(cuts[p].rsi.corr(cuts[p][e], method="spearman")), 3)
        res["서술 스피어만"][p] = d
    return res


def verdict(r: dict) -> str:
    ok = {p: r["스피어만 RSI−R"][p].get("n", 0) >= 100 and "CI" in r["스피어만 RSI−R"][p] for p in ("앞", "최근")}
    if not all(ok.values()):
        return "표본 부족"
    sig = {p: (r["스피어만 RSI−R"][p]["CI"][0] > 0 or r["스피어만 RSI−R"][p]["CI"][1] < 0) for p in ("앞", "최근")}
    same = np.sign(r["스피어만 RSI−R"]["앞"]["ρ"]) == np.sign(r["스피어만 RSI−R"]["최근"]["ρ"])
    return "관계 있음" if all(sig.values()) and same else "한 기간만" if any(sig.values()) else "관계 없음"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ex = read("breakout_exits_events")
    ex["R"] = ex["E2 50일선|R"]
    sp = read("spring_breakout_events")
    ex = ex.merge(sp[["code", "entry_date", "rs"]], on=["code", "entry_date"])
    ev = load_events()
    ev = ev[ev.ns >= 20]
    codes = sorted(set(ex.code) | set(ev.code))
    bars = {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        if b is not None and len(b) >= 100:
            bars[c] = clean(b)
    A = attach(ex[["code", "entry_date", "R", "rs"]], None, bars)
    B = attach(ev[["code", "entry_date", "rec_date", "R", "reg"]], "rec_date", bars)
    print("A", len(A), "B", len(B), flush=True)
    sets = {"A 상승장 RS70 돌파 (50일선 청산, 현행)": (A, ["rs"]), "B 대량 복귀일 가짜 이탈 (횡보·하락)": (B, []),
            "B1 횡보·전환": (B[B.reg == "횡보·전환"], []), "B2 하락장": (B[B.reg == "하락장"], [])}
    res = {}
    for k, (x, extra) in sets.items():
        res[k] = analyse(x, rng, extra)
        res[k]["판정"] = verdict(res[k])
        if k.startswith("A"):
            res[k]["사후 서술 RSI≥80 − <80"] = {p: diff_ci(cut(x, *PERIODS[p])[lambda d: d.rsi >= 80], cut(x, *PERIODS[p])[lambda d: d.rsi < 80], rng) for p in PS}
            res[k]["사후 서술 <80 전체"] = {p: {"n": int((cut(x, *PERIODS[p]).rsi < 80).sum()), "R": round(float(cut(x, *PERIODS[p])[lambda d: d.rsi < 80].R.mean()), 2),
                                           "전체 R": round(float(cut(x, *PERIODS[p]).R.mean()), 2)} for p in PS}
        print(k, res[k]["스피어만 RSI−R"], res[k]["판정"], flush=True)
    (results_dir() / "rsi_corr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
