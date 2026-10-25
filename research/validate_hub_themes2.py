"""9.281 – 9.285 허브 테마 가설 넓히기(VM-Hub 요청 2) — docs/검증/05_장세.md 사전 등록 그대로.

  A 미국 섹터 → 국내 테마(문턱 7 · 방향 · 기간 · 갭 페이드 · 2일 연속 · 5일 추세 · 구성 폭)
  B 종목 짝 · 테마 대장주 · 지수 / C 국내 테마(하위 · 긴 연속 · 폭 · 1위 · 모멘텀) / D 조합 / E 테마 뉴스 언급
  모든 칸을 한 묶음으로 Benjamini – Hochberg(q ≤ 0.10), 살아남은 칸 = q ≤ 0.10 그리고 그 방향 judge 검증됨 · 최근경향.

  python research/validate_hub_themes2.py   → results/hub_themes2.json · hub_themes2_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import os
import sys
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

import validate_box as vb
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT
from validate_hub_themes import BAD, GLOBAL, HUB, MIN_N, MIN_THEMES, REGS, START, fx_shock, asof, stock_bars, theme_codes, us_etfs
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

from themes import GROUPS, _names, _watchlist   # noqa: E402  (validate_hub_themes 가 허브 경로를 넣어 둠)
from us_themes import KR_LINK                    # noqa: E402

KEYS = ["code", "entry_date", "R"]
HS = (1, 3, 5, 20)
US_START = pd.Timestamp("2023-10-01")
CELLS: list[dict] = []
RNG = np.random.default_rng(0)


# ── 국내 패널 ──────────────────────────────────────────────
def kr_panels(cal: pd.DatetimeIndex) -> dict:
    tc = theme_codes()
    cache: dict = {}
    P = {k: {} for k in ("gap", "cc", "oc", "br5", "lead_oc")}
    FO = {h: {} for h in HS}          # 진입일 e 시가 → e+h−1 종가 (e 기준 색인)
    FC = {h: {} for h in HS}          # 신호일 t 종가 → t+h 종가 (t 기준 색인)
    for g, (codes, baskets) in tc.items():
        C, O, V = {}, {}, {}
        for c in codes:
            if c not in cache:
                b = load_bars(LONG_HISTORY, c)
                if b is None:
                    for bk in baskets:
                        b = load_bars(bk, c)
                        if b is not None:
                            break
                cache[c] = None if b is None else b[b.open > 0].reindex(cal)
            if cache[c] is not None:
                C[c], O[c], V[c] = cache[c]["close"], cache[c]["open"], cache[c]["volume"]
        C, O, V = pd.DataFrame(C), pd.DataFrame(O), pd.DataFrame(V)
        pc = C.shift(1)
        cc, gap, oc = C / pc - 1, O / pc - 1, C / O - 1
        bad = (cc.abs() > BAD) | (gap.abs() > BAD)
        cc, gap, oc = cc.mask(bad), gap.mask(bad), oc.mask(bad)
        n = cc.notna().sum(1)
        ok = n >= MIN_N
        P["gap"][g], P["cc"][g], P["oc"][g] = gap.mean(1).where(ok), cc.mean(1).where(ok), oc.mean(1).where(ok)
        P["br5"][g] = ((cc >= 0.05).sum(1) / n).where(ok)
        tv = (C * V).rolling(20, min_periods=10).mean().shift(1)            # 직전 20일 평균 거래대금(진입일 전날까지)
        top2 = tv.rank(axis=1, ascending=False) <= 2
        P["lead_oc"][g] = oc.where(top2).mean(1).where(ok)
        badf = bad.astype(float)
        for h in HS:
            fwd_bad = badf[::-1].rolling(h, min_periods=1).max()[::-1]           # e .. e+h−1
            ro = (C.shift(-(h - 1)) / O - 1).mask(fwd_bad > 0)
            FO[h][g] = ro.mean(1).where(ro.notna().sum(1) >= MIN_N)
            rc = (C.shift(-h) / C - 1).mask(fwd_bad.shift(-1) > 0)
            FC[h][g] = rc.mean(1).where(rc.notna().sum(1) >= MIN_N)
    out = {k: pd.DataFrame(v) * (100 if k not in ("br5",) else 1) for k, v in P.items()}
    out["FO"] = {h: pd.DataFrame(v) * 100 for h, v in FO.items()}
    out["FC"] = {h: pd.DataFrame(v) * 100 for h, v in FC.items()}
    cc = out["cc"]
    okd = cc.notna().sum(1) >= MIN_THEMES
    out["rank"] = cc[okd].rank(axis=1, ascending=False).reindex(cc.index)
    out["rank_lo"] = cc[okd].rank(axis=1, ascending=True).reindex(cc.index)
    lv = np.log1p(cc.fillna(0) / 100).cumsum()
    for L in (5, 20):
        m = (lv - lv.shift(L))[okd]
        out[f"mrank{L}"] = m.rank(axis=1, ascending=False).reindex(cc.index)
        out[f"mrank{L}_lo"] = m.rank(axis=1, ascending=True).reindex(cc.index)
    return out


def rel(df: pd.DataFrame) -> pd.DataFrame:
    s, n = df.sum(1), df.notna().sum(1)
    others = (s.to_numpy()[:, None] - df.to_numpy()) / (n.to_numpy()[:, None] - 1)
    return df - pd.DataFrame(others, index=df.index, columns=df.columns)


def pick(df: pd.DataFrame, dates, cols) -> np.ndarray:
    ri = df.index.get_indexer(pd.DatetimeIndex(dates))
    ci = df.columns.get_indexer(list(cols))
    v = df.to_numpy()
    return np.array([v[r, c] if r >= 0 and c >= 0 else np.nan for r, c in zip(ri, ci)], float)


# ── 판정 · 기록 ────────────────────────────────────────────
US_FULL = True    # 9.286: 미국 2015-10 – 백필 뒤 — 미국 칸도 국내 칸과 같은 judge · 최근 기간 p (False = 9.281 당시 방식)


def boot_p(x: pd.DataFrame, us: bool) -> float | None:
    r = x if us and not US_FULL else x[x.entry_date >= SPLIT]
    r = r.dropna(subset=["R"])
    if len(r) < 30:
        return None
    blk = np.busday_count(np.datetime64("2000-01-03"), r.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.R.sum(), len(y)) for _, y in r.assign(b=blk).groupby("b")], float)
    s = agg[RNG.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    m = s[:, 0] / s[:, 1]
    return float(max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1 / vb.N_BOOT))


def judge_us(x: pd.DataFrame) -> dict:
    """미국 자료 칸: 최근1 조건만 뺀 judge(최대 최근경향) — 사전 등록."""
    j = judge(x[KEYS], RNG)
    if US_FULL or j.get("판정", "").startswith("표본 부족"):
        return j
    pos = all(j.get(k) is not None and j[k] > 0 for k in ("R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근", "주 균등 R"))
    j["판정"] = "최근경향" if pos and j["최근 CI"][0] > 0 else "약함" if pos else "아님"
    return j


def cell(cid: str, x: pd.DataFrame, us: bool = False, base: float | None = None, note: str = "") -> dict:
    x = x.dropna(subset=["R"])
    jf = judge_us if us else (lambda d: judge(d[KEYS], RNG))
    if len(x) < 30:
        c = {"칸": cid, "n": int(len(x)), "판정": "표본 부족", "반대 방향 판정": "표본 부족", "p": None, "us": us, "note": note}
    else:
        j, jo = jf(x), jf(x.assign(R=-x.R))
        c = {"칸": cid, "n": int(len(x)), "n 앞/최근": j.get("n 앞/최근"), "R 앞": j.get("R 앞"), "R 최근1": j.get("R 최근1"),
             "R 최근2": j.get("R 최근2"), "R 최근": j.get("R 최근"), "최근 CI": j.get("최근 CI"),
             "상위1% 뺀": j.get("상위1% 뺀 최근"), "상위1주 뺀": j.get("상위1주 뺀 최근"), "주 균등": j.get("주 균등 R"),
             "승률": round(float((x.R > 0).mean()), 3), "평소": None if base is None else round(base, 3),
             "수익 배수": j.get("수익 배수"), "판정": j.get("판정"), "반대 방향 판정": jo.get("판정"), "p": boot_p(x, us), "us": us, "note": note}
    CELLS.append(c)
    return c


def diff(cid: str, a: pd.DataFrame, b: pd.DataFrame) -> dict:
    a, b = a.dropna(subset=["R"]), b.dropna(subset=["R"])
    if len(a) < 10 or len(b) < 10:
        d = {"칸": cid, "판정": "표본 부족", "n": [len(a), len(b)]}
    else:
        j = judge_diff(a[KEYS], b[KEYS], RNG)
        d = {"칸": cid, "n": [len(a), len(b)], "평균 a · b": [round(float(a.R.mean()), 3), round(float(b.R.mean()), 3)],
             "앞": j["앞"], "최근": j["최근"], "최근 CI": j["최근 CI"], "판정": j["판정"]}
    DIFFS.append(d)
    return d


DIFFS: list[dict] = []


def base_rate(meas: pd.DataFrame, dirs: np.ndarray, lo, hi) -> float | None:
    m = meas.loc[lo:hi].to_numpy().ravel()
    m = m[~np.isnan(m)]
    if not len(m) or not len(dirs):
        return None
    up, dn = (m > 0).mean(), (m < 0).mean()
    return float(np.mean(np.where(dirs > 0, up, dn)))


# ── 미국 쪽 ────────────────────────────────────────────────
def us_sectors() -> dict[str, dict]:
    wl = json.loads((GLOBAL / "basket_watchlist.json").read_text(encoding="utf-8"))
    out = {}
    for th, t in wl["themes"].items():
        if th not in KR_LINK:
            continue
        d = GLOBAL / "data" / t["basket_name"]
        cl = {}
        for p in d.glob("*.csv"):
            x = pd.read_csv(p, dtype={"date": str})
            x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
            cl[p.stem] = x.drop_duplicates("date").set_index("date").sort_index()["close"]
        C = pd.DataFrame(cl).sort_index()
        etf = t["target"]["code"]
        r = C.pct_change()
        out[th] = {"r": r[etf], "cons": r.drop(columns=[etf]).mean(1), "close": C[etf]}
    return out


def next_kr(cal: pd.DatetimeIndex, D) -> pd.Timestamp | None:
    k = cal.searchsorted(D, side="right")
    return cal[k] if k < len(cal) else None


def dedupe(ev: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = ev.groupby(keys, as_index=False).agg(dir=("dir", lambda s: s.iloc[0] if s.nunique() == 1 else 0),
                                             D=("D", "first"), z=("z", "first"), cons=("cons", "first"))
    return g[g.dir != 0].copy()


def us_events(US: dict, cal, thr: str) -> pd.DataFrame:
    rows = []
    for th, s in US.items():
        r = s["r"]
        sd = r.rolling(60).std().shift(1)
        z = r / sd
        kind, v = thr[-1], float(thr[:-1])
        for D in r.index[r.notna()]:
            if kind == "σ":
                if pd.isna(z[D]) or abs(z[D]) < v:
                    continue
                sig = np.sign(z[D])
            else:
                if abs(r[D]) < v / 100:
                    continue
                sig = np.sign(r[D])
            K = next_kr(cal, D)
            if K is not None:
                rows.append({"theme": KR_LINK[th], "us": th, "D": D, "entry_date": K, "dir": int(sig), "z": z[D],
                             "cons": float(sig * (s["cons"].get(D, np.nan) - r[D]) * 100)})
    ev = dedupe(pd.DataFrame(rows), ["theme", "entry_date"])
    ev["code"] = ev.theme
    return ev


def part_a(K: dict, US: dict, cal, reg) -> dict:
    roc = rel(K["oc"])
    rgap = rel(K["gap"])
    rfo = {h: rel(K["FO"][h]) for h in (3, 5)}
    res, EV = {}, {}
    for thr in ("1σ", "1.5σ", "2σ", "2.5σ", "1%", "2%", "3%"):
        ev = us_events(US, cal, thr)
        ev["oc"] = pick(roc, ev.entry_date, ev.theme)
        ev["gap"] = pick(rgap, ev.entry_date, ev.theme)
        for h in (3, 5):
            ev[f"fo{h}"] = pick(rfo[h], ev.entry_date, ev.theme)
        EV[thr] = ev
        lo, hi = ev.entry_date.min(), ev.entry_date.max()
        x = ev.assign(R=ev.dir * ev.oc)
        res[f"A1 {thr} 시가→종가"] = cell(f"A1 {thr} 시가→종가", x, True, base_rate(roc, x.dir.to_numpy(), lo, hi))
        for dn, dv in (("급등", 1), ("급락", -1)):
            y = x[x.dir == dv]
            res[f"A2 {thr} {dn}"] = cell(f"A2 {thr} {dn} 시가→종가", y, True, base_rate(roc, y.dir.to_numpy(), lo, hi))
    for thr in ("1.5σ", "2%"):
        ev = EV[thr]
        lo, hi = ev.entry_date.min(), ev.entry_date.max()
        for h in (3, 5):
            x = ev.assign(R=ev.dir * ev[f"fo{h}"])
            res[f"A3 {thr} {h}일"] = cell(f"A3 {thr} K 시가→{h}일 누적", x, True, base_rate(rfo[h], x.dir.to_numpy(), lo, hi))
        g = ev.dir * ev.gap
        top = g >= g.quantile(2 / 3)
        x = ev.assign(R=ev.dir * ev.oc)
        res[f"A4 {thr} 갭 상위 1/3"] = cell(f"A4 {thr} 갭 상위 1/3 시가→종가(음 = 페이드)", x[top], True, base_rate(roc, x[top].dir.to_numpy(), lo, hi))
        res[f"A4 {thr} 갭 나머지"] = cell(f"A4 {thr} 갭 나머지 시가→종가", x[~top], True, base_rate(roc, x[~top].dir.to_numpy(), lo, hi))
        diff(f"A4 {thr} 갭 상위 1/3 − 나머지", x[top], x[~top])
    # A5 이틀 연속 ±1σ
    rows = []
    for th, s in US.items():
        r = s["r"]
        z = r / r.rolling(60).std().shift(1)
        for i in range(1, len(z)):
            a, b = z.iloc[i - 1], z.iloc[i]
            if pd.notna(a) and pd.notna(b) and abs(a) >= 1 and abs(b) >= 1 and np.sign(a) == np.sign(b):
                Kd = next_kr(cal, z.index[i])
                if Kd is not None:
                    rows.append({"theme": KR_LINK[th], "D": z.index[i], "entry_date": Kd, "dir": int(np.sign(b)), "z": b, "cons": np.nan})
    ev = dedupe(pd.DataFrame(rows), ["theme", "entry_date"]).assign(code=lambda z: z.theme)
    ev["oc"] = pick(roc, ev.entry_date, ev.theme)
    ev["fo3"] = pick(rfo[3], ev.entry_date, ev.theme)
    lo5, hi5 = ev.entry_date.min(), ev.entry_date.max()
    res["A5 시가→종가"] = cell("A5 미국 2일 연속 ±1σ 시가→종가", ev.assign(R=ev.dir * ev.oc), True, base_rate(roc, ev.dir.to_numpy(), lo5, hi5))
    res["A5 3일"] = cell("A5 미국 2일 연속 ±1σ K 시가→3일", ev.assign(R=ev.dir * ev.fo3), True, base_rate(rfo[3], ev.dir.to_numpy(), lo5, hi5))
    # A6 5일 추세 순위
    R5 = pd.DataFrame({th: s["close"].pct_change(5) for th, s in US.items()})
    rk = R5[R5.notna().sum(1) >= 15].rank(axis=1, ascending=False)
    rows = []
    for D, row in rk.iterrows():
        Kd = next_kr(cal, D)
        if Kd is None:
            continue
        n = row.notna().sum()
        for th, v in row.dropna().items():
            if v <= 5 or v > n - 5:
                rows.append({"theme": KR_LINK[th], "D": D, "entry_date": Kd, "dir": 1 if v <= 5 else -1, "z": np.nan, "cons": np.nan})
    ev = dedupe(pd.DataFrame(rows), ["theme", "entry_date"]).assign(code=lambda z: z.theme)
    ev["fo5"] = pick(rfo[5], ev.entry_date, ev.theme)
    for dn, dv in (("상위 5", 1), ("하위 5", -1)):
        y = ev[ev.dir == dv]
        res[f"A6 {dn}"] = cell(f"A6 미국 5일 {dn} → 국내 5일(따라감 +)", y.assign(R=y.dir * y.fo5), True,
                               base_rate(rfo[5], y.dir.to_numpy(), y.entry_date.min(), y.entry_date.max()))
    # A7 구성 폭
    ev = EV["1.5σ"]
    x = ev.assign(R=ev.dir * ev.oc)
    s, w = x[x.cons > 0], x[x.cons <= 0]
    lo, hi = ev.entry_date.min(), ev.entry_date.max()
    res["A7 구성 강함"] = cell("A7 1.5σ 구성 종목 > ETF 시가→종가", s, True, base_rate(roc, s.dir.to_numpy(), lo, hi))
    res["A7 구성 약함"] = cell("A7 1.5σ 구성 종목 ≤ ETF 시가→종가", w, True, base_rate(roc, w.dir.to_numpy(), lo, hi))
    diff("A7 구성 강함 − 약함", s, w)
    print("A", {k: (v["n"], v.get("R 최근"), v["판정"], v["반대 방향 판정"], v["p"]) for k, v in res.items()}, flush=True)
    return res, EV


# ── B ──────────────────────────────────────────────────────
PAIRS = {"NVDA": ["000660", "005930", "042700"], "MU": ["000660", "005930", "042700"], "AVGO": ["000660", "005930", "042700"],
         "AMD": ["000660", "005930", "042700"], "TSLA": ["373220", "006400"], "CEG": ["034020", "052690"],
         "SMR": ["034020", "052690"], "OKLO": ["034020", "052690"], "LMT": ["012450", "079550"], "RTX": ["012450", "079550"]}


def us_close(tk: str) -> pd.Series | None:
    f = sorted((GLOBAL / "data").glob(f"*/{tk}.csv"))
    if not f:
        return None
    x = pd.read_csv(f[0], dtype={"date": str})
    x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
    return x.drop_duplicates("date").set_index("date").sort_index()["close"]


def kr_meas(code: str, cal) -> pd.DataFrame:
    b = load_bars(LONG_HISTORY, code)
    b = b[b.open > 0].reindex(cal)
    c, o = b.close, b.open
    return pd.DataFrame({"gap": (o / c.shift(1) - 1) * 100, "oc": (c / o - 1) * 100, "fo3": (c.shift(-2) / o - 1) * 100})


def part_b(K: dict, US: dict, cal) -> dict:
    res = {}
    k200 = kr_meas("069500", cal)
    rows = []
    for tk, kcodes in PAIRS.items():
        c = us_close(tk)
        if c is None:
            print("없음", tk)
            continue
        r = c.pct_change()
        z = r / r.rolling(60).std().shift(1)
        for thr in ("1.5σ", "3%"):
            for D in r.index[r.notna()]:
                v = z[D] if thr == "1.5σ" else r[D]
                if pd.isna(v) or abs(v) < (1.5 if thr == "1.5σ" else 0.03):
                    continue
                Kd = next_kr(cal, D)
                if Kd is None:
                    continue
                for kc in kcodes:
                    rows.append({"thr": thr, "kc": kc, "us": tk, "D": D, "entry_date": Kd, "dir": int(np.sign(v)), "z": np.nan, "cons": np.nan})
    ev = dedupe(pd.DataFrame(rows), ["thr", "kc", "entry_date"])
    ev["code"] = ev.kc
    meas = {kc: kr_meas(kc, cal) for kc in ev.kc.unique()}
    for m in ("gap", "oc", "fo3"):
        ev[m] = [meas[kc].at[d, m] - k200.at[d, m] if d in meas[kc].index else np.nan for kc, d in zip(ev.kc, ev.entry_date)]
    for thr in ("1.5σ", "3%"):
        e = ev[ev.thr == thr]
        for m, nm in (("gap", "갭"), ("oc", "시가→종가"), ("fo3", "K 시가→3일")):
            mm = pd.DataFrame({kc: meas[kc][m] - k200[m] for kc in meas})
            res[f"B1 {thr} {nm}"] = cell(f"B1 짝 종목 {thr} {nm}(− KODEX 200)", e.assign(R=e.dir * e[m]), True,
                                         base_rate(mm, e.dir.to_numpy(), e.entry_date.min(), e.entry_date.max()))
    res["B1 짝별"] = {f"{kc} {thr}": {"n": int(len(g)), "시가→종가": round(float((g.dir * g.oc).mean()), 3)}
                    for (kc, thr), g in ev.groupby(["kc", "thr"])}
    # B2 대장주
    rl = rel(K["lead_oc"].where(K["oc"].notna()))
    lead_minus = K["lead_oc"] - K["oc"]
    EV = {thr: us_events(US, cal, thr) for thr in ("1.5σ", "2%")}
    for thr, e in EV.items():
        e = e.copy()
        e["lr"] = pick(rl, e.entry_date, e.theme)
        e["lm"] = pick(lead_minus, e.entry_date, e.theme)
        lo, hi, dd = e.entry_date.min(), e.entry_date.max(), e.dir.to_numpy()
        res[f"B2 {thr} 대장 − 다른 테마"] = cell(f"B2 {thr} 대장 2종목 − 다른 테마 시가→종가", e.assign(R=e.dir * e.lr), True, base_rate(rl, dd, lo, hi))
        res[f"B2 {thr} 대장 − 자기 테마"] = cell(f"B2 {thr} 대장 2종목 − 자기 테마 시가→종가", e.assign(R=e.dir * e.lm), True, base_rate(lead_minus, dd, lo, hi))
    # B3 지수
    sox = US["반도체"]
    r = sox["r"]
    z = r / r.rolling(60).std().shift(1)
    for code, nm in (("069500", "KODEX 200"), ("229200", "코스닥150")):
        mk = kr_meas(code, cal)
        for thr in ("1.5σ", "2%"):
            rows = []
            for D in r.index[r.notna()]:
                v = z[D] if thr == "1.5σ" else r[D]
                if pd.isna(v) or abs(v) < (1.5 if thr == "1.5σ" else 0.02):
                    continue
                Kd = next_kr(cal, D)
                if Kd is not None:
                    rows.append({"code": code, "entry_date": Kd, "dir": int(np.sign(v))})
            e = pd.DataFrame(rows)
            lo = e.entry_date.min()
            for m, mn in (("gap", "갭"), ("oc", "시가→종가"), ("fo3", "K 시가→3일")):
                e[m] = mk[m].reindex(e.entry_date).to_numpy()
                res[f"B3 {nm} {thr} {mn}"] = cell(f"B3 SOXX {thr} → {nm} {mn}", e.assign(R=e.dir * e[m]), True,
                                                  base_rate(mk[[m]], e.dir.to_numpy(), lo, e.entry_date.max()))
    print("B", {k: (v["n"], v.get("R 최근"), v["판정"], v["p"]) for k, v in res.items() if "n" in v and isinstance(v.get("n"), int)}, flush=True)
    return res


# ── C ──────────────────────────────────────────────────────
def runs(mask: pd.DataFrame, lens: tuple) -> pd.DataFrame:
    rows = []
    for t in mask.columns:
        run = 0
        for d, on in zip(mask.index, mask[t].to_numpy()):
            run = run + 1 if on else 0
            if run in lens:
                rows.append({"theme": t, "sig": d, "N": run})
    return pd.DataFrame(rows)


def fwd(K: dict, ev: pd.DataFrame, cal, h: int, entry: str) -> np.ndarray:
    if entry == "close":
        return pick(rel(K["FC"][h]), ev.sig, ev.theme)
    nxt = cal[np.minimum(cal.searchsorted(ev.sig, side="right"), len(cal) - 1)]
    return pick(rel(K["FO"][h]), nxt, ev.theme)


RELC: dict = {}


def kr_cells(K, ev: pd.DataFrame, cal, name: str, hs, entries=("open", "close")) -> dict:
    out = {}
    for h in hs:
        for e in entries:
            x = ev.copy()
            x["R"] = fwd(K, ev, cal, h, e)
            x["entry_date"] = x.sig
            x["code"] = x.theme
            meas = rel(K["FO"][h] if e == "open" else K["FC"][h])
            b = base_rate(meas, np.ones(1), x.sig.min(), x.sig.max()) if len(x) else None
            out[f"{name} · {h}일 · {'시가' if e == 'open' else '종가'}"] = cell(f"{name} · {h}일 · {'다음날 시가' if e == 'open' else '종가'}", x, base=b)
    return out


def part_c(K: dict, cal) -> tuple[dict, dict]:
    res, EV = {}, {}
    rk, lo = K["rank"].loc[START:], K["rank_lo"].loc[START:]
    ev = runs(lo <= 5, (2, 3))
    for N in (2, 3):
        EV[f"C1 N{N}"] = ev[ev.N == N]
        res.update(kr_cells(K, ev[ev.N == N], cal, f"C1 하위 5 연속 {N}일(반등 +)", (1, 3, 5)))
    ev = runs(rk <= 5, (4, 5))
    for N in (4, 5):
        EV[f"C2 N{N}"] = ev[ev.N == N]
        res.update(kr_cells(K, ev[ev.N == N], cal, f"C2 상위 5 연속 {N}일", (1, 3, 5)))
    br = K["br5"].loc[START:]
    m = (br >= 1 / 3) & K["rank"].loc[START:].notna()
    ev = pd.DataFrame([{"theme": t, "sig": d} for t in m.columns for d in m.index[m[t].to_numpy()]])
    res.update(kr_cells(K, ev, cal, "C3 +5% 종목 1/3 이상", (1, 3)))
    ev = pd.DataFrame([{"theme": t, "sig": d} for t in rk.columns for d in rk.index[(rk[t] == 1).to_numpy()]])
    res.update(kr_cells(K, ev, cal, "C4 그날 1위", (1,)))
    for L in (5, 20):
        for side, key in (("상위 5(지속 +)", f"mrank{L}"), ("하위 5(반등 +)", f"mrank{L}_lo")):
            mm = K[key].loc[START:] <= 5
            ev = pd.DataFrame([{"theme": t, "sig": d} for t in mm.columns for d in mm.index[mm[t].to_numpy()]])
            EV[f"C5 {L} {side[:4]}"] = ev
            res.update(kr_cells(K, ev, cal, f"C5 {L}일 모멘텀 {side}", (5, 20), ("open",)))
    print("C", {k: (v["n"], v.get("R 앞"), v.get("R 최근"), v["판정"], v["반대 방향 판정"], v["p"]) for k, v in res.items()}, flush=True)
    return res, EV


# ── D ──────────────────────────────────────────────────────
def part_d(K, EVA, EVC, cal, reg) -> dict:
    res = {}
    ev = EVA["1.5σ"].copy()
    prev = cal[cal.searchsorted(ev.entry_date) - 1]
    r_hi, r_lo = pick(K["rank"], prev, ev.theme), pick(K["rank_lo"], prev, ev.theme)
    agree = ((ev.dir > 0) & (r_hi <= 5)) | ((ev.dir < 0) & (r_lo <= 5))
    conf = ((ev.dir > 0) & (r_lo <= 5)) | ((ev.dir < 0) & (r_hi <= 5))
    ev["reg"] = reg.reindex(prev).to_numpy()
    for m, mn in (("oc", "시가→종가"), ("fo3", "K 시가→3일")):
        x = ev.assign(R=ev.dir * ev[m])
        a, c = x[agree.to_numpy()], x[conf.to_numpy()]
        meas = rel(K["oc"]) if m == "oc" else rel(K["FO"][3])
        bb = lambda z: base_rate(meas, z.dir.to_numpy(), x.entry_date.min(), x.entry_date.max()) if len(z) else None
        res[f"D1 같은 방향 {mn}"] = cell(f"D1 미국 1.5σ · 국내 같은 방향 {mn}", a, True, bb(a))
        res[f"D1 반대 {mn}"] = cell(f"D1 미국 1.5σ · 국내 반대 {mn}", c, True, bb(c))
        diff(f"D1 같은 − 반대 {mn}", a, c)
        for rg in REGS:
            res[f"D2 같은 방향 {mn} {rg}"] = cell(f"D2 같은 방향 {mn} · {rg}", a[a.reg == rg], True, bb(a[a.reg == rg]))
            res[f"D2 반대 {mn} {rg}"] = cell(f"D2 반대 {mn} · {rg}", c[c.reg == rg], True, bb(c[c.reg == rg]))
    # D3 원/달러 급변일
    fx = fx_shock()
    for thr in ("1.5σ", "2%"):
        e = EVA[thr]
        x = e.assign(R=e.dir * e.oc)
        f = asof(fx, x.D)
        res[f"D3 A1 {thr} 급변일"] = cell(f"D3 원/달러 급변일 · A1 {thr} 시가→종가", x[f], True,
                                        base_rate(rel(K["oc"]), x[f].dir.to_numpy(), x.entry_date.min(), x.entry_date.max()))
        diff(f"D3 A1 {thr} 급변 − 평소", x[f], x[~f])
    for key, h, nm in (("C1 N2", 1, "C1 하위 2일 · 1일 시가"), ("C2 N4", 1, "C2 상위 4일 · 1일 시가"),
                       ("C5 20 상위 5", 20, "C5 20일 상위 · 20일"), ("C5 20 하위 5", 20, "C5 20일 하위 · 20일")):
        e = EVC[key].copy()
        e["R"] = fwd(K, e, cal, h, "open")
        e["entry_date"], e["code"] = e.sig, e.theme
        f = asof(fx, e.sig)
        res[f"D3 {nm} 급변일"] = cell(f"D3 원/달러 급변일 · {nm}", e[f], base=base_rate(rel(K["FO"][h]), np.ones(1), e.sig.min(), e.sig.max()))
        diff(f"D3 {nm} 급변 − 평소", e[f], e[~f])
    print("D", {k: (v["n"], v.get("R 최근"), v["판정"], v["p"]) for k, v in res.items()}, flush=True)
    return res


# ── E ──────────────────────────────────────────────────────
def mentions(cal) -> dict[str, pd.DataFrame]:
    os.environ.setdefault("V2_DATA_DIR", str(_ROOT / "data"))
    for p in (HUB / "5_news", HUB / "5_news" / "reports", HUB / "5_news" / "core"):
        _sys.path.insert(0, str(p))
    import news_digest as nd
    wl = _watchlist()
    nm = _names(wl)
    tc = theme_codes()
    own: dict[str, str] = {}
    for g, _, _ in GROUPS:
        for c in tc[g][0]:
            n = nm.get(c, "")
            if n:
                own.setdefault(n, g)
    words = {g: list(kw) + [n for n, t in own.items() if t == g and len(n) >= 3 and not n.endswith("증권")] for g, _, kw in GROUPS}
    close_t = {d: (d + timedelta(hours=15, minutes=50)).tz_localize("Asia/Seoul") for d in cal}
    out = {}
    for ch in ("shmstory", "easobi", "ked_epic_ai"):
        rows = []
        ends = pd.DatetimeIndex([close_t[d] for d in cal])
        for m in nd._raw(ch):
            k, title = nd._kind(dict(m))
            if k in ("report", "skip", "disclosure"):
                continue
            hay = m["text"] if ch in nd.CHAT_CH else title
            hit = [g for g, ws in words.items() if any(w in hay for w in ws)]
            if not hit:
                continue
            i = ends.searchsorted(pd.Timestamp(m["t"]), side="left")       # 그날 15:50 이전(포함 안 함)이면 그날
            if i < len(cal):
                for g in hit:
                    rows.append({"d": cal[i], "theme": g})
        df = pd.DataFrame(rows)
        out[ch] = df.groupby(["d", "theme"]).size().unstack(fill_value=0).reindex(index=cal, columns=[g for g, _, _ in GROUPS], fill_value=0)
        print("언급", ch, int(out[ch].to_numpy().sum()), flush=True)
    return out


def part_e(K, cal) -> dict:
    res = {}
    M = mentions(cal)
    s3 = pd.Timestamp("2025-02-01")
    tot = (M["shmstory"] + M["easobi"] + M["ked_epic_ai"]).loc[s3:]
    chn = ((M["shmstory"] > 0).astype(int) + (M["easobi"] > 0).astype(int) + (M["ked_epic_ai"] > 0).astype(int)).loc[s3:]
    base20 = (M["shmstory"] + M["easobi"] + M["ked_epic_ai"]).rolling(20).mean().shift(1).loc[s3:]
    top5 = (K["rank"] <= 5).loc[s3:]
    sigs = {"E1a 급증(글 ≥ 3 · 20일 평균 2배)": (tot >= 3) & (tot >= 2 * base20), "E1a 다채널(3곳 중 2곳 이상)": chn >= 2}
    for nm_, m in list(sigs.items()):
        sigs[nm_.replace("E1a", "E2") + " ∧ 가격 상위 5"] = m & top5
    shm = (M["shmstory"] >= 1).loc[pd.Timestamp("2021-06-01"):]
    for nm_, m in sigs.items():
        ev = pd.DataFrame([{"theme": t, "sig": d} for t in m.columns for d in m.index[m[t].to_numpy()]])
        for h in (1, 3):
            x = ev.copy()
            x["R"] = fwd(K, ev, cal, h, "open")
            x["entry_date"], x["code"] = x.sig, x.theme
            res[f"{nm_} · {h}일"] = cell(f"{nm_} · {h}일 · 다음날 시가", x, True, base_rate(rel(K["FO"][h]), np.ones(1), s3, cal[-1]))
    ev = pd.DataFrame([{"theme": t, "sig": d} for t in shm.columns for d in shm.index[shm[t].to_numpy()]])
    for h in (1, 3):
        x = ev.copy()
        x["R"] = fwd(K, ev, cal, h, "open")
        x["entry_date"], x["code"] = x.sig, x.theme
        res[f"E1b shmstory 언급 · {h}일"] = cell(f"E1b shmstory 언급 ≥ 1 · {h}일 · 다음날 시가", x,
                                              base=base_rate(rel(K["FO"][h]), np.ones(1), pd.Timestamp("2021-06-01"), cal[-1]))
    print("E", {k: (v["n"], v.get("R 최근"), v["판정"], v["p"]) for k, v in res.items()}, flush=True)
    return res


# ── 추가 점검(사전 등록 밖) — 사후 선택 없는 테마 ETF 가격으로 C4 · C5 ─────────
def etf_check(cal) -> list[dict]:
    wl = _watchlist()
    tgt = {t["basket_name"]: t["target"]["code"] for t in wl["themes"].values()}
    FO, cc = {h: {} for h in (1, 5, 20)}, {}
    for g, baskets, _ in GROUPS:
        codes = [tgt[b] for b in baskets if b.endswith("_to_etf") and b in tgt]
        bars = [b for b in (load_bars(LONG_HISTORY, c) for c in codes) if b is not None and b.index[0] <= pd.Timestamp("2018-12-31")]
        if not bars:
            continue
        C = pd.DataFrame({i: b.close for i, b in enumerate(bars)}).reindex(cal)
        O = pd.DataFrame({i: b.open for i, b in enumerate(bars)}).reindex(cal)
        O = O.where(O > 0)
        cc[g] = (C / C.shift(1) - 1).mean(1) * 100
        for h in (1, 5, 20):
            FO[h][g] = (C.shift(-(h - 1)) / O - 1).mean(1) * 100
    cc = pd.DataFrame(cc).loc[START:]
    n = cc.shape[1]
    okd = cc.notna().sum(1) >= n - 2
    out, saved = [], len(CELLS)
    lv = np.log1p(cc.fillna(0) / 100).cumsum()
    R = {h: rel(pd.DataFrame(v)) for h, v in FO.items()}

    def go(name, mask, h):
        ev = pd.DataFrame([{"theme": t, "sig": d} for t in mask.columns for d in mask.index[mask[t].fillna(False).to_numpy(bool)]])
        nxt = cal[np.minimum(cal.searchsorted(ev.sig, side="right"), len(cal) - 1)]
        x = ev.assign(R=pick(R[h], nxt, ev.theme), entry_date=ev.sig, code=ev.theme)
        out.append(cell(f"점검 ETF {n}개 · {name} · {h}일 · 다음날 시가", x, base=base_rate(R[h], np.ones(1), START, cal[-1])))

    rk = cc[okd].rank(axis=1, ascending=False)
    go("그날 1위", rk == 1, 1)
    for L in (5, 20):
        m = (lv - lv.shift(L))[okd]
        for side, asc in (("상위 3(지속 +)", False), ("하위 3(반등 +)", True)):
            r = m.rank(axis=1, ascending=asc) <= 3
            for h in (5, 20):
                go(f"{L}일 모멘텀 {side}", r, h)
    del CELLS[saved:]                      # FDR 묶음(사전 등록 칸)에는 넣지 않음
    print("ETF 점검", n, [(c["칸"], c.get("R 앞"), c.get("R 최근"), c["판정"], c["반대 방향 판정"]) for c in out], flush=True)
    return out


def bh(ps: list) -> list:
    idx = [i for i, p in enumerate(ps) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: ps[i])
    q = [None] * len(ps)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, ps[i] * m / rank)
        q[i] = round(prev, 4)
    return q


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    K = kr_panels(cal)
    US = us_sectors()
    ra, EVA = part_a(K, US, cal, reg)
    rb = part_b(K, US, cal)
    rc, EVC = part_c(K, cal)
    rd = part_d(K, EVA, EVC, cal, reg)
    re_ = part_e(K, cal)
    chk = etf_check(cal)
    qs = bh([c["p"] for c in CELLS])
    GOOD = ("검증됨", "최근경향")
    for c, q in zip(CELLS, qs):
        c["q"] = q
        c["살아남음"] = bool(q is not None and q <= 0.10 and (c["판정"] in GOOD or c["반대 방향 판정"] in GOOD))
        c["살아남은 방향"] = ("정한 방향" if c["판정"] in GOOD else "반대 방향") if c["살아남음"] else ""
    df = pd.DataFrame(CELLS)
    df.to_csv(results_dir() / "hub_themes2_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(DIFFS).to_csv(results_dir() / "hub_themes2_diffs.csv", index=False, encoding="utf-8-sig")
    res = {"칸 수": len(CELLS), "p 있는 칸": int(sum(c["p"] is not None for c in CELLS)),
           "살아남은 칸": [c for c in CELLS if c["살아남음"]], "차이": DIFFS, "칸 전체": CELLS, "추가 점검 ETF(사전 등록 밖)": chk}
    (results_dir() / "hub_themes2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(CELLS), "살아남음", sum(c["살아남음"] for c in CELLS))
    for c in CELLS:
        if c["살아남음"]:
            print("  ", c["칸"], c["n"], c.get("R 앞"), c.get("R 최근"), c.get("최근 CI"), c["판정"], c["반대 방향 판정"], c["q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
