"""9.277 – 9.280 허브 테마 가설(VM-Hub 요청) — docs/검증/05_장세.md 사전 등록 그대로.

  H1 미국 섹터 ETF 급등락(±1.5σ · ±2%) → 다음 국내 거래일 연관 테마(갭 · 종가 · 시가→종가, 다른 테마 대비)
  H2 국내 테마 22개 중 상위 5 연속 N일(2 · 3) → 다음 1 · 3 · 5일 초과
  H3 H1 · H2 장세 3분할 / H4 매크로 급변일(H4a 원/달러 2016 – · H4b 네 가지 2024-10 –)

  python research/validate_hub_themes.py   → results/hub_themes.json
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

from rejudge_top_rules import judge, judge_diff, pf
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

HUB = _ROOT.parent / "VM-Hub"
GLOBAL = _ROOT.parent / "VM-SPC_Global"
_sys.path.insert(0, str(HUB / "2_kr_market"))
_sys.path.insert(0, str(HUB / "3_us_market"))
from themes import GROUPS          # noqa: E402  허브 정의 그대로(읽기만)
from us_themes import KR_LINK      # noqa: E402

START = pd.Timestamp("2016-01-01")
BAD = 0.35                          # 종목 하루 |등락| > 35% = 자료 오류
MIN_N, MIN_THEMES, TOP_N = 3, 18, 5
REGS = ("상승장", "횡보·전환", "하락장")
KEYS = ["code", "entry_date", "R"]


# ── 테마 패널 ──────────────────────────────────────────────
def theme_codes() -> dict[str, tuple[list[str], list[str]]]:
    wl = json.loads((_ROOT / "basket_watchlist.json").read_text(encoding="utf-8"))
    targets = {t["target"]["code"] for t in wl["themes"].values()}
    out = {}
    for g, baskets, _ in GROUPS:
        codes = sorted({p.stem for b in baskets if (data_dir() / b).exists() for p in (data_dir() / b).glob("*.csv")
                        if p.stem.isdigit() and p.stem not in targets})
        out[g] = (codes, baskets)
    return out


def stock_bars(code: str, baskets: list[str]) -> pd.DataFrame | None:
    b = load_bars(LONG_HISTORY, code)
    if b is None:
        for bk in baskets:
            b = load_bars(bk, code)
            if b is not None:
                break
    return None if b is None else b[(b.open > 0)][["open", "close"]]


def panels(cal: pd.DatetimeIndex) -> dict:
    """테마별 일간 갭 · 종가 · 시가→종가, h일 앞 누적(종가 진입 · 다음날 시가 진입)."""
    tc = theme_codes()
    cache: dict[str, pd.DataFrame] = {}
    out = {k: {} for k in ("gap", "cc", "oc", "n")}
    fw = {(h, e): {} for h in (1, 3, 5) for e in ("close", "open")}
    for g, (codes, baskets) in tc.items():
        C, O = {}, {}
        for c in codes:
            if c not in cache:
                b = stock_bars(c, baskets)
                cache[c] = None if b is None else b.reindex(cal)
            if cache[c] is not None:
                C[c], O[c] = cache[c]["close"], cache[c]["open"]
        C, O = pd.DataFrame(C), pd.DataFrame(O)
        pc = C.shift(1)
        cc, gap, oc = C / pc - 1, O / pc - 1, C / O - 1
        bad = (cc.abs() > BAD) | (gap.abs() > BAD)
        cc, gap, oc = cc.mask(bad), gap.mask(bad), oc.mask(bad)
        n = cc.notna().sum(1)
        for k, v in (("gap", gap), ("cc", cc), ("oc", oc)):
            out[k][g] = v.mean(1).where(n >= MIN_N)
        out["n"][g] = n
        badf = bad.astype(float)
        for h in (1, 3, 5):
            win_bad = badf[::-1].rolling(h, min_periods=1).max()[::-1].shift(-1)   # t+1 .. t+h 중 오류 하루라도
            for e in ("close", "open"):
                base = C if e == "close" else O.shift(-1)
                r = (C.shift(-h) / base - 1).mask(win_bad > 0)
                fw[(h, e)][g] = r.mean(1).where(r.notna().sum(1) >= MIN_N)
    res = {k: pd.DataFrame(v) for k, v in out.items()}
    res["fw"] = {k: pd.DataFrame(v) for k, v in fw.items()}
    print("테마", len(tc), "종목", sum(v is not None for v in cache.values()), "/", len(cache), flush=True)
    return res


def rel(df: pd.DataFrame) -> pd.DataFrame:
    """같은 날 나머지 테마 평균 대비."""
    s, n = df.sum(1), df.notna().sum(1)
    others = (s.to_numpy()[:, None] - df.to_numpy()) / (n.to_numpy()[:, None] - 1)
    return df - pd.DataFrame(others, index=df.index, columns=df.columns)


# ── 공통 요약 ──────────────────────────────────────────────
def summ(x: pd.DataFrame, rng, base: float | None = None) -> dict:
    j = judge(x[KEYS], rng)
    v = x.R.dropna()
    j.update({"n 전체": int(len(v)), "평균 R 전체": round(float(v.mean()), 3) if len(v) else None,
              "같은 방향 비율": round(float((v > 0).mean()), 3) if len(v) else None,
              "평소 같은 방향 비율": None if base is None else round(base, 3), "수익 배수 전체": pf(v) if len(v) else None})
    return j


def diff_cell(a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    if len(a.dropna(subset=["R"])) < 10 or len(b.dropna(subset=["R"])) < 10:
        return {"판정": "표본 부족", "n": [int(len(a)), int(len(b))]}
    j = judge_diff(a[KEYS], b[KEYS], rng)
    j["n"] = [int(len(a)), int(len(b))]
    j["평균 a · b"] = [round(float(a.R.mean()), 3), round(float(b.R.mean()), 3)]
    return j


# ── 매크로 급변일 ──────────────────────────────────────────
def fx_shock() -> pd.Series:
    fx = pd.read_csv(data_dir() / "_market" / "usdkrw_yahoo.csv", parse_dates=["Date"]).set_index("Date")["Close"]
    fx = fx[fx > 0].sort_index()
    return (fx.pct_change().abs() >= 0.01)


def macro_shock() -> pd.Series:
    m = pd.read_csv(HUB / "4_macro" / "data" / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    m = m[["US_10Y", "USDKRW", "WTI", "VIX"]].dropna(how="all")
    out = pd.Series(False, index=m.index)
    for col, f in (("US_10Y", lambda s: s.diff().abs() >= 0.10), ("USDKRW", lambda s: s.pct_change().abs() >= 0.01),
                   ("WTI", lambda s: s.pct_change().abs() >= 0.04), ("VIX", lambda s: s.pct_change() >= 0.20)):
        s = m[col].dropna()
        out = out | f(s).reindex(m.index, fill_value=False)
    return out


def asof(flag: pd.Series, dates) -> np.ndarray:
    f = flag.sort_index()
    return f.reindex(pd.DatetimeIndex(dates), method="pad").fillna(False).to_numpy(bool)


# ── H1 ─────────────────────────────────────────────────────
def us_etfs() -> dict[str, pd.Series]:
    wl = json.loads((GLOBAL / "basket_watchlist.json").read_text(encoding="utf-8"))
    out = {}
    for th, t in wl["themes"].items():
        if th not in KR_LINK:
            continue
        p = GLOBAL / "data" / t["basket_name"] / f"{t['target']['code']}.csv"
        d = pd.read_csv(p, dtype={"date": str})
        d["date"] = pd.to_datetime(d["date"], format="%Y%m%d")
        out[th] = d.drop_duplicates("date").set_index("date").sort_index()["close"]
    return out


def h1_events(P: dict, cal: pd.DatetimeIndex, reg: pd.Series) -> pd.DataFrame:
    rows = []
    for th, c in us_etfs().items():
        r = c.pct_change()
        sd = r.rolling(60).std().shift(1)
        z = r / sd
        for D in r.index[r.notna()]:                       # 2% 문턱은 σ가 필요 없어 첫 60일도 씀
            k = cal.searchsorted(D, side="right")
            if k >= len(cal):
                continue
            K = cal[k]
            s15 = np.sign(z[D]) if pd.notna(z[D]) and abs(z[D]) >= 1.5 else 0
            for thr, sig in (("1.5σ", s15), ("2%", np.sign(r[D]) if abs(r[D]) >= 0.02 else 0)):
                if sig:
                    rows.append({"thr": thr, "us": th, "theme": KR_LINK[th], "D": D, "entry_date": K, "dir": int(sig)})
    ev = pd.DataFrame(rows)
    # 같은 날 같은 테마: 같은 방향은 한 번, 엇갈리면 뺌
    g = ev.groupby(["thr", "theme", "entry_date"])
    ev = g.agg(dir=("dir", lambda s: s.iloc[0] if s.nunique() == 1 else 0), D=("D", "first"),
               us=("us", lambda s: " · ".join(sorted(set(s))))).reset_index()
    ev = ev[ev.dir != 0].copy()
    ev["code"] = ev.theme
    prev = cal.searchsorted(ev.entry_date) - 1
    ev["reg"] = reg.reindex(cal[prev]).to_numpy()
    ev["fx"] = asof(fx_shock(), ev.D)
    ev["macro"] = asof(macro_shock(), ev.D)
    ev["macro_ok"] = ev.D >= pd.Timestamp("2024-10-02")
    for k in ("gap", "cc", "oc"):
        A, R_ = P[k], rel(P[k])
        idx = [(A.index.get_loc(d), A.columns.get_loc(t)) for d, t in zip(ev.entry_date, ev.theme)]
        ev[f"abs_{k}"] = [A.iat[i, j] * 100 for i, j in idx]
        ev[f"rel_{k}"] = [R_.iat[i, j] * 100 for i, j in idx]
    return ev


def h1(P: dict, cal, reg, rng) -> tuple[dict, pd.DataFrame]:
    ev = h1_events(P, cal, reg)
    lo = ev.entry_date.min()
    res = {"기간": f"{lo:%Y-%m-%d} – {ev.entry_date.max():%Y-%m-%d}"}
    for thr in ("1.5σ", "2%"):
        for k in ("gap", "cc", "oc"):
            for kind in ("rel", "abs"):
                # 평소 같은 방향 비율: 같은 기간 그 테마의 모든 날
                base_df = (rel(P[k]) if kind == "rel" else P[k]).loc[lo:]
                for dname, dsel in (("합침", None), ("상승", 1), ("하락", -1)):
                    x = ev[(ev.thr == thr) & ((ev.dir == dsel) if dsel else True)].copy()
                    x["R"] = x.dir * x[f"{kind}_{k}"]
                    x = x.dropna(subset=["R"])
                    base = float(np.mean([(base_df[t] * d > 0).sum() / base_df[t].notna().sum() for t, d in zip(x.theme, x.dir)])) if len(x) else None
                    res[f"{thr} · {k} · {kind} · {dname}"] = summ(x, rng, base)
    print("H1", {kk: (v.get("n 전체"), v.get("평균 R 전체"), v.get("같은 방향 비율"), v.get("평소 같은 방향 비율"), v.get("판정"))
                 for kk, v in res.items() if isinstance(v, dict) and "합침" in kk}, flush=True)
    return res, ev


# ── H2 ─────────────────────────────────────────────────────
def h2_events(P: dict, reg: pd.Series) -> pd.DataFrame:
    cc = P["cc"].loc[START:]
    ok = cc.notna().sum(1) >= MIN_THEMES
    rk = cc[ok].rank(axis=1, ascending=False)
    top = (rk <= TOP_N).reindex(cc.index, fill_value=False)
    rows = []
    for t in top.columns:
        s = top[t].to_numpy()
        run = 0
        for i, on in enumerate(s):
            run = run + 1 if on else 0
            if run in (2, 3):
                rows.append({"theme": t, "entry_date": top.index[i], "N": run})
    ev = pd.DataFrame(rows)
    ev["code"] = ev.theme
    ev["reg"] = reg.reindex(ev.entry_date).to_numpy()
    ev["fx"] = asof(fx_shock(), ev.entry_date)
    ev["macro"] = asof(macro_shock(), ev.entry_date)
    ev["macro_ok"] = ev.entry_date >= pd.Timestamp("2024-10-02")
    for (h, e), df in P["fw"].items():
        R_ = rel(df)
        ev[f"h{h}_{e}"] = [R_.at[d, t] * 100 if d in R_.index else np.nan for d, t in zip(ev.entry_date, ev.theme)]
    return ev


def h2(P: dict, reg, rng) -> tuple[dict, pd.DataFrame]:
    ev = h2_events(P, reg)
    res = {}
    for N in (2, 3):
        for h in (1, 3, 5):
            for e in ("close", "open"):
                base_df = rel(P["fw"][(h, e)]).loc[START:]
                base = float((base_df > 0).sum().sum() / base_df.notna().sum().sum())
                x = ev[ev.N == N].assign(R=lambda z: z[f"h{h}_{e}"]).dropna(subset=["R"])
                res[f"N{N} · h{h} · {e}"] = summ(x, rng, base)
    print("H2", {k: (v.get("n 전체"), v.get("R 앞"), v.get("R 최근"), v.get("최근 CI"), v.get("같은 방향 비율"), v.get("평소 같은 방향 비율"), v.get("판정"))
                 for k, v in res.items()}, flush=True)
    return res, ev


# ── H3 · H4 ────────────────────────────────────────────────
def split_cells(sets: dict[str, pd.DataFrame], rng) -> tuple[dict, dict]:
    h3, h4 = {}, {}
    for name, x in sets.items():
        for rg in REGS:
            a, b = x[x.reg == rg], x[x.reg != rg]
            h3[f"{name} · {rg}"] = {"칸": summ(a, rng), "이 장세 − 나머지": diff_cell(a, b, rng)}
        if "H2" in name:
            h4[f"{name} · H4a 원/달러 ±1%"] = {"급변일": summ(x[x.fx], rng), "급변 − 평소": diff_cell(x[x.fx], x[~x.fx], rng)}
        y = x[x.macro_ok]
        h4[f"{name} · H4b 네 가지(2024-10 –)"] = {"급변일": summ(y[y.macro], rng), "평소": summ(y[~y.macro], rng),
                                               "급변 − 평소": diff_cell(y[y.macro], y[~y.macro], rng)}
        if "H1" in name:
            h4[f"{name} · H4a 원/달러 ±1%"] = {"급변일": summ(x[x.fx], rng), "급변 − 평소": diff_cell(x[x.fx], x[~x.fx], rng)}
    return h3, h4


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    P = panels(cal)
    r1, e1 = h1(P, cal, reg, rng)
    r2, e2 = h2(P, reg, rng)
    sets = {"H1 1.5σ · 시가→종가 · 상대": e1[e1.thr == "1.5σ"].assign(R=lambda z: z.dir * z.rel_oc).dropna(subset=["R"])}
    sets["H1 2% · 시가→종가 · 상대"] = e1[e1.thr == "2%"].assign(R=lambda z: z.dir * z.rel_oc).dropna(subset=["R"])
    for N in (2, 3):
        for h in (1, 3, 5):
            sets[f"H2 N{N} · h{h} · 시가"] = e2[e2.N == N].assign(R=lambda z, h=h: z[f"h{h}_open"]).dropna(subset=["R"])
            sets[f"H2 N{N} · h{h} · 종가"] = e2[e2.N == N].assign(R=lambda z, h=h: z[f"h{h}_close"]).dropna(subset=["R"])
    h3, h4 = split_cells(sets, rng)
    for k, v in h3.items():
        print("H3", k, v["칸"].get("n 전체"), v["칸"].get("R 앞"), v["칸"].get("R 최근"), v["칸"].get("판정"), "| 차이", v["이 장세 − 나머지"].get("판정"), flush=True)
    for k, v in h4.items():
        print("H4", k, v["급변일"].get("n 전체"), v["급변일"].get("평균 R 전체"), v["급변일"].get("판정"), "| 차이", v["급변 − 평소"].get("평균 a · b"), v["급변 − 평소"].get("판정"), flush=True)
    res = {"9.277 H1": r1, "9.278 H2": r2, "9.279 H3": h3, "9.280 H4": h4,
           "테마 하루 평균 종목 수": {k: round(float(v.loc[START:].mean()), 1) for k, v in P["n"].items()}}
    (results_dir() / "hub_themes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    e1.to_csv(results_dir() / "hub_themes_h1_events.csv", index=False, encoding="utf-8-sig")
    e2.to_csv(results_dir() / "hub_themes_h2_events.csv", index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
