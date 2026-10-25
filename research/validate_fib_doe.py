"""9.347 피보나치 되돌림 · 확장을 큰 파동으로 — 봉 3 × 스윙 기준 5 × 파동 크기 3 × 대상 2 × 방향 2(180조합) × Q1 · Q2 · Q3
— docs/검증/02_패턴_레벨.md 사전 등록 그대로. 지그재그 · 묶기 · 시장 대비는 9.346(validate_elliott_doe)과 같음.

  python research/validate_fib_doe.py   → results/fib_doe.json · fib_doe_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
import validate_elliott_doe as el
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p
import us_base as ub

START = pd.Timestamp("2016-01-01")
BASES = [("pct", 0.10), ("pct", 0.20), ("pct", 0.30), ("atr", 3), ("k", 10)]
BNAME = {("pct", 0.10): "되돌림 10%", ("pct", 0.20): "되돌림 20%", ("pct", 0.30): "되돌림 30%", ("atr", 3): "ATR 3배", ("k", 10): "날 수 10봉"}
BARS = {"일": None, "주": "W-FRI", "월": "M"}
WAIT = {"일": 250, "주": 52, "월": 12}
SIZES = (0.20, 0.40, 0.80)
FIB = (0.382, 0.5, 0.618, 0.786)
FAKE = {x: (round(x - 0.05, 3), round(x + 0.05, 3)) for x in FIB}
LEVELS = sorted(set(FIB) | {v for p in FAKE.values() for v in p})
EXT = (1.272, 1.618, 2.0, 2.618)
HS = (20, 60, 120)
N_BOOT = 2000


def waves(x: pd.DataFrame, mode, par, B: str, up: bool) -> list:
    """파동 기록: (H 날짜, 크기, 깊이, 끝 종류, 확장 e, [(레벨, 진입 근거 봉 날짜)])."""
    h, l, c = x.high.to_numpy(float), x.low.to_numpy(float), x.close.to_numpy(float)
    piv = el.zigzag(h, l, c, mode, par)
    if not up:                                 # 하락 뒤 반등 = 가격을 뒤집은 상승 뒤 눌림
        h, l, c = -l, -h, -c
        piv = [(i, cf, -p, -t) for i, cf, p, t in piv]
    n, idx, out = len(c), x.index, []
    for a, b in zip(piv[:-1], piv[1:]):
        if not (a[3] == -1 and b[3] == 1):
            continue
        i1, i2, conf = a[0], b[0], b[1]
        L, H = l[i1], h[i2]
        R = H - L
        size = abs(H / L - 1) if up else abs(L / H - 1)       # 원 가격: 상승 = H / L − 1, 하락 = 고점 / 저점 − 1
        if R <= 0 or size < SIZES[0] - 1e-9:
            continue
        end, kind = None, "기한"
        seg_l, seg_c = l[i2 + 1:], c[i2 + 1:]
        brk = np.flatnonzero(seg_l < L)
        res = np.flatnonzero(seg_c > H)
        tb = brk[0] if len(brk) else np.inf
        tr = res[0] if len(res) else np.inf
        tw = WAIT[B] - 1
        t = min(tb, tr, tw)
        if i2 + 1 + t >= n:
            continue                            # 아직 안 끝남
        t = int(t)
        end = i2 + 1 + t
        kind = "이탈" if t == tb else "재개" if t == tr else "기한"
        mn = l[i2 + 1:end + 1].min()
        depth = 1.0 if kind == "이탈" else min((H - mn) / R, 1.0)
        e = np.nan
        if kind == "재개":
            C = mn
            nxt = [p for p in piv if p[3] == 1 and p[0] >= end]
            if nxt:
                e = (nxt[0][2] - C) / R
        ev = []
        pre = l[i2 + 1:conf].min() if conf > i2 + 1 else np.inf
        for lv in LEVELS:
            P = H - lv * R
            if pre <= P or conf > end:
                continue
            hit = np.flatnonzero(l[conf:end + 1] <= P)
            if len(hit):
                tt = conf + hit[0]
                if c[tt] >= P:
                    ev.append((lv, idx[tt]))
        out.append((idx[i2], size, depth, kind, e, ev))
    return out


def ratio_boot(dates: pd.Series, vals: np.ndarray, center: float, w: float, side: float, rng) -> dict:
    """x ± w 안 비율 ÷ 옆 두 칸(x ± side, 각 ± w) 평균 — 분기 묶음 부트스트랩."""
    inb = lambda a: (np.abs(vals - a) <= w).astype(float)
    q = pd.PeriodIndex(dates, freq="Q").astype(str)
    g = pd.DataFrame({"q": q, "n": 1.0, "a": inb(center), "s": (inb(center - side) + inb(center + side)) / 2}).groupby("q").sum()
    A = g.to_numpy()
    tot = A.sum(0)
    r = tot[1] / tot[2] if tot[2] > 0 else np.nan
    if len(A) < 4:
        return {"n": int(tot[0]), "배수": None if not np.isfinite(r) else round(float(r), 3), "CI": None, "p": None}
    s = A[rng.integers(0, len(A), (N_BOOT, len(A)))].sum(1)
    with np.errstate(all="ignore"):
        bs = s[:, 1] / s[:, 2]
    bs = bs[np.isfinite(bs) & (bs > 0)]
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    p = float(min(1.0, 2 * min((bs <= 1).mean(), (bs >= 1).mean()))) if len(bs) else None
    return {"n": int(tot[0]), "배수": None if not np.isfinite(r) else round(float(r), 3), "CI": [round(float(lo), 3), round(float(hi), 3)], "p": p}


def ratio_cell(W: pd.DataFrame, col: str, center: float, w: float, side: float, rng) -> dict:
    W = W.dropna(subset=[col])
    e, r = W[W.date < m.SPLIT], W[W.date >= m.SPLIT]
    if len(r) < 30:
        return {"n 앞 · 최근": [len(e), len(r)], "판정": "표본 부족", "p": None}
    je, jr = ratio_boot(e.date, e[col].to_numpy(), center, w, side, rng), ratio_boot(r.date, r[col].to_numpy(), center, w, side, rng)
    fe, fr = je["배수"] or 0, jr["배수"] or 0
    ci = jr["CI"] or [0, 0]
    if fe > 1 and fr > 1 and ci[0] > 1:
        v = "검증됨"
    elif (fr > 1 and ci[0] > 1) or (fe > 1 and fr > 1):
        v = "약함"
    elif fe < 1 and fr < 1 and ci[1] < 1:
        v = "반대(옆보다 적음)"
    else:
        v = "아님"
    return {"n 앞 · 최근": [je["n"], jr["n"]], "배수 앞/최근": [je["배수"], jr["배수"]], "앞 CI": je["CI"], "최근 CI": jr["CI"], "판정": v, "p": jr["p"]}


def market(D: str):
    codes, loader, bench = el.market(D)
    return codes, loader, bench


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    cells, desc = [], {}
    for D in ("국장", "미장"):
        codes, loader, bench = market(D)
        series = {c: b for c in codes if (b := loader(c)) is not None}
        print(D, len(series), flush=True)
        for B, rule in BARS.items():
            bars = {c: el.resample(b, rule) for c, b in series.items()}
            for base in BASES:
                for up in (True, False):
                    W, E = [], []
                    for c, x in bars.items():
                        ws = waves(x, *base, B, up)
                        if not ws:
                            continue
                        for d, size, depth, kind, e, ev in ws:
                            W.append((c, d, size, depth, kind, e))
                            for lv, ed in ev:
                                E.append((c, d, size, lv, ed))
                    W = pd.DataFrame(W, columns=["code", "date", "size", "depth", "kind", "e"])
                    E = pd.DataFrame(E, columns=["code", "date", "size", "lv", "bar_date"])
                    W = W[W.date >= START]
                    E = E[E.date >= START]
                    # Q2 결과: 진입 근거 봉 다음 일봉 시가 → 20 · 60 · 120일 시장 대비
                    if len(E):
                        parts = []
                        for c, g in E.groupby("code"):
                            pos = series[c].index.searchsorted(pd.DatetimeIndex(g.bar_date), side="right")
                            gg = g.assign(entry_date=series[c].index[np.minimum(pos, len(series[c]) - 1)])
                            parts.append(gg.assign(**{f"y{H}": _out(series[c], bench, g.bar_date, H) for H in HS}))
                        E = pd.concat(parts, ignore_index=True)
                    sgn = 1 if up else -1
                    E_ = E.copy()
                    for H in HS:
                        if len(E_):
                            E_[f"y{H}"] = E_[f"y{H}"] * sgn
                    dname = "상승 뒤 눌림" if up else "하락 뒤 반등"
                    for S in SIZES:
                        w_, e_ = W[W["size"] >= S - 1e-9], E_[E_["size"] >= S - 1e-9] if len(E_) else E_
                        key = {"대상": D, "봉": B, "스윙 기준": BNAME[base], "파동 크기": f"{int(S * 100)}%", "방향": dname}
                        desc[" · ".join(key.values())] = {"파동": int(len(w_)), "끝 종류": w_.kind.value_counts().to_dict(),
                                                          "깊이 중앙값": None if not len(w_) else round(float(w_.depth.median()), 3),
                                                          "확장 중앙값": None if not w_.e.notna().any() else round(float(w_.e.median()), 3)}
                        for x in FIB:
                            cells.append({**key, "주장": "Q1 되돌림", "레벨": x, **ratio_cell(w_, "depth", x, 0.02, 0.05, rng)})
                        for x in EXT:
                            cells.append({**key, "주장": "Q3 확장", "레벨": x, **ratio_cell(w_, "e", x, 0.05, 0.15, rng)})
                        for x in FIB:
                            for H in HS:
                                c_ = {**key, "주장": "Q2 지지 매수", "레벨": x, "기간": H}
                                if not len(e_):
                                    cells.append({**c_, "판정": "표본 부족", "p": None})
                                    continue
                                a = e_[e_.lv == x].rename(columns={f"y{H}": "R"})[["code", "entry_date", "R"]]
                                b = e_[e_.lv.isin(FAKE[x])].rename(columns={f"y{H}": "R"})[["code", "entry_date", "R"]]
                                na = [int((a.entry_date < m.SPLIT).sum()), int((a.entry_date >= m.SPLIT).sum())]
                                if na[1] < 30 or (b.entry_date >= m.SPLIT).sum() < 30:
                                    cells.append({**c_, "n 피보 앞 · 최근": na, "판정": "표본 부족", "p": None})
                                    continue
                                vb.BLOCK = max(63, H)
                                j = judge_diff(a, b, rng)
                                jn = judge_diff(a.assign(R=-a.R), b.assign(R=-b.R), rng)
                                mr = lambda z: [round(float(z[z.entry_date < m.SPLIT].R.mean()), 2), round(float(z[z.entry_date >= m.SPLIT].R.mean()), 2)]
                                cells.append({**c_, "n 피보 앞 · 최근": na, "n 가짜 앞 · 최근": [int((b.entry_date < m.SPLIT).sum()), int((b.entry_date >= m.SPLIT).sum())],
                                              "피보 % 앞/최근(기대 부호)": mr(a), "가짜 % 앞/최근": mr(b), "차이 앞/최근": [j["앞"], j["최근"]], "최근 CI": j["최근 CI"],
                                              "판정": j["판정"], "반대 판정": jn["판정"], "p": diff_p(a[["entry_date", "R"]], b[["entry_date", "R"]], rng)})
                    print(D, B, BNAME[base], dname, len(W), len(E), flush=True)
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        ok = c_.get("q") is not None and c_["q"] <= 0.10
        c_["살아남음"] = bool(ok and c_["판정"] == "검증됨")
        c_["살아남음(반대)"] = bool(ok and (c_["판정"].startswith("반대") or c_.get("반대 판정") == "검증됨"))
    t = pd.DataFrame(cells)
    # 주효과(서술): Q1 · Q3 최근 배수, Q2 최근 차이
    tp = t[t.p.notna()].copy()
    tp["최근값"] = [v[1] if isinstance(v, list) else np.nan for v in tp["배수 앞/최근"]] if "배수 앞/최근" in tp else np.nan
    tp["최근차"] = [v[1] if isinstance(v, list) else np.nan for v in tp["차이 앞/최근"]] if "차이 앞/최근" in tp else np.nan
    main_eff = {}
    for Q in ("Q1 되돌림", "Q3 확장", "Q2 지지 매수"):
        z = tp[tp["주장"] == Q]
        col, thr = ("최근차", 0) if Q.startswith("Q2") else ("최근값", 1)
        main_eff[Q] = {fac: {str(k): {"칸": int(len(g)), "평균": round(float(g[col].mean()), 3), f"{thr} 초과 비율": round(float((g[col] > thr).mean()), 3)}
                             for k, g in z.groupby(fac)} for fac in ("봉", "스윙 기준", "파동 크기", "대상", "방향", "레벨")}
    summ = {"칸": len(cells), "p 있는 칸": len(fam), "우연 기대(p<0.05)": round(len(fam) * 0.05, 1),
            "살아남음": int(t["살아남음"].sum()), "살아남음(반대)": int(t["살아남음(반대)"].sum()), "표본 부족": int((t["판정"] == "표본 부족").sum()),
            "주장별 살아남음": t.groupby("주장")["살아남음"].sum().astype(int).to_dict()}
    idx = index_desc()
    t.to_csv(results_dir() / "fib_doe_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "fib_doe.json").write_text(json.dumps({"요약": summ, "주효과(서술)": main_eff, "지수(서술)": idx, "조합별 파동(서술)": desc,
                                                          "살아남은 칸": [c_ for c_ in cells if c_["살아남음"] or c_["살아남음(반대)"]]},
                                                         ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"요약": summ}, ensure_ascii=False))
    return 0


def _out(daily: pd.DataFrame, bench: pd.DataFrame, dates, H: int) -> np.ndarray:
    o, c = daily.open.to_numpy(), daily.close.to_numpy()
    bo, bc = bench.open.reindex(daily.index).to_numpy(), bench.close.reindex(daily.index).to_numpy()
    pos = daily.index.searchsorted(pd.DatetimeIndex(dates), side="right")
    r = np.full(len(pos), np.nan)
    ok = pos + H - 1 < len(c)
    p = pos[ok]
    r[ok] = ((c[p + H - 1] / o[p]) - (bc[p + H - 1] / bo[p])) * 100
    return r


def index_desc() -> dict:
    """지수(서술): KODEX 200(2006 – 2015 · 2016 –) · SPY · QQQ — 파동 수와 피보 자리 / 옆 자리 비율(조합 묶음, 크기 20%)."""
    out = {}
    src = {"KODEX 200": m.clean(load_bars(LONG_HISTORY, "069500"))[["open", "high", "low", "close"]], "SPY": ub.us_bars("SPY"), "QQQ": ub.us_bars("QQQ")}
    for name, b in src.items():
        for per, lo, hi in (("2006 – 2015", "2006-01-01", "2015-12-31"), ("2016 –", "2016-01-01", "2100-01-01")):
            if b.index[0] > pd.Timestamp(lo) + pd.Timedelta(days=60):
                continue
            rows = []
            for B, rule in BARS.items():
                x = el.resample(b, rule)
                for base in BASES:
                    for up in (True, False):
                        for d, size, depth, kind, e, _ in waves(x, *base, B, up):
                            if pd.Timestamp(lo) <= d <= pd.Timestamp(hi):
                                rows.append((B, depth, e))
            if not rows:
                continue
            z = pd.DataFrame(rows, columns=["봉", "depth", "e"])
            band = lambda v, cs, w, s: [round(float(sum((np.abs(v - x) <= w).mean() for x in cs)), 3),
                                        round(float(sum(((np.abs(v - x + s) <= w).mean() + (np.abs(v - x - s) <= w).mean()) / 2 for x in cs)), 3)]
            out[f"{name} {per}"] = {"파동(조합 겹침 포함)": int(len(z)), "봉별": z["봉"].value_counts().to_dict(),
                                    "되돌림 피보 4자리 비율 · 옆 자리": band(z.depth.to_numpy(), FIB, 0.02, 0.05),
                                    "확장 4자리 비율 · 옆 자리": band(z.e.dropna().to_numpy(), EXT, 0.05, 0.15)}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
