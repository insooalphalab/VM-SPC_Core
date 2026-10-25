"""9.343 새 테마 상위군(시점별 재현) · 이전 23군 — 섹터 모멘텀 · 지속 · 돈의 이동 · 앞섬 쌍 · 덩치 순환 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_theme_rotation.py   → results/theme_rotation.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUBK = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\2_kr_market")
_sys.path.insert(0, str(HUBK))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import boot_p
from validate_hub_themes2 import bh

import themes as th

MERGE_AT, DROP_AT, KEEP_AT, EXTRA_TV, EXTRA_CORR, MIN_N, WINS = 0.75, 0.2, 0.2, 200e8, 0.4, 5, (120, 250)
START = pd.Timestamp("2016-04-01")


def panels():
    wl = th._watchlist()
    targets = {t["target"]["code"] for t in wl["themes"].values()}
    mem = {}
    for g, bs, _ in th.GROUPS:
        for b in bs:
            for p in (th.DATA / b).glob("*.csv"):
                if p.stem.isdigit() and p.stem not in targets:
                    mem.setdefault(p.stem, set()).add(g)
    codes = sorted({p.stem for p in (data_dir() / LONG_HISTORY).glob("*.csv") if p.stem.isdigit()} | set(mem))
    C, T = {}, {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)
        C[c], T[c] = b.close.astype(float), (b.close * b.volume).astype(float)
    C, T = pd.DataFrame(C).sort_index(), pd.DataFrame(T).sort_index()
    C = C[C.index >= "2015-01-01"]
    return C, T.reindex(C.index), {c: v for c, v in mem.items() if c in C.columns}


def resid(R: pd.DataFrame) -> pd.DataFrame:
    R = R.loc[:, R.notna().mean() > 0.9]
    mk = R.mean(axis=1)
    b = R.apply(lambda s: s.cov(mk)) / mk.var()
    return R - np.outer(mk.values, b.values)


def build_at(asof, LR: pd.DataFrame, T: pd.DataFrame, mem: dict) -> dict:
    """theme_map 규칙을 asof까지 자료로 재현 — 코드 → 상위군."""
    gn = [g for g, _, _ in th.GROUPS]
    past = LR[LR.index < asof]
    E = {w: resid(past[[c for c in mem if c in past.columns]].tail(w)) for w in WINS}

    def gidx(e, cs, skip=None):
        cs = [c for c in cs if c in e.columns and c != skip]
        return e[cs].mean(axis=1) if len(cs) >= 3 else None

    gi = {w: pd.DataFrame({g: gidx(E[w], [c for c in mem if g in mem[c]]) for g in gn}).dropna(axis=1, how="all") for w in WINS}
    parent = {g: g for g in gn}

    def root(g):
        while parent[g] != g:
            g = parent[g]
        return g
    for i, a in enumerate(gn):
        for b in gn[i + 1:]:
            cs = [gi[w][a].corr(gi[w][b]) if a in gi[w] and b in gi[w] else np.nan for w in WINS]
            if all(np.isfinite(c) and c >= MERGE_AT for c in cs):
                parent[root(b)] = root(a)
    sup = {}
    for g in gn:
        sup.setdefault(root(g), []).append(g)
    s_of = {g: " · ".join(sup[root(g)]) for g in gn}
    dropped = set()
    for g in gn:
        meds = []
        for w in WINS:
            cs = [c for c in mem if g in mem[c] and c in E[w].columns]
            v = [E[w][c].corr(gidx(E[w], cs, c)) for c in cs if gidx(E[w], cs, c) is not None]
            meds.append(np.nanmedian(v) if v else np.nan)
        if len(sup[root(g)]) == 1 and all(x < DROP_AT for x in meds if np.isfinite(x)) and any(np.isfinite(x) for x in meds):
            dropped.add(g)
    supers = sorted({s_of[g] for g in gn if g not in dropped})
    smem = {s: [c for c in mem if any(s_of[g] == s for g in mem[c])] for s in supers}

    def score(EE, c, ref):
        v = []
        for w in WINS:
            e = EE[w]
            if c in e.columns:
                idx = gidx(e, ref, c)
                if idx is not None:
                    v.append(e[c].corr(idx))
        return float(np.nanmean(v)) if v else np.nan

    out = {}
    for c in mem:
        sc = {s: score(E, c, smem[s]) for s in supers}
        sc = {s: v for s, v in sc.items() if np.isfinite(v)}
        if sc:
            best = max(sc, key=sc.get)
            if sc[best] >= KEEP_AT:
                out[c] = best
    tv60 = T[T.index < asof].tail(60).mean()
    extra = [c for c in past.columns if c not in mem and tv60.get(c, 0) >= EXTRA_TV]
    if extra:
        EX = {w: resid(past[[c for c in mem if c in past.columns] + extra].tail(w)) for w in WINS}
        for c in extra:
            sc = {s: score(EX, c, smem[s]) for s in supers}
            sc = {s: v for s, v in sc.items() if np.isfinite(v)}
            if sc and max(sc.values()) >= EXTRA_CORR:
                out[c] = max(sc, key=sc.get)
    cnt = pd.Series(out).value_counts()
    return {c: g for c, g in out.items() if cnt[g] >= MIN_N}


def group_returns(R, W, TV, assign_by_date):
    """assign_by_date(date) → {code: [groups]}. 일 그룹 수익 · 거래대금."""
    gr, gt = {}, {}
    cache = {}
    for t in R.index:
        a = assign_by_date(t)
        key = id(a)
        if key not in cache:
            g2c = {}
            for c, gs in a.items():
                for g in gs:
                    g2c.setdefault(g, []).append(c)
            cache = {key: g2c}
        g2c = cache[key]
        r, w, tv = R.loc[t], W.loc[t], TV.loc[t]
        row, rt = {}, {}
        for g, cs in g2c.items():
            ok = [c for c in cs if np.isfinite(r.get(c, np.nan)) and np.isfinite(w.get(c, np.nan)) and w[c] > 0]
            if len(ok) >= 3:
                ww = w[ok]
                row[g] = float((r[ok] * ww).sum() / ww.sum())
                rt[g] = float(tv[ok].sum())
        gr[t], gt[t] = row, rt
    return pd.DataFrame(gr).T, pd.DataFrame(gt).T


def spread_series(score: pd.DataFrame, fwd: pd.DataFrame, stride: int, n=3) -> pd.Series:
    out = {}
    idx = score.index
    for i in range(0, len(idx), stride):
        t = idx[i]
        s, f = score.loc[t].dropna(), fwd.loc[t].dropna()
        k = s.index.intersection(f.index)
        if len(k) < 2 * n + 2:
            continue
        s = s[k].sort_values()
        out[t] = float(f[s.index[-n:]].mean() - f[s.index[:n]].mean())
    return pd.Series(out)


def jb(s: pd.Series, blk, rng) -> dict:
    vb.BLOCK = blk
    df = pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)})
    jp, jn = judge(df, rng), judge(df.assign(R=-df.R), rng)
    e, r_ = s[s.index < m.SPLIT], s[s.index >= m.SPLIT]
    return {"n 앞/최근": [len(e), len(r_)], "평균 앞/최근": [round(float(e.mean()), 3), round(float(r_.mean()), 3)], "최근 CI": jp.get("최근 CI"),
            "최근1/최근2": [jp.get("R 최근1"), jp.get("R 최근2")], "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": boot_p(s, rng) if len(r_) >= 30 else None}


def tests(name, G: pd.DataFrame, GT: pd.DataFrame, rng, judged=True) -> tuple[list, dict]:
    """G = 일 그룹 수익(%) · GT = 일 그룹 거래대금."""
    rel = G.sub(G.mean(axis=1), axis=0)
    share = GT.div(GT.sum(axis=1), axis=0)
    wk_key = G.index.to_period("W-FRI")
    Gw = ((1 + G / 100).groupby(wk_key).prod() - 1) * 100
    Gw.index = pd.DatetimeIndex(G.index.to_series().groupby(wk_key).max().to_numpy())
    relw = Gw.sub(Gw.mean(axis=1), axis=0)
    GTw = GT.groupby(wk_key).sum()
    GTw.index = Gw.index
    sharew = GTw.div(GTw.sum(axis=1), axis=0)
    cells, desc = [], {}
    cum = lambda X, L: X.rolling(L, min_periods=L).sum()
    fwdf = lambda X, F: X[::-1].rolling(F, min_periods=F).sum()[::-1].shift(-1)
    for L in (1, 5, 20, 60):
        for F in (1, 5, 20):
            s = spread_series(cum(rel, L), fwdf(rel, F), F)
            s = s[s.index >= START]
            cells.append({"소속표": name, "칸": f"① 일 모멘텀 직전 {L}일 → 다음 {F}일(상위 3 − 하위 3)", **jb(s, 21, rng)})
    for L in (1, 4, 12):
        for F in (1, 4):
            s = spread_series(cum(relw, L), fwdf(relw, F), F)
            s = s[s.index >= START]
            cells.append({"소속표": name, "칸": f"① 주 모멘텀 직전 {L}주 → 다음 {F}주(상위 3 − 하위 3)", **jb(s, 63, rng)})
    for lab, X, blk in (("일", rel, 21), ("주", relw, 63)):
        rows, streak_tab = {}, {}
        top = X.rank(axis=1, ascending=False) <= 5
        k = X.notna().sum(axis=1)
        st = top.astype(int).groupby((~top).cumsum()).cumsum() if False else None
        run = pd.DataFrame(0, index=X.index, columns=X.columns)
        prev = None
        for t in X.index:
            cur = top.loc[t]
            run.loc[t] = (run.loc[prev] + 1) * cur if prev is not None else cur.astype(int)
            prev = t
        for i in range(len(X.index) - 1):
            t, t1 = X.index[i], X.index[i + 1]
            a, b_ = set(top.columns[top.loc[t]]), set(top.columns[top.loc[t1]])
            if len(a) == 5 and k[t] >= 8:
                rows[t] = len(a & b_) / 5 - 5 / k[t]
                for c_ in a:
                    rl = int(min(run.loc[t, c_], 3))
                    streak_tab.setdefault(rl, []).append(c_ in b_)
        s = pd.Series(rows)
        s = s[s.index >= START]
        cells.append({"소속표": name, "칸": f"② {lab} 지속(상위 5 → 다음에도 상위 5 비율 − 기저)", **jb(s, blk, rng),
                      "기저(5 ÷ 그룹 수) 평균": round(float((5 / k[k >= 8]).mean()), 3)})
        desc[f"② {lab} 지속 봉 수별 다음 상위 5 확률(1 · 2 · 3+)"] = {str(kk): round(float(np.mean(v)), 3) for kk, v in sorted(streak_tab.items())}
    ratio = share / share.shift(1).rolling(20, min_periods=15).mean()
    ratiow = sharew / sharew.shift(1).rolling(12, min_periods=8).mean()
    for F in (1, 5, 20):
        s = spread_series(ratio, fwdf(rel, F), F)
        s = s[s.index >= START]
        cells.append({"소속표": name, "칸": f"③ 일 돈의 이동(몫 ÷ 평소 20일) → 다음 {F}일", **jb(s, 21, rng)})
    for F in (1, 4):
        s = spread_series(ratiow, fwdf(relw, F), F)
        s = s[s.index >= START]
        cells.append({"소속표": name, "칸": f"③ 주 돈의 이동(몫 ÷ 평소 12주) → 다음 {F}주", **jb(s, 63, rng)})
    rc = {}
    for L, F in ((5, 5), (20, 20)):
        a, b_ = cum(rel, L), fwdf(rel, F)
        cs = [a.loc[t].corr(b_.loc[t], method="spearman") for t in a.index[::F] if t >= START and a.loc[t].notna().sum() >= 8 and b_.loc[t].notna().sum() >= 8]
        rc[f"일 {L}일 → {F}일"] = round(float(np.nanmean(cs)), 3)
    desc["① 순위 상관 평균"] = rc
    if not judged:
        for c_ in cells:
            c_["p"] = None
    return cells, {"rel": rel, "relw": relw, **{"desc": desc}}


def pair_cells(name, rel: pd.DataFrame, lab, blk, rng, judged=True) -> tuple[list, dict]:
    X = rel[rel.index >= START]
    pre = X[X.index < m.SPLIT]
    gs = list(X.columns)
    stats = []
    for i in gs:
        for j in gs:
            if i == j:
                continue
            z = pd.DataFrame({"a": pre[i], "b": pre[j].shift(-1)}).dropna()
            if len(z) < 50:
                continue
            r = z.a.corr(z.b)
            t = r * np.sqrt((len(z) - 2) / max(1e-9, 1 - r * r))
            stats.append((abs(t), i, j, np.sign(r), t))
    n_sig = sum(1 for s in stats if s[0] >= 1.96)
    top = sorted(stats, reverse=True)[:10]
    cells = []
    for at, i, j, sg, t in top:
        s = (np.sign(X[i]) * X[j].shift(-1) * sg).dropna()
        c_ = {"소속표": name, "칸": f"앞섬 쌍({lab}) {i} → 다음 {j}", "앞 t": round(float(t), 2), **jb(s, blk, rng)}
        if not judged:
            c_["p"] = None
        cells.append(c_)
    return cells, {f"앞섬 쌍 {lab}: 앞 기간 |t| ≥ 1.96 쌍 수 / 전체 쌍 · 우연 기대": [n_sig, len(stats), round(len(stats) * 0.05, 1)]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    C, T, mem = panels()
    print("panel", C.shape, len(mem), flush=True)
    LR = np.log(C).diff()
    R = C.pct_change(fill_method=None) * 100
    W = T.shift(1).rolling(20, min_periods=10).mean()
    # 시점별 소속표
    qs = [d for d in pd.date_range(START, C.index.max(), freq="QS")]
    maps = {}
    for q in qs:
        maps[q] = {c: [g] for c, g in build_at(q, LR, T, mem).items()}
        print("map", q.date(), len(set(g[0] for g in maps[q].values())), len(maps[q]), flush=True)
    qidx = pd.DatetimeIndex(qs)
    by_date = lambda t: maps[qidx[qidx.searchsorted(t, side="right") - 1]] if t >= qidx[0] else {}
    Rj = R[R.index >= START]
    G_new, GT_new = group_returns(Rj, W.reindex(Rj.index), T.reindex(Rj.index), by_date)
    old = {c: sorted(v) for c, v in mem.items()}
    G_old, GT_old = group_returns(Rj, W.reindex(Rj.index), T.reindex(Rj.index), lambda t: old)
    fixed_map = json.loads((HUBK / "theme_map.json").read_text(encoding="utf-8"))
    fx = {c: [v["group"]] for c, v in fixed_map["stocks"].items() if v["group"] != "기타" and c in R.columns}
    G_fix, GT_fix = group_returns(Rj, W.reindex(Rj.index), T.reindex(Rj.index), lambda t: fx)
    print("group returns", G_new.shape, G_old.shape, G_fix.shape, flush=True)
    cells, desc = [], {}
    c1, d1 = tests("새 · 시점별", G_new, GT_new, rng)
    c2, d2 = tests("이전 23군", G_old, GT_old, rng)
    c3, d3 = tests("새 · 고정(서술)", G_fix, GT_fix, rng, judged=False)
    cells += c1 + c2 + c3
    desc.update({f"새 · 시점별 {k}": v for k, v in d1["desc"].items()})
    desc.update({f"이전 23군 {k}": v for k, v in d2["desc"].items()})
    desc.update({f"새 · 고정 {k}": v for k, v in d3["desc"].items()})
    for lab, key, blk in (("일", "rel", 21), ("주", "relw", 63)):
        pc, pd_ = pair_cells("이전 23군", d2[key], lab, blk, rng)
        cells += pc
        desc.update({f"이전 23군 {k}": v for k, v in pd_.items()})
        pc, pd_ = pair_cells("새 · 고정(서술)", d3[key], lab, blk, rng, judged=False)
        cells += pc
        desc.update({f"새 · 고정 {k}": v for k, v in pd_.items()})
    # ④ 덩치 순환(새 · 시점별 모집단)
    tv60 = T.shift(1).rolling(60, min_periods=40).mean()
    Sd = {}
    for t in Rj.index:
        a = by_date(t)
        cs = [c for c in a if np.isfinite(Rj.at[t, c]) and np.isfinite(tv60.at[t, c])]
        if len(cs) < 30:
            continue
        v = tv60.loc[t, cs].sort_values()
        lo, hi = v.index[: len(v) // 3], v.index[-(len(v) // 3):]
        wl, wh = W.loc[t, lo], W.loc[t, hi]
        Sd[t] = float((Rj.loc[t, hi] * wh).sum() / wh.sum() - (Rj.loc[t, lo] * wl).sum() / wl.sum())
    Sd = pd.Series(Sd)
    wk = Sd.index.to_period("W-FRI")
    Sw = Sd.groupby(wk).sum()
    Sw.index = pd.DatetimeIndex(Sd.index.to_series().groupby(wk).max().to_numpy())
    for lab, S, blk in (("일", Sd, 21), ("주", Sw, 63)):
        s = (np.sign(S) * S.shift(-1)).dropna()
        cells.append({"소속표": "새 · 시점별", "칸": f"④ 덩치 순환 {lab}(다음 봉 대형 − 중소형 × 이번 부호, + = 이어짐)", **jb(s, blk, rng)})
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        c_["방향"] = "따라가기(+)" if c_.get("따라가기 판정") == "검증됨" else "되돌림(−)" if c_.get("되돌림 판정") == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and c_.get("q") is not None and c_["q"] <= 0.10)
    surv = [c_ for c_ in cells if c_["살아남음"]]
    # 쓸모(① · ③ 살아남은 칸 중 최근 평균 큰 하나)
    use = None
    cand = [c_ for c_ in surv if c_["칸"].startswith(("①", "③"))]
    if cand:
        best = max(cand, key=lambda z: abs(z["평균 앞/최근"][1]))
        use = {"고른 칸": f"{best['소속표']} · {best['칸']}", "메모": "살아남은 칸 있음 — 쓸모 계산은 결과 보고 따로(이번 실행에선 칸 이름만 기록)"}
    res = {"시점별 소속표 그룹 수 · 종목 수(분기)": {str(q.date()): [len(set(g[0] for g in mp.values())), len(mp)] for q, mp in maps.items()},
           "칸": cells, "서술": desc, "살아남음": len(surv), "판정 칸": len(fam), "우연 기대": round(len(fam) * 0.05, 1), "쓸모 후보": use}
    (results_dir() / "theme_rotation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for c_ in cells:
        print(c_["소속표"], "|", c_["칸"], c_.get("n 앞/최근"), c_.get("평균 앞/최근"), c_.get("최근 CI"), c_.get("최근1/최근2"), c_.get("따라가기 판정"), "/", c_.get("되돌림 판정"),
              c_.get("q") and round(c_["q"], 3), "S" if c_["살아남음"] else "")
    print(json.dumps({k: v for k, v in res.items() if k not in ("칸",)}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
