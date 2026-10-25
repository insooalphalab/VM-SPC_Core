"""9.301 – 9.305 국내 고유 순위 신호(VM-Hub 요청 8) — docs/검증/05_장세.md 사전 등록 그대로, 틀은 9.299(validate_cross_section).

  S1 대차잔고 ÷ 상장주식수(−) · S2 신용 잔고율(−) · S3 외국인 + 기관 20일 순매수 ÷ 시총(+, 보조 외국인 · 기관)
  S4 PEAD(영업이익 YoY ÷ 매출, 발표 사건 단위 21 · 42 · 63일) · S5 테마 안 순위(모멘텀 · B/M · S1 – S3)

  python research/validate_cross_section2.py   → results/cross_section2.json · cross_section2_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_cross_section as cs
import validate_hub_themes2 as v2
from fundamentals import quarterly
from rejudge_top_rules import judge
from validate_compression_regime import regime
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

from themes import GROUPS          # noqa: E402 (validate_hub_themes2 가 허브 경로를 넣어 둠)
from validate_hub_themes import theme_codes

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
BANS = [(pd.Timestamp("2020-03-16"), pd.Timestamp("2021-05-02")), (pd.Timestamp("2023-11-06"), pd.Timestamp("2025-03-30"))]


def daily_panel(folder: str, col: str, codes, idx) -> pd.DataFrame:
    out = {}
    for c in codes:
        p = data_dir() / folder / f"{c}.csv"
        if p.exists():
            x = pd.read_csv(p, dtype={"date": str}, usecols=lambda k: k in ("date", col) or k == col)
            x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
            out[c] = x.drop_duplicates("date", keep="last").set_index("date")[col]
    return pd.DataFrame(out).reindex(idx)


def flow_panel(codes, idx) -> dict[str, pd.DataFrame]:
    fo, ins = {}, {}
    for c in codes:
        p = data_dir() / "_investor_detail" / f"{c}.csv"
        if p.exists():
            x = pd.read_csv(p, dtype={"date": str})
            x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
            x = x.drop_duplicates("date", keep="last").set_index("date")
            fo[c], ins[c] = x["외국인"], x["기관합계"]
    return {"외국인": pd.DataFrame(fo).reindex(idx), "기관합계": pd.DataFrame(ins).reindex(idx)}


def cell_of(name, grp, x, nulls=None):
    j = judge(x[["code", "entry_date", "R"]], v2.RNG)
    jo = judge(x.assign(R=-x.gross - (x.R.sub(x.gross).abs() if "turn" not in x else cs.COST1 * x.turn))[["code", "entry_date", "R"]], v2.RNG)
    g = x.gross
    t = round(float(g.mean() / g.std() * np.sqrt(len(g))), 2) if len(g) > 2 else None
    c = {"칸": name, "묶음": grp, "n": int(len(x)), "평균 비용 전": round(float(g.mean()), 3), "평균 비용 뒤": round(float(x.R.mean()), 3),
         "t(비용 전)": t, "R 앞": j.get("R 앞"), "R 최근1": j.get("R 최근1"), "R 최근2": j.get("R 최근2"), "R 최근": j.get("R 최근"),
         "최근 CI": j.get("최근 CI"), "상위1% 뺀": j.get("상위1% 뺀 최근"), "상위1주 뺀": j.get("상위1주 뺀 최근"),
         "승률": round(float((x.R > 0).mean()), 3), "수익 배수": j.get("수익 배수"), "판정": j.get("판정"), "반대 방향 판정": jo.get("판정"),
         "p": v2.boot_p(x.assign(R=g), False)}
    if nulls is not None and t is not None:
        c["무작위보다 |t| 큰 비율"] = round(float(np.mean([abs(t) > abs(b) for b in nulls])), 3)
    if "reg" in x:
        c["장세"] = {rg: round(float(x[x.reg == rg].R.mean()), 3) for rg in ("상승장", "횡보·전환", "하락장") if (x.reg == rg).any()}
    v2.CELLS.append(c)
    print(name, c["n"], c["평균 비용 전"], c["평균 비용 뒤"], t, c["R 앞"], c["R 최근"], c["판정"], c["반대 방향 판정"], flush=True)
    return c


def null_ts(sig_like: pd.DataFrame, fwd, mc, n, vw, seed0) -> list[float]:
    out = []
    for i in range(n):
        rr = np.random.default_rng(seed0 + i)
        rs = pd.DataFrame(rr.random(sig_like.shape), index=sig_like.index, columns=sig_like.columns).where(sig_like.notna())
        z = cs.long_short(rs, 1, fwd, mc, vw).gross
        out.append(float(z.mean() / z.std() * np.sqrt(len(z))))
    return out


def pead(c: pd.DataFrame, reg) -> dict:
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    op, rv = quarterly(fin, "op"), quarterly(fin, "rev")
    df = op.merge(rv[["stock_code", "year", "q", "value"]].rename(columns={"value": "rev"}), on=["stock_code", "year", "q"])
    df["year"] = df["year"].astype(int)
    df["q"] = df["q"].astype(int)
    prev = df[["stock_code", "year", "q", "value"]].assign(year=lambda z: z.year + 1).rename(columns={"value": "op_prev"})
    df = df.merge(prev, on=["stock_code", "year", "q"])
    df = df[df.rev > 0]
    df["sue"] = (df["value"] - df["op_prev"]) / df["rev"]
    df = df.dropna(subset=["sue"])
    qend = pd.to_datetime(df["year"].astype(str) + df["q"].map({1: "0331", 2: "0630", 3: "0930", 4: "1231"}), format="%Y%m%d")
    df["qend"], df["rep"] = qend.to_numpy(), pd.to_datetime(df["rcept_dt"], format="%Y%m%d")
    pre = pd.read_csv(data_dir() / "_dart" / "prelim.csv", dtype={"stock_code": str, "rcept_dt": str})
    pre["d"] = pd.to_datetime(pre["rcept_dt"], format="%Y%m%d")
    pre = pre.groupby("stock_code")["d"].apply(lambda s: np.sort(s.to_numpy()))
    ann = []
    for _, r in df.iterrows():
        a = r.rep
        ds = pre.get(r.stock_code)
        if ds is not None:
            m = ds[(ds > np.datetime64(r.qend)) & (ds <= np.datetime64(r.rep))]
            if len(m):
                a = pd.Timestamp(m[0])
        ann.append(a)
    df["ann"] = ann
    df = df[df.stock_code.isin(c.columns) & (df.ann >= START)]
    k2 = load_bars(LONG_HISTORY, "069500").reindex(c.index)
    o = panel_open
    idx = c.index
    df["cohort"] = df.ann.dt.to_period("Q")
    res = {}
    rows = {h: [] for h in (21, 42, 63)}
    for _, g in df.groupby("cohort"):
        if len(g) < 50:
            continue
        dec = pd.qcut(g.sue.rank(method="first"), 10, labels=False)
        for (_, r), dq in zip(g.iterrows(), dec):
            if dq not in (0, 9):
                continue
            i = idx.searchsorted(r.ann, side="right")
            for h in rows:
                if i + h - 1 >= len(idx):
                    continue
                op0, cl = o.at[idx[i], r.stock_code], c.at[idx[i + h - 1], r.stock_code]
                if not (op0 > 0 and cl > 0):
                    continue
                ex = (cl / op0 - 1 - (k2.close.iloc[i + h - 1] / k2.open.iloc[i] - 1)) * 100
                sgn = 1 if dq == 9 else -1
                rows[h].append({"code": r.stock_code, "entry_date": idx[i], "gross": sgn * ex, "R": sgn * ex - 0.30, "reg": reg.get(idx[i - 1]), "sgn": sgn})
    for h, rr in rows.items():
        x = pd.DataFrame(rr)
        x["turn"] = 2.0          # 왕복 0.30 = 0.15 × 2
        res[f"9.304 S4 PEAD 상위 − 하위 10분위 · {h}일"] = cell_of(f"9.304 S4 PEAD 사건(상위 롱 · 하위 숏) · {h}일", "9.304", x)
        # 보조(FDR 밖) — 매수만 하는 사용자: 상위 10분위 매수 다리만(KODEX 200 대비 초과 − 왕복 0.30)
        jl = judge(pd.DataFrame([{**r_, "R": r_["gross"] - 0.30} for r_ in rr if r_["sgn"] == 1])[["code", "entry_date", "R"]], v2.RNG)
        res[f"보조 S4 상위 10분위 매수만 · {h}일"] = {k: jl.get(k) for k in ("n 앞/최근", "R 앞", "R 최근1", "R 최근2", "R 최근", "최근 CI", "승률(R>0)", "수익 배수", "판정")}
        print("보조 매수만", h, res[f"보조 S4 상위 10분위 매수만 · {h}일"], flush=True)
        # 보조(FDR 밖) — 경고용: 하위 10분위가 KODEX 200보다 약한가(R = −초과, 비용 없음 — 피하기 정보)
        js = judge(pd.DataFrame([{**r_, "R": r_["gross"]} for r_ in rr if r_["sgn"] == -1])[["code", "entry_date", "R"]], v2.RNG)
        res[f"보조 S4 하위 10분위 경고 · {h}일"] = {k: js.get(k) for k in ("n 앞/최근", "R 앞", "R 최근1", "R 최근2", "R 최근", "최근 CI", "승률(R>0)", "수익 배수", "판정")}
        print("보조 하위 경고", h, res[f"보조 S4 하위 10분위 경고 · {h}일"], flush=True)
    return res


panel_open = None


def main() -> int:
    global panel_open
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    P = panel()
    c = P["close"]
    sh = pd.read_csv(data_dir() / "_dart" / "shares_validation.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
    c = c[[x for x in c.columns if x in sh.index]]
    P = {k: v[c.columns] for k, v in P.items()}
    panel_open = P["open"]
    mcap = c * sh.reindex(c.columns)
    s = pd.Series(range(len(c.index)), index=c.index)
    me = c.index[s.groupby(c.index.to_period("M")).max().to_numpy()]
    idx = me[(me >= START)][:-1]
    fwd = (c.reindex(me).shift(-1) / c.reindex(me) - 1).reindex(idx)
    mc = mcap.reindex(idx)
    codes = list(c.columns)
    loan = daily_panel("_short", "loan_stcn", codes, c.index)
    loan = loan.where(loan > 0) / sh.reindex(codes)
    banned = pd.Series(False, index=c.index)
    for a, b in BANS:
        banned |= (c.index >= a) & (c.index <= b)
    S1 = loan.where(~banned, axis=0) if False else loan.mask(banned, axis=0)
    S2 = daily_panel("_credit", "loan_rate", codes, c.index)
    F = flow_panel(codes, c.index)
    f20 = {k: v.rolling(20, min_periods=15).sum() * 1e6 / mcap for k, v in F.items()}
    S3 = f20["외국인"] + f20["기관합계"]
    sigs, _ = cs.build_signals(P, mcap, idx)
    v2.CELLS.clear()
    res = {}
    nulls = {vw: null_ts(sigs["위약 · 무작위"], fwd, mc, 200, vw, 1000) for vw in (False, True)}
    res["무작위 200번 t 95%"] = {("시총 가중" if vw else "등가중"): [round(float(np.percentile(v, q)), 2) for q in (2.5, 97.5)] for vw, v in nulls.items()}
    main_sigs = [("9.301 S1 대차잔고 ÷ 상장주식수", S1, -1, "9.301"), ("9.302 S2 신용 잔고율", S2, -1, "9.302"),
                 ("9.303 S3 외국인 + 기관 20일 순매수 ÷ 시총", S3, +1, "9.303"), ("9.303 보조 외국인 20일 ÷ 시총", f20["외국인"], +1, "9.303"),
                 ("9.303 보조 기관합계 20일 ÷ 시총", f20["기관합계"], +1, "9.303"), ("위약 · 종목별 고정 무작위", sigs["위약 · 종목별 고정 무작위"], +1, "위약")]
    for name, sg, d, grp in main_sigs:
        sg = sg.reindex(idx)
        for vw in (False, True):
            x = cs.long_short(sg, d, fwd, mc, vw)
            x["code"], x["reg"] = name, x.entry_date.map(reg)
            res[f"{name} · {'시총 가중' if vw else '등가중'}"] = cell_of(f"{name} · {'시총 가중' if vw else '등가중'}", grp, x, nulls[vw])
    res.update(pead(c, reg))
    # S5 테마 안 순위
    tc = theme_codes()
    own = {}
    for g, _, _ in GROUPS:
        for cd in tc[g][0]:
            own.setdefault(cd, g)
    tcodes = [cd for cd in codes if cd in own]
    grp_of = pd.Series({cd: own[cd] for cd in tcodes})

    def within(sg):
        sg = sg.reindex(idx)[tcodes]
        return sg.T.groupby(grp_of).rank(pct=True).T
    s5 = [("① 12-1개월 모멘텀", sigs["① 12-1개월 모멘텀"], +1), ("② B/M", sigs["⑨ 장부 ÷ 시가(B/M)"], +1), ("③ S1 대차잔고", S1, -1),
          ("④ S2 신용 잔고율", S2, -1), ("⑤ S3 외국인 + 기관", S3, +1)]
    fwd_t, mc_t = fwd[tcodes], mc[tcodes]
    rnd = sigs["위약 · 종목별 고정 무작위"].reindex(idx)[tcodes]
    nulls_t = {vw: null_ts(rnd, fwd_t, mc_t, 100, vw, 5000) for vw in (False, True)}
    res["테마 모집단 무작위 100번 t 95%"] = {("시총 가중" if vw else "등가중"): [round(float(np.percentile(v, q)), 2) for q in (2.5, 97.5)] for vw, v in nulls_t.items()}
    for name, sg, d in s5 + [("위약 · 종목별 고정 무작위", sigs["위약 · 종목별 고정 무작위"], +1)]:
        w = within(sg)
        for vw in (False, True):
            x = cs.long_short(w, d, fwd_t, mc_t, vw)
            x["code"], x["reg"] = name, x.entry_date.map(reg)
            key = f"9.305 S5 테마 안 {name} · {'시총 가중' if vw else '등가중'}"
            res[key] = cell_of(key, "9.305" if "위약" not in name else "위약(테마)", x, nulls_t[vw])
    qs = v2.bh([c_["p"] for c_ in v2.CELLS])
    GOOD = ("검증됨", "최근경향")
    for c_, q in zip(v2.CELLS, qs):
        c_["q"] = q
        c_["살아남음"] = bool(q is not None and q <= 0.10 and (c_["판정"] in GOOD or c_["반대 방향 판정"] in GOOD))
    pd.DataFrame(v2.CELLS).to_csv(results_dir() / "cross_section2_cells.csv", index=False, encoding="utf-8-sig")
    res["살아남은 칸"] = [c_["칸"] for c_ in v2.CELLS if c_["살아남음"]]
    res["테마 종목 수"] = len(tcodes)
    (results_dir() / "cross_section2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(v2.CELLS), "살아남음", res["살아남은 칸"], res["무작위 200번 t 95%"], res["테마 모집단 무작위 100번 t 95%"], "테마 종목", len(tcodes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
