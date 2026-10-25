"""9.299 – 9.300 국내 종목 간 순위 신호 — Open Source Asset Pricing(Chen · Zimmermann 2021) 방식, docs/검증/05_장세.md 사전 등록 그대로.

  검증용 790종목, 매월 말 신호 → 10분위(종목 < 300이면 5분위) → 다음 달 롱숏(정한 방향), 등가중 · 시가총액 가중,
  편도 0.15% × 회전율 비용. 위약 3개(코드 끝자리 · 무작위 · 코드 앞 3자리). 32칸 한 묶음 BH.

  python research/validate_cross_section.py   → results/cross_section.json · cross_section_cells.csv · cross_section_monthly.csv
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
import validate_hub_themes2 as v2
from fundamentals import quarterly
from rejudge_top_rules import judge
from validate_compression_regime import regime
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
COST1 = 0.15          # 편도 %
# 이름, 방향(+1 = 값이 클수록 롱), 묶음
SIGNALS = [("① 12-1개월 모멘텀", +1, "9.299"), ("② 1개월 반전", -1, "9.299"), ("③ 52주 고가 근접도", +1, "9.299"),
           ("④ 60일 변동성", -1, "9.299"), ("⑤ 고유 변동성", -1, "9.299"), ("⑥ 회전율", -1, "9.299"),
           ("⑦ Amihud 비유동성", +1, "9.299"), ("⑧ 시가총액", -1, "9.299"),
           ("⑨ 장부 ÷ 시가(B/M)", +1, "9.300"), ("⑩ 이익 ÷ 시가(E/P)", +1, "9.300"), ("⑪ 매출총이익 ÷ 총자산", +1, "9.300"),
           ("⑫ 자산 증가율", -1, "9.300"), ("⑬ 발생액 ÷ 총자산", -1, "9.300"),
           ("위약 · 종목별 고정 무작위", +1, "위약"), ("위약 · 무작위", +1, "위약"), ("참고 · 코드 번호(상장 시기 대용)", +1, "위약")]
# 9.299 수정(판정 전): 사전 등록한 "코드 끝자리"는 국내 코드 대부분이 0으로 끝나 동점 → 코드 순서와 같은 포트폴리오가 됨.
# 종목별 고정 무작위로 바꾸고, 코드 앞 3자리는 위약이 아니라 상장 시기 대용이라 "참고"로 이름만 바꿈. 무작위 200번으로 t 분포 기준선 추가.


def asof_panel(rows: pd.DataFrame, col: str, idx: pd.DatetimeIndex, codes) -> pd.DataFrame:
    """공시 접수일 다음 날부터 쓰는 값 → (날짜 × 종목) 패널."""
    out = {}
    for code, g in rows.groupby("stock_code"):
        if code not in codes:
            continue
        d = pd.to_datetime(g["rcept_dt"], format="%Y%m%d") + pd.Timedelta(days=1)
        s = pd.Series(g[col].to_numpy(float), index=d).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        out[code] = s.reindex(idx.union(s.index)).ffill().reindex(idx)
    return pd.DataFrame(out).reindex(columns=list(codes))


def annual(fs: pd.DataFrame) -> pd.DataFrame:
    """fs_full → 종목 · 연도별 한 줄(연결 우선)."""
    fs = fs[fs.account != "none"].copy()
    fs["amount"] = pd.to_numeric(fs["amount"], errors="coerce")
    fs["prev"] = pd.to_numeric(fs["prev"], errors="coerce")
    pick = fs.groupby(["stock_code", "year"])["fs_div"].agg(lambda s: "CFS" if (s == "CFS").any() else "OFS").rename("use")
    fs = fs.merge(pick, on=["stock_code", "year"])
    fs = fs[fs.fs_div == fs.use]
    w = fs.pivot_table(index=["stock_code", "year", "rcept_dt"], columns="account", values="amount", aggfunc="last").reset_index()
    pa = fs[fs.account == "assets"][["stock_code", "year", "prev"]].rename(columns={"prev": "assets_prev"})
    return w.merge(pa, on=["stock_code", "year"], how="left")


def build_signals(P: dict, mcap: pd.DataFrame, idx: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    c, v = P["close"], P["vol"]
    codes = list(c.columns)
    r = c.pct_change()
    tv = c * v
    k = load_bars(LONG_HISTORY, "069500")["close"].reindex(c.index)
    m = k.pct_change()
    var_m = m.rolling(60, min_periods=40).var()
    cov = r.rolling(60, min_periods=40).cov(m)
    var_r = r.rolling(60, min_periods=40).var()
    ivol = np.sqrt((var_r - cov.pow(2).div(var_m, axis=0)).clip(lower=0))
    S = {"① 12-1개월 모멘텀": c.shift(21) / c.shift(252) - 1, "② 1개월 반전": c / c.shift(21) - 1,
         "③ 52주 고가 근접도": c / c.rolling(252, min_periods=200).max(), "④ 60일 변동성": r.rolling(60, min_periods=40).std(),
         "⑤ 고유 변동성": ivol, "⑥ 회전율": tv.rolling(20, min_periods=15).mean() / mcap,
         "⑦ Amihud 비유동성": (r.abs() / tv.replace(0, np.nan)).rolling(20, min_periods=15).mean() * 1e9, "⑧ 시가총액": mcap}
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    eq = quarterly(fin, "equity")
    ni = quarterly(fin, "ni").sort_values(["stock_code", "year", "q"])
    ni["ttm"] = ni.groupby("stock_code")["value"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    E = asof_panel(eq.dropna(subset=["value"]), "value", c.index, set(codes))
    N = asof_panel(ni.dropna(subset=["ttm"]), "ttm", c.index, set(codes))
    S["⑨ 장부 ÷ 시가(B/M)"] = (E.where(E > 0) / mcap)
    S["⑩ 이익 ÷ 시가(E/P)"] = N / mcap
    A = annual(pd.read_csv(data_dir() / "_dart" / "fs_full.csv", dtype={"stock_code": str, "rcept_dt": str, "year": str}))
    A["gpa"] = A.get("gp") / A["assets"]
    A["ag"] = A["assets"] / A["assets_prev"] - 1
    A["acc"] = (A.get("ni") - A.get("cfo")) / A["assets"]
    for col, nm in (("gpa", "⑪ 매출총이익 ÷ 총자산"), ("ag", "⑫ 자산 증가율"), ("acc", "⑬ 발생액 ÷ 총자산")):
        S[nm] = asof_panel(A.dropna(subset=[col]), col, c.index, set(codes))
    rng = np.random.default_rng(7)
    fixed = dict(zip(codes, rng.random(len(codes))))
    S["위약 · 종목별 고정 무작위"] = pd.DataFrame({cd: fixed[cd] for cd in codes}, index=c.index)
    S["참고 · 코드 번호(상장 시기 대용)"] = pd.DataFrame({cd: float(cd[:3]) if cd[:3].isdigit() else np.nan for cd in codes}, index=c.index)
    S["위약 · 무작위"] = pd.DataFrame(rng.random((len(idx), len(codes))), index=idx, columns=codes).reindex(c.index)
    return {k: v.reindex(idx) for k, v in S.items()}, E


def long_short(sig: pd.DataFrame, d: int, fwd: pd.DataFrame, mcap: pd.DataFrame, vw: bool) -> pd.DataFrame:
    rows, prev = [], (pd.Series(dtype=float), pd.Series(dtype=float))
    for t in sig.index:
        s = sig.loc[t].dropna()
        f = fwd.loc[t].reindex(s.index)
        ok = f.notna() & mcap.loc[t].reindex(s.index).gt(0)
        s, f = s[ok], f[ok]
        if len(s) < 50:
            continue
        nq = 10 if len(s) >= 300 else 5
        q = pd.qcut((d * s).rank(method="first"), nq, labels=False)
        legs = []
        for side in (nq - 1, 0):
            mem = q.index[q == side]
            w = (mcap.loc[t, mem] / mcap.loc[t, mem].sum()) if vw else pd.Series(1 / len(mem), index=mem)
            legs.append(w)
        ret = float((legs[0] * f[legs[0].index]).sum() - (legs[1] * f[legs[1].index]).sum()) * 100
        turn = sum(float(legs[i].sub(prev[i], fill_value=0).abs().sum()) for i in (0, 1))
        prev = (legs[0], legs[1])
        rows.append({"entry_date": t, "gross": ret, "turn": turn, "R": ret - COST1 * turn, "n": len(s), "nq": nq})
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    P = panel()
    c = P["close"]
    sh = pd.read_csv(data_dir() / "_dart" / "shares_validation.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
    c = c[[x for x in c.columns if x in sh.index]]
    P = {k: v[c.columns] for k, v in P.items()}
    mcap = c * sh.reindex(c.columns)
    s = pd.Series(range(len(c.index)), index=c.index)
    me = c.index[s.groupby(c.index.to_period("M")).max().to_numpy()]
    idx = me[(me >= START)][:-1]
    fwd = (c.reindex(me).shift(-1) / c.reindex(me) - 1).reindex(idx)
    S, E = build_signals(P, mcap, idx)
    mc = mcap.reindex(idx)
    v2.CELLS.clear()
    res, monthly = {}, []
    for name, d, grp in SIGNALS:
        cover = round(float(S[name].notna().sum(1).mean()), 0)
        for vw in (False, True):
            x = long_short(S[name], d, fwd, mc, vw)
            wn = "시총 가중" if vw else "등가중"
            x["code"] = name
            x["reg"] = x.entry_date.map(reg)
            monthly.append(x.assign(signal=name, weight=wn))
            key = f"{grp} {name} · {wn}"
            j, jo = judge(x[["code", "entry_date", "R"]], v2.RNG), judge(x.assign(R=-x.gross - COST1 * x.turn)[["code", "entry_date", "R"]], v2.RNG)
            g = x.gross
            p = v2.boot_p(x.assign(R=g), False)
            tt = lambda z: round(float(z.mean() / z.std() * np.sqrt(len(z))), 2) if len(z) > 2 else None
            cell = {"칸": key, "묶음": grp, "n(월)": int(len(x)), "평균 종목 수": cover, "분위": int(x.nq.median()) if len(x) else None,
                    "월 평균 비용 전": round(float(g.mean()), 3), "월 평균 비용 뒤": round(float(x.R.mean()), 3),
                    "평균 회전율": round(float(x.turn.mean()), 2), "t(비용 전)": tt(g),
                    "R 앞": j.get("R 앞"), "R 최근1": j.get("R 최근1"), "R 최근2": j.get("R 최근2"), "R 최근": j.get("R 최근"),
                    "최근 CI": j.get("최근 CI"), "상위1% 뺀": j.get("상위1% 뺀 최근"), "상위1주 뺀": j.get("상위1주 뺀 최근"),
                    "승률(월)": round(float((x.R > 0).mean()), 3), "수익 배수": j.get("수익 배수"),
                    "판정": j.get("판정"), "반대 방향 판정": jo.get("판정"), "반대 R 앞 / 최근": [jo.get("R 앞"), jo.get("R 최근")], "p": p,
                    "장세": {rg: round(float(x[x.reg == rg].R.mean()), 3) for rg in ("상승장", "횡보·전환", "하락장") if (x.reg == rg).any()}}
            v2.CELLS.append(cell)
            res[key] = cell
            print(key, cell["n(월)"], cell["월 평균 비용 전"], cell["월 평균 비용 뒤"], cell["t(비용 전)"], cell["R 앞"], cell["R 최근"],
                  cell["판정"], cell["반대 방향 판정"], flush=True)
    # 무작위 순위 200번 — 롱숏 월 평균(비용 전) · t 분포(위약 기준선)
    nulls = {"등가중": [], "시총 가중": []}
    base_sig = S["위약 · 무작위"]
    for i in range(200):
        rr = np.random.default_rng(1000 + i)
        rs = pd.DataFrame(rr.random(base_sig.shape), index=base_sig.index, columns=base_sig.columns)
        for vw, wn in ((False, "등가중"), (True, "시총 가중")):
            z = long_short(rs, 1, fwd, mc, vw).gross
            nulls[wn].append((float(z.mean()), float(z.mean() / z.std() * np.sqrt(len(z)))))
    res["무작위 200번 기준선"] = {wn: {"월 평균 2.5 · 97.5%": [round(float(np.percentile([a for a, _ in v], q)), 3) for q in (2.5, 97.5)],
                                    "t 2.5 · 97.5%": [round(float(np.percentile([b for _, b in v], q)), 2) for q in (2.5, 97.5)],
                                    "|t| ≥ 2 비율": round(float(np.mean([abs(b) >= 2 for _, b in v])), 3)} for wn, v in nulls.items()}
    print("무작위 기준선", res["무작위 200번 기준선"], flush=True)
    for c_ in v2.CELLS:
        wn = c_["칸"].rsplit(" · ", 1)[-1]
        ts = sorted(abs(b) for _, b in nulls[wn])
        c_["무작위보다 |t| 큰 비율"] = None if c_["t(비용 전)"] is None else round(float(np.mean([abs(c_["t(비용 전)"]) > t for t in ts])), 3)
    qs = v2.bh([c_["p"] for c_ in v2.CELLS])
    GOOD = ("검증됨", "최근경향")
    for c_, q in zip(v2.CELLS, qs):
        c_["q"] = q
        c_["살아남음"] = bool(q is not None and q <= 0.10 and (c_["판정"] in GOOD or c_["반대 방향 판정"] in GOOD))
    # PBR 밴드(자기 5년 백분위)와 B/M(종목 간) 월말 순위 상관
    ratio = c / E.where(E > 0)
    pct = ratio.rolling(1250, min_periods=250).rank(pct=True).reindex(idx)
    bm = S["⑨ 장부 ÷ 시가(B/M)"]
    rho = [bm.loc[t].rank().corr((1 - pct.loc[t]).rank()) for t in idx]
    res["PBR 밴드 − B/M 월말 순위 상관(평균)"] = round(float(np.nanmean(rho)), 3)
    pd.DataFrame(v2.CELLS).to_csv(results_dir() / "cross_section_cells.csv", index=False, encoding="utf-8-sig")
    pd.concat(monthly).to_csv(results_dir() / "cross_section_monthly.csv", index=False, encoding="utf-8-sig")
    res["살아남은 칸"] = [c_["칸"] for c_ in v2.CELLS if c_["살아남음"]]
    (results_dir() / "cross_section.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(v2.CELLS), "살아남음", res["살아남은 칸"], "PBR 상관", res["PBR 밴드 − B/M 월말 순위 상관(평균)"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
