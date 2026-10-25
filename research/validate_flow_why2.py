"""9.327 수급 되돌림 원인 2차 — 문헌 가설 4개(H1 비싼 종목 쏠림 · H2 쏠림 뒤 과열 · H3 유동성 공급 보상 · H4 자금 유입 매수)
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_why2.py   → results/flow_why2.json · flow_why2_cells.csv

9.321 base + 9.326 250일 결과(flow_path250_parts/long_ret.pkl) + 신호(9.321 keep · 9.324 measures)를 다시 쓰고,
가격 특성(직전 120 · 250일 · 12-1) · 재무(장부가 ÷ 시총 · 영업이익률 · ROE) · 같은 주체 앞선 6개월 누적만 새로 붙인다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from fundamentals import quarterly
from rejudge_top_rules import judge, judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_path250 import add_long_returns
from validate_flow_scan import SUBJ, boot_p, subject_flow, wait_hub_window
from validate_flow_scan2 import CTRL, PARTS as PARTS2
from validate_flow_scan3 import measures
from validate_hub_themes2 import bh
from validate_pension_why import fm
from validate_trendlines import diff_p

START = pd.Timestamp("2016-01-01")
RECENT3 = pd.Timestamp("2023-10-01")
HS = (60, 250)
BASE = [f"q_{k}" for k in CTRL]
FUND = ["q_bm", "q_opm", "q_roe"]
MOMC = ["q_r120", "q_r250", "q_mom"]
SIG = {"① 연기금 연속 순매수 5일+": ("연기금", True, -1), "② 기관합계 꾸준함": ("기관합계", True, -1),
       "③ 외국인+기관 20일 누적 ÷ ADV": ("외국인+기관", False, -1), "④ 개인 20일 누적 ÷ ADV": ("개인", False, +1)}


def block(H) -> None:
    vb.BLOCK = 252 if H == 250 else 63


def features(P: pd.DataFrame) -> pd.DataFrame:
    """가격 특성 · 재무 · 앞선 6개월 누적(주체 4) — base 행 순서."""
    f = results_dir() / "flow_why2_parts" / "features.pkl"
    if f.exists():
        return pd.read_pickle(f)
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    Q = None
    for acc in ("equity", "ni", "op", "rev"):
        q = quarterly(fin, acc)[["stock_code", "year", "q", "value", "rcept_dt"]].rename(columns={"value": acc})
        q[["year", "q"]] = q[["year", "q"]].astype(int)
        Q = q if Q is None else Q.merge(q.drop(columns="rcept_dt"), on=["stock_code", "year", "q"], how="outer")
    Q = Q.dropna(subset=["rcept_dt"]).sort_values(["stock_code", "year", "q"])
    Q["k"] = Q.year * 4 + Q.q
    for acc in ("ni", "op", "rev"):
        roll = Q.groupby("stock_code")[acc].transform(lambda z: z.rolling(4).sum())
        span = Q.groupby("stock_code").k.transform(lambda z: z - z.shift(3))
        Q[f"{acc}4"] = roll.where(span == 3)
    Q["avail"] = pd.to_datetime(Q.rcept_dt, format="%Y%m%d")
    shares = pd.read_csv(data_dir() / "_dart" / "shares_validation.csv", dtype={"stock_code": str}).set_index("stock_code").shares
    cols = ["r120", "r250", "mom", "bm", "opm", "roe"] + [f"prior_{s}" for s in ("연기금", "기관합계", "외국인+기관", "개인")]
    out = {k: np.full(len(P), np.nan, np.float32) for k in cols}
    for code, g in P.groupby("code", observed=True):
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        c = m.clean(b).close
        c = c[~c.index.duplicated()]
        out["r120"][idx] = (c / c.shift(120) - 1).reindex(dts).to_numpy(np.float32)
        out["r250"][idx] = (c / c.shift(250) - 1).reindex(dts).to_numpy(np.float32)
        out["mom"][idx] = (c.shift(21) / c.shift(250) - 1).reindex(dts).to_numpy(np.float32)
        q = Q[Q.stock_code == code].sort_values("avail")
        if len(q) and code in shares.index:
            a = pd.merge_asof(pd.DataFrame({"date": dts}), q[["avail", "equity", "ni4", "op4", "rev4"]], left_on="date", right_on="avail")
            mc = c.reindex(dts).to_numpy(float) * float(shares[code])
            eq = a.equity.to_numpy(float)
            with np.errstate(all="ignore"):
                out["bm"][idx] = np.where((mc > 0) & np.isfinite(eq), eq / mc, np.nan)
                out["opm"][idx] = np.where(a.rev4.to_numpy(float) > 0, a.op4.to_numpy(float) / a.rev4.to_numpy(float), np.nan)
                out["roe"][idx] = np.where(eq > 0, a.ni4.to_numpy(float) / eq, np.nan)
        for s in ("연기금", "기관합계", "외국인+기관", "개인"):
            fl = subject_flow(code, s)
            if fl is not None:
                out[f"prior_{s}"][idx] = fl.shift(20).rolling(120).sum().reindex(dts).to_numpy(np.float32)
    F = pd.DataFrame(out, index=P.index)
    f.parent.mkdir(parents=True, exist_ok=True)
    F.to_pickle(f)
    return F


def ecell(name, s: pd.Series, sgn: int, rng, **extra) -> dict:
    """부호 맞춘 계열을 0과 비교(judge) — 기대 방향 > 0."""
    s = s.dropna()
    c = {"칸": name, **extra, "날 수 앞/최근": [int((s.index < m.SPLIT).sum()), int((s.index >= m.SPLIT).sum())],
         "값 앞/최근(원 부호)": [round(float(s[s.index < m.SPLIT].mean()), 3), round(float(s[s.index >= m.SPLIT].mean()), 3)]}
    if c["날 수 앞/최근"][1] < 30:
        return {**c, "판정": "표본 부족", "p": None}
    j = judge(pd.DataFrame({"code": "X", "entry_date": s.index, "R": sgn * s.to_numpy(float)}), rng)
    return {**c, "최근 CI(부호 맞춘)": j.get("최근 CI"), "최근1/최근2(부호 맞춘)": [j.get("R 최근1"), j.get("R 최근2")], "판정": j["판정"], "p": boot_p(s, rng)}


def paired(P, sel, half, val, H, cond, ctrl) -> pd.Series:
    a = fm(P, sel & half, val, H, cond, ctrl)
    b = fm(P, sel & ~half, val, H, cond, ctrl)
    return (a - b).dropna()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    wait_hub_window()
    F = features(P)
    print("features", F.notna().mean().round(3).to_dict(), flush=True)
    for k in F.columns:
        P[k] = F[k]
    for k in ("bm", "opm", "roe", "r120", "r250", "mom"):
        P[f"q_{k}"] = (P.groupby("date")[k].rank(pct=True) - 0.5).astype(np.float32)
    keep = {s: pickle.load(open(PARTS2 / f"subj_{SUBJ.index(s):02d}.pkl", "rb"))["keep"] for s in ("연기금", "외국인+기관", "개인")}
    wait_hub_window()
    vals = {"① 연기금 연속 순매수 5일+": keep["연기금"]["m6"], "② 기관합계 꾸준함": measures(P, "기관합계")["c1"],
            "③ 외국인+기관 20일 누적 ÷ ADV": keep["외국인+기관"]["m4"], "④ 개인 20일 누적 ÷ ADV": keep["개인"]["m4"]}
    mo = P.mo & (P.date >= START)
    hasf = P[["q_bm", "q_opm", "q_roe"]].notna().all(1)
    hasm = P[["q_r120", "q_r250", "q_mom"]].notna().all(1)
    med = lambda k: P[k] >= P.groupby("date")[k].transform("median")
    hi250, illiq, hivol = med("r250"), ~med("adv"), med("vol20")
    mk = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "inst_amt", "trust_amt", "pension_amt"], dtype={"date": str})
    mk.index = pd.to_datetime(mk.date)
    pct = lambda s: s.rolling(20).sum().rolling(250).apply(lambda w: (w[-1] >= w).mean(), raw=True)
    inflow = {k: (pct(mk[col].astype(float)) >= 2 / 3) for k, col in (("기관합계", "inst_amt"), ("투신", "trust_amt"), ("연기금", "pension_amt"))}
    cells, info = [], {}
    for nm, (subj, cond, sgn) in SIG.items():
        val = pd.Series(vals[nm], index=P.index)
        prior = P[f"prior_{subj}"] > 0
        info[nm] = {}
        for H in HS:
            block(H)
            tag = dict(신호=nm, 기간=H)
            # H1
            b1, c1_ = fm(P, mo & hasf, val, H, cond, BASE), fm(P, mo & hasf, val, H, cond, BASE + FUND)
            cells.append(ecell("H1 가치 · 수익성 통제 후 계수", c1_, sgn, rng, 가설="H1", **tag))
            # H2 a · b · c
            b2, c2_ = fm(P, mo & hasm, val, H, cond, BASE), fm(P, mo & hasm, val, H, cond, BASE + MOMC)
            cells.append(ecell("H2a 직전 120 · 250일 · 12-1 통제 후 계수", c2_, sgn, rng, 가설="H2", **tag))
            cells.append(ecell("H2b 직전 250일 상위 절반 − 하위 절반", paired(P, mo & hasm, hi250, val, H, cond, BASE), sgn, rng, 가설="H2", **tag))
            cells.append(ecell("H2c 같은 주체 앞선 6개월 순매수 − 아님", paired(P, mo & P[f"prior_{subj}"].notna(), prior, val, H, cond, BASE), sgn, rng, 가설="H2", **tag))
            # H3
            cells.append(ecell("H3 거래대금 하위 절반 − 상위 절반", paired(P, mo, illiq, val, H, cond, BASE), sgn, rng, 가설="H3", **tag))
            cells.append(ecell("H3 20일 변동성 상위 절반 − 하위 절반", paired(P, mo, hivol, val, H, cond, BASE), sgn, rng, 가설="H3", **tag))
            # H4
            base_s = fm(P, mo, val, H, cond, BASE)
            h4 = {}
            for k, fl in inflow.items():
                on = fl.reindex(base_s.index, method="pad").fillna(False).to_numpy()
                A = pd.DataFrame({"code": "X", "entry_date": base_s.index[on], "R": sgn * base_s.to_numpy()[on]})
                B = pd.DataFrame({"code": "X", "entry_date": base_s.index[~on], "R": sgn * base_s.to_numpy()[~on]})
                ns = [int((A.entry_date >= m.SPLIT).sum()), int((B.entry_date >= m.SPLIT).sum())]
                if min(ns) < 10:
                    h4[k] = {"판정": "표본 부족", "최근 달 수 유입 · 나머지": ns, "p": None}
                    continue
                j = judge_diff(A, B, rng)
                h4[k] = {"최근 달 수 유입 · 나머지": ns, "유입기 평균 · 나머지(부호 맞춘) 앞/최근": [[round(float(A[A.entry_date < m.SPLIT].R.mean()), 3), round(float(A[A.entry_date >= m.SPLIT].R.mean()), 3)],
                                                                                      [round(float(B[B.entry_date < m.SPLIT].R.mean()), 3), round(float(B[B.entry_date >= m.SPLIT].R.mean()), 3)]],
                         "차이(부호 맞춘)": {kk: v for kk, v in j.items() if kk != "판정"}, "판정": j["판정"], "p": diff_p(A, B, rng)}
            cells.append({"칸": "H4 기관합계 유입기 − 나머지 달", "가설": "H4", **tag, **h4["기관합계"]})
            # 서술: 축소 비율 · 분해
            mean = lambda s: float(s.mean()) if len(s) else np.nan
            allc = BASE + FUND + MOMC
            sel_all = mo & hasf & hasm
            dec = {}
            for lab, sl in (("전체", sel_all), ("바스켓 안", sel_all & P.basket)):
                b0, ca = fm(P, sl, val, H, cond, BASE), fm(P, sl, val, H, cond, allc)
                dec[lab] = {"같은 행 기준선": round(mean(b0), 3), "H1 + H2 통제 모두": round(mean(ca), 3), "남은 비율": round(mean(ca) / mean(b0), 3) if mean(b0) else None,
                            "최근 3년 기준선 · 모두 통제": [round(mean(b0[b0.index >= RECENT3]), 3), round(mean(ca[ca.index >= RECENT3]), 3)]}
            info[nm][H] = {"H1 같은 행 기준선 · 통제 후 · 비율": [round(mean(b1), 3), round(mean(c1_), 3), round(mean(c1_) / mean(b1), 3)],
                           "H2a 같은 행 기준선 · 통제 후 · 비율": [round(mean(b2), 3), round(mean(c2_), 3), round(mean(c2_) / mean(b2), 3)],
                           "H4 서술 투신 · 연기금": {k: {kk: v for kk, v in h4[k].items() if kk != "p"} for k in ("투신", "연기금")},
                           "분해(서술)": dec}
        # 서술: 신호 종목 가치 · 수익성 분위, H2 보조
        d = P[mo].assign(v=val[mo])
        sig_rows = d.v > 0.5 if cond else d.groupby("date").v.rank(pct=True) > (0.9 if sgn < 0 else 0.9)
        info[nm]["신호 종목 분위 평균(0 – 1, 0.5 = 보통)"] = {k: round(float(d.loc[sig_rows, f"q_{k}"].mean() + 0.5), 3) for k in ("bm", "opm", "roe", "r120", "r250")}
        info[nm]["신호 종목 정의(서술)"] = "조건 충족" if cond else "그날 상위 10%"
        aux = {}
        for H in HS:
            for lab, hh in (("직전 250일 상위 절반 ∧ 신호", hi250[mo]), ("직전 250일 하위 절반 ∧ 신호", ~hi250[mo] & d.r250.notna())):
                fl = sig_rows & hh
                dx = (d[f"x{H}"] - d.groupby("date")[f"x{H}"].transform("mean"))
                ex = d.assign(dx=dx)[fl].groupby("date").dx.mean()
                aux[f"{lab} · {H}일"] = {"매달 비율": round(float(fl.groupby(d.date).mean().mean()), 4),
                                         "원 초과 − 같은 날 전체 앞/최근": [round(float(ex[ex.index < m.SPLIT].mean()), 3), round(float(ex[ex.index >= m.SPLIT].mean()), 3)]}
        info[nm]["H2 보조"] = aux
        print("signal done", nm, flush=True)
    for c_, q in zip(cells, bh([c_.get("p") for c_ in cells])):
        c_["q"] = q
        c_["살아남음"] = bool(c_["판정"] == "검증됨" and q is not None and q <= 0.10)
    summ = {}
    t = pd.DataFrame(cells)
    for h in ("H1", "H2", "H3", "H4"):
        x = t[t["가설"] == h]
        summ[h] = {"칸": len(x), "살아남음": int(x["살아남음"].sum()), "표본 부족": int((x["판정"] == "표본 부족").sum()),
                   "판정 분포": x["판정"].value_counts().to_dict()}
    summ["H1 절반 이하로 준 칸(8 중)"] = sum(1 for nm in SIG for H in HS if abs(info[nm][H]["H1 같은 행 기준선 · 통제 후 · 비율"][2]) <= 0.5)
    summ["H2a 절반 이하로 준 칸(8 중)"] = sum(1 for nm in SIG for H in HS if abs(info[nm][H]["H2a 같은 행 기준선 · 통제 후 · 비율"][2]) <= 0.5)
    res = {"요약": summ, "칸": cells, "신호별 서술": info}
    out = results_dir()
    (out / "flow_why2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    t.to_csv(out / "flow_why2_cells.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
