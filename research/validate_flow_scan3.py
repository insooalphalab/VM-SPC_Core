"""9.324 누적 수급 확장(정규화 · 더 긴 누적 · 누적의 질 · 전환점 · 가격 4분면 · 주체 사이 · 업종 단위 · 대차 · 신용, 한 가족 BH)
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_scan3.py   → results/flow_scan3.json · flow_scan3_cells.csv
                                              (중간 results/flow_scan3_parts/ — 끊겨도 다시 실행하면 이어서)

9.321(validate_flow_scan2.py)의 base · 통제(fm_series) · 판정(judged) · 원 스프레드(raw_series)를 그대로 쓰고,
주체마다 그 주체 열만 읽어 측정 → 칸 → subj_{j}.pkl, 평일 15:55 – 16:35 쉼.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import INV, SUBJ, subject_flow, wait_hub_window
from validate_flow_scan2 import A9, PARTS as PARTS2, fm_series, judged, raw_series
from validate_hub_themes2 import bh

vb.BLOCK = 63
PARTS = results_dir() / "flow_scan3_parts"
S10 = A9 + ["외국인"]
HS = (20, 60, 120)
RECENT3 = pd.Timestamp("2023-10-01")
BANS = [(pd.Timestamp("2020-03-16"), pd.Timestamp("2021-05-02")), (pd.Timestamp("2023-11-06"), pd.Timestamp("2025-03-30"))]
# 측정 이름 → (키, 조건형인가, 가족)
MEAS10 = {"A① 20일 누적 ÷ 거래대금 합": ("a1_20", False, "A 정규화"), "A① 60일 누적 ÷ 거래대금 합": ("a1_60", False, "A 정규화"),
          "A② 20일 누적 자기 250일 백분위": ("a2_20", False, "A 정규화"), "A② 60일 누적 자기 250일 백분위": ("a2_60", False, "A 정규화"),
          "C① 꾸준함(20일 중 15일+ 순매수)": ("c1", True, "C 누적의 질"), "C② 몰아 사기(최대 하루 ≥ 누적 50%)": ("c2", True, "C 누적의 질"),
          "D① 60일 누적 음 → 양(최근 20일 안)": ("d1", True, "D 전환점"), "D② 60일 누적 250일 최고(최근 20일 안)": ("d2", True, "D 전환점"),
          "E 상위 10% ∧ 20일 수익 > 0(같이 오름)": ("e1", True, "E 가격 4분면"), "E 하위 10% ∧ 20일 수익 ≤ 0(팔며 내림)": ("e2", True, "E 가격 4분면"),
          "E 하위 10% ∧ 20일 수익 > 0(팔며 오름)": ("e3", True, "E 가격 4분면")}
MEAS_B = {"B 250일 누적 ÷ ADV": ("b250", False, "B 더 긴 누적")}
MEAS_H = {"대차잔고 주수 20일 변화율": "h_loan20", "대차잔고 주수 60일 변화율": "h_loan60", "신용잔고 주수 20일 변화율": "h_cr20",
          "신용잔고 주수 60일 변화율": "h_cr60", "공매도 거래대금 비중 20일 평균": "h_ss20"}
MEAS_F = {"F① (개인 − 기관합계) 20일 누적 ÷ ADV": "f1", "F② (외국인 − 연기금) 20일 누적 ÷ ADV": "f2", "F③ 20일 누적 양인 주체 수(11 중)": "f3"}
_VALUE: dict = {}


def trade_value(code: str) -> pd.Series:
    if code not in _VALUE:
        pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
        s = pd.Series(pg.value.astype(float).to_numpy(), index=pd.to_datetime(pg.date))
        _VALUE[code] = s[~s.index.duplicated()]
    return _VALUE[code]


def measures(P: pd.DataFrame, subj: str) -> dict:
    """base 행 순서에 맞춘 측정 — B는 14주체 모두, 나머지는 S10만. keep(F · G용 원 단위 20 · 60일 누적, 20일 누적 부호)."""
    full = subj in S10
    keys = ["b250", "s20", "s60", "pos20"] + ([k for k, *_ in MEAS10.values()] + ["m4"] if full else [])
    out = {k: np.full(len(P), np.nan, np.float32) for k in keys}
    for code, g in P.groupby("code", observed=True):
        s = subject_flow(code, subj)
        if s is None:
            continue
        s20, s60 = s.rolling(20).sum(), s.rolling(60).sum()
        raw = {"b250": s.rolling(250).sum(), "s20": s20, "s60": s60, "pos20": (s20 > 0).astype(float).where(s20.notna())}
        if full:
            tv = trade_value(code).reindex(s.index)
            v20, v60 = tv.rolling(20).sum(), tv.rolling(60).sum()
            ev1 = ((s60 > 0) & (s60.shift(1) < 0)).astype(float)
            ev2 = (s60 > s60.shift(1).rolling(250).max()).astype(float)
            raw.update({"a1_20": s20 / v20.where(v20 > 0), "a1_60": s60 / v60.where(v60 > 0),
                        "a2_20": s20.rolling(250).rank(pct=True), "a2_60": s60.rolling(250).rank(pct=True),
                        "c1": (((s > 0).rolling(20).sum() >= 15) & (s20 > 0)).astype(float).where(s20.notna()),
                        "c2": ((s20 > 0) & (s.rolling(20).max() >= 0.5 * s20)).astype(float).where(s20.notna()),
                        "d1": ev1.rolling(20).max().where(s60.shift(20).notna()),
                        "d2": ev2.rolling(20).max().where(s60.shift(270).notna()),
                        "m4": s20})
        adv = g.adv.to_numpy(float)
        idx = g.index.to_numpy()
        for k, v in raw.items():
            vv = v.reindex(g.date).to_numpy(float)
            if k in ("b250", "m4"):
                with np.errstate(all="ignore"):
                    vv = np.where(adv > 0, vv / adv, np.nan)
            out[k][idx] = vv.astype(np.float32)
    if full:
        pct = pd.Series(out["m4"], index=P.index).groupby(P.date).rank(pct=True)
        ok, up = ~np.isnan(out["m4"]) & P.pr20.notna().to_numpy(), (P.pr20 > 0).to_numpy()
        for k, f in (("e1", (pct > 0.9).to_numpy() & up), ("e2", (pct <= 0.1).to_numpy() & ~up), ("e3", (pct <= 0.1).to_numpy() & up)):
            out[k] = np.where(ok, f.astype(np.float32), np.nan).astype(np.float32)
    return out


def add_cell(P, cells, fam, subj, mname, val, cond, H, rng, store_key=None):
    s = fm_series(P, P.mo, pd.Series(val, index=P.index), H, cond)
    if len(s) < 40:
        return
    cells.append({"가족": fam, "주체": subj, "측정": mname, "기간": H, "조건형": cond, **judged(s, rng), "_s": s})


def run_subject(P, j, rng) -> None:
    f = PARTS / f"subj_{j:02d}.pkl"
    if f.exists():
        return
    subj = SUBJ[j]
    M = measures(P, subj)
    cells = []
    for mname, (k, cond, fam) in {**MEAS_B, **(MEAS10 if subj in S10 else {})}.items():
        for H in HS:
            add_cell(P, cells, fam, subj, mname, M[k], cond, H, rng)
    keep = {k: M[k] for k in ("s20", "s60", "pos20")}
    with open(f, "wb") as fh:
        pickle.dump({"cells": cells, "keep": keep}, fh)
    del M
    gc.collect()


def keeps() -> dict:
    return {SUBJ[j]: pickle.load(open(PARTS / f"subj_{j:02d}.pkl", "rb"))["keep"] for j in range(len(SUBJ))}


def f_values(P, K) -> dict:
    adv = P.adv.to_numpy(float)
    with np.errstate(all="ignore"):
        f1 = np.where(adv > 0, (K["개인"]["s20"] - K["기관합계"]["s20"]) / adv, np.nan)
        f2 = np.where(adv > 0, (K["외국인"]["s20"] - K["연기금"]["s20"]) / adv, np.nan)
    pos = np.vstack([K[s_]["pos20"] for s_ in INV])
    f3 = np.where(np.isnan(pos).any(0), np.nan, np.nansum(pos, 0))
    return {"f1": f1, "f2": f2, "f3": f3}


def f_cells(P, K, rng) -> list:
    f = PARTS / "f.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    V, cells = f_values(P, K), []
    for mname, k in MEAS_F.items():
        for H in HS:
            add_cell(P, cells, "F 주체 사이", "주체 사이", mname, V[k], False, H, rng)
    pickle.dump(cells, open(f, "wb"))
    return cells


def g_cells(P, K, rng) -> list:
    f = PARTS / "g.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    base = P.loc[P.mo, ["date", "ind", "adv", "x20", "x60"]].copy()
    base = base[~base.ind.astype(str).str.endswith(":0000")]
    cells = []
    for subj in S10:
        for nm, key in (("20일 누적", "s20"), ("60일 누적", "s60")):
            d = base.assign(f=K[subj][key][base.index])
            d = d[d.f.notna() & (d.adv > 0)]
            for H in (20, 60):
                z = d.dropna(subset=[f"x{H}"])
                g = z.groupby(["date", "ind"], observed=True).agg(f=("f", "sum"), adv=("adv", "sum"), y=(f"x{H}", "mean"), n=("f", "size"))
                g = g[g.n >= 5].reset_index()
                g["v"] = g.f / g.adv
                g["t"] = g.groupby("date").v.rank(pct=True)
                ok = g.groupby("date").v.transform("size") >= 9
                g = g[ok]
                s = (g[g.t > 2 / 3].groupby("date").y.mean() - g[g.t <= 1 / 3].groupby("date").y.mean()).dropna()
                s.index = pd.DatetimeIndex(s.index)
                if len(s) < 40:
                    continue
                cells.append({"가족": "G 업종 단위", "주체": subj, "측정": f"업종 {nm} ÷ 업종 ADV(상위 − 하위 3분위)", "기간": H, "조건형": False,
                              "업종 수 평균": round(float(g.groupby("date").size().mean()), 1), **judged(s, rng), "_s": s})
    pickle.dump(cells, open(f, "wb"))
    return cells


def h_values(P) -> dict:
    cal = load_bars(LONG_HISTORY, "069500").index
    out = {k: np.full(len(P), np.nan, np.float32) for k in MEAS_H.values()}
    for code, g in P.groupby("code", observed=True):
        idx, dts = g.index.to_numpy(), g.date
        sh = data_dir() / "_short" / f"{code}.csv"
        if sh.exists():
            d = pd.read_csv(sh, usecols=["date", "loan_stcn", "ssts_amt_pct"], dtype={"date": str})
            d.index = pd.to_datetime(d.date)
            d = d[~d.index.duplicated()].reindex(cal[(cal >= d.index.min()) & (cal <= d.index.max())]).ffill(limit=5)
            ln = d.loan_stcn.astype(float).where(lambda z: z > 0)
            ss = d.ssts_amt_pct.astype(float)
            for a, b in BANS:
                ss[(ss.index >= a) & (ss.index <= b)] = np.nan
            out["h_loan20"][idx] = (ln / ln.shift(20) - 1).reindex(dts).to_numpy(np.float32)
            out["h_loan60"][idx] = (ln / ln.shift(60) - 1).reindex(dts).to_numpy(np.float32)
            out["h_ss20"][idx] = ss.rolling(20).mean().reindex(dts).to_numpy(np.float32)
        cr = data_dir() / "_credit" / f"{code}.csv"
        if cr.exists():
            d = pd.read_csv(cr, usecols=["date", "loan_shares"], dtype={"date": str})
            d.index = pd.to_datetime(d.date)
            d = d[~d.index.duplicated()].reindex(cal[(cal >= d.index.min()) & (cal <= d.index.max())]).ffill(limit=5)
            c = d.loan_shares.astype(float).where(lambda z: z > 0)
            out["h_cr20"][idx] = (c / c.shift(20) - 1).reindex(dts).to_numpy(np.float32)
            out["h_cr60"][idx] = (c / c.shift(60) - 1).reindex(dts).to_numpy(np.float32)
    return out


def h_cells(P, rng) -> list:
    f = PARTS / "h.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    V, cells = h_values(P), []
    for mname, k in MEAS_H.items():
        for H in HS:
            add_cell(P, cells, "H 대차 · 신용", "대차 · 신용", mname, V[k], False, H, rng)
    pickle.dump(cells, open(f, "wb"))
    return cells


def mm(z: pd.Series) -> list:
    return [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    PARTS.mkdir(parents=True, exist_ok=True)
    P = pd.read_pickle(PARTS2 / "base.pkl")
    print("base", P.shape, flush=True)
    for j, subj in enumerate(SUBJ):
        wait_hub_window()
        run_subject(P, j, np.random.default_rng(300 + j))
        print("subject done", j, subj, flush=True)
    K = keeps()
    wait_hub_window()
    cf = f_cells(P, K, np.random.default_rng(401))
    print("F done", flush=True)
    cg = g_cells(P, K, np.random.default_rng(402))
    print("G done", flush=True)
    del K
    gc.collect()
    wait_hub_window()
    ch = h_cells(P, np.random.default_rng(403))
    print("H done", flush=True)
    cells = []
    for j in range(len(SUBJ)):
        cells += pickle.load(open(PARTS / f"subj_{j:02d}.pkl", "rb"))["cells"]
    cells += cf + cg + ch
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기" if c_["따라가기 판정"] == "검증됨" else "되돌림" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
        s = c_["_s"]
        c_["최근 3년 평균(통제 후 · G는 원)"] = round(float(s[s.index >= RECENT3].mean()), 3)
        cost = 0.25 if c_["조건형"] else 0.5
        d = 1 if c_["계수 앞/최근"][1] >= 0 else -1
        c_["비용 뺀 앞/최근(최근 방향, 서술)"] = [round(d * c_["계수 앞/최근"][0] - cost, 3), round(d * c_["계수 앞/최근"][1] - cost, 3)]
    surv = [c_ for c_ in cells if c_["살아남음"]]
    print("cells", len(cells), "survive", len(surv), flush=True)
    # 보조 — 살아남은 칸만(G는 원 스프레드 = 판정 계열이라 최근 3년만)
    r20q = np.floor(P.groupby("date").r20p.rank(pct=True).mul(5).clip(upper=4.999))
    need = {c_["주체"] for c_ in surv if c_["가족"] != "G 업종 단위"}
    extra = {}
    if "주체 사이" in need:
        extra["주체 사이"] = f_values(P, keeps())
    if "대차 · 신용" in need:
        extra["대차 · 신용"] = h_values(P)
    for subj in sorted(need):
        wait_hub_window()
        M = extra.get(subj) or measures(P, subj)
        for c_ in [z for z in surv if z["주체"] == subj and z["가족"] != "G 업종 단위"]:
            key = {**{k: v[0] for k, v in {**MEAS10, **MEAS_B}.items()}, **MEAS_F, **MEAS_H}[c_["측정"]]
            val, cond, H = pd.Series(M[key], index=P.index), c_["조건형"], c_["기간"]
            raw = raw_series(P, P.mo, val, H, cond)
            c_["원 스프레드 앞/최근"] = mm(raw)
            c_["원 스프레드 최근 3년"] = round(float(raw[raw.index >= RECENT3].mean()), 3)
            c_["이중 정렬(20일 수익 5분위) 앞/최근"] = mm(raw_series(P, P.mo, val, H, cond, by=r20q))
            c_["바스켓 안 앞/최근"] = mm(raw_series(P, P.mo & P.basket, val, H, cond))
            c_["경로 누적 초과 앞/최근"] = {f"{h}일": mm(raw_series(P, P.mo, val, h, cond)) for h in (1, 5, 10, 20, 40, 60, 120)}
        del M
        gc.collect()
    for c_ in cells:
        c_.pop("_s", None)
    out = results_dir()
    t = pd.DataFrame(cells)
    t.to_csv(out / "flow_scan3_cells.csv", index=False, encoding="utf-8-sig")
    sv = pd.DataFrame(surv) if surv else pd.DataFrame(columns=["가족", "주체", "방향"])
    summ = {"칸 수": len(cells), "가족별 칸": t.groupby("가족").size().to_dict(), "살아남은 칸": len(surv),
            "가족별 살아남음": sv.groupby("가족").size().to_dict(), "주체 · 방향별 살아남음": {f"{a} · {b}": int(n) for (a, b), n in sv.groupby(["주체", "방향"]).size().items()}}
    (out / "flow_scan3.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    for c_ in surv:
        print({k: v for k, v in c_.items() if k not in ("p", "경로 누적 초과 앞/최근")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
