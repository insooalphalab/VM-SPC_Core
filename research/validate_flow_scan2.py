"""9.321 수급 되돌림 통제 후 재판정 + 범위 넓히기(한 가족 BH) · 9.322 롱만 쓸모 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_scan2.py   → results/flow_scan2.json · flow_scan2_cells.csv · flow_long_only.json
                                              (중간 results/flow_scan2_parts/ — 끊겨도 다시 실행하면 이어서)

9.320(validate_flow_scan.py)과 같은 나눔 · 이어 하기 · 평일 15:55 – 16:35 쉼.
판정은 모든 칸을 Fama-MacBeth 통제 후 계수로: 초과수익 ~ 수급(순위 또는 0/1) + 직전 5 · 20 · 60일 수익 · 20일 변동성 · 거래대금 순위, 날짜 × 업종 평균을 뺌(업종 고정효과 — 업종 코드에 시장이 들어 있어 코스닥 여부도 흡수).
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
from rejudge_top_rules import judge, pf
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import SUBJ, boot_p, codes, rebalance_dates, subject_flow, wait_hub_window
from validate_hub_themes2 import bh
from validate_industry_action import sectors

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
PARTS = results_dir() / "flow_scan2_parts"
A9 = ["기관합계", "연기금", "외국인+기관", "금융투자", "외국인+연기금", "프로그램", "투신", "개인", "기타법인"]
SELL3 = ["연기금", "기관합계", "외국인+기관"]
BASE_M = {"① 하루 부호": ("m1", True), "② 하루 크기": ("m2", False), "③ 5일 누적": ("m3", False), "④ 20일 누적": ("m4", False),
          "⑤ 60일 누적": ("m5", False), "⑥ 연속 5일+": ("m6", True), "⑦ 엇갈린 매집": ("m7", True), "⑧ 누적 가속": ("m8", False)}
NEW_M = {"연속 3일+": ("s3", True), "연속 10일+": ("s10", True), "연속 20일+": ("s20", True), "120일 누적": ("m120", False)}
SELL_M = {"연속 순매도 5일+": ("d5", True), "연속 순매도 10일+": ("d10", True)}
PATH_H = (1, 5, 10, 20, 40, 60, 120)
CTRL = ["r5p", "r20p", "r60p", "vol20", "ladv"]


def basket_codes() -> set:
    b = json.loads((_ROOT / "basket_watchlist.json").read_text(encoding="utf-8"))["themes"]
    out = set()
    for t in b.values():
        d = data_dir() / t["basket_name"]
        tgt = (t.get("target") or {}).get("code")
        out |= {p.stem for p in d.glob("*.csv") if p.stem != tgt and p.stem[:1].isdigit()}
    return out


def build_base() -> pd.DataFrame:
    f = PARTS / "base.pkl"
    if f.exists():
        return pd.read_pickle(f)
    wk, mo = rebalance_dates()
    keep = list(wk | mo)
    sec, bsk = sectors(), basket_codes()
    parts = []
    for i, code in enumerate(codes()):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)[["open", "close", "volume"]]
        pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
        pg.index = pd.to_datetime(pg.date)
        x = b.join(pg[["value"]], how="inner")
        x = x[~x.index.duplicated()]
        if len(x) < 300:
            continue
        o, c, n = x.open.to_numpy(float), x.close.to_numpy(float), len(x)
        sel = x.index.isin(keep)
        if not sel.any():
            continue
        adv = x.value.where(x.value > 0, x.close * x.volume).rolling(20).mean().shift(1)
        ret1 = x.close.pct_change()
        row = {"date": x.index[sel], "code": code, "adv": adv.to_numpy()[sel].astype(np.float32),
               "ladv": np.log(adv.where(adv > 0)).to_numpy()[sel].astype(np.float32),
               "pr20": (x.close / x.close.shift(20) - 1).to_numpy()[sel].astype(np.float32),
               "r5p": (x.close / x.close.shift(5) - 1).to_numpy()[sel].astype(np.float32),
               "r60p": (x.close / x.close.shift(60) - 1).to_numpy()[sel].astype(np.float32),
               "vol20": ret1.rolling(20).std().to_numpy()[sel].astype(np.float32),
               "ind": sec.get(code, "기타:0000"), "basket": code in bsk}
        for H in PATH_H:
            r = np.full(n, np.nan)
            r[:n - H] = (c[H:] / o[1:n - H + 1] - 1) * 100
            row[f"ret{H}"] = r[sel].astype(np.float32)
        parts.append(pd.DataFrame(row))
        if i % 200 == 0:
            print("base", i, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P["r20p"] = P.pr20
    P["code"], P["ind"] = P.code.astype("category"), P.ind.astype("category")
    for H in PATH_H:
        P[f"x{H}"] = (P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")).astype(np.float32)
        if H != 20:
            del P[f"ret{H}"]
    P["wk"], P["mo"] = P.date.isin(wk), P.date.isin(mo)
    for k in CTRL:                                               # 통제 변수 그날 순위
        P[f"q_{k}"] = (P.groupby("date")[k].rank(pct=True) - 0.5).astype(np.float32)
    PARTS.mkdir(parents=True, exist_ok=True)
    P.to_pickle(f)
    return P


def measures(P: pd.DataFrame, subj: str) -> pd.DataFrame:
    keys = ("m1", "m2", "m3", "m4", "m5", "m6", "m8", "s3", "s10", "s20", "m120", "d5", "d10", "sum5")
    out = {k: np.full(len(P), np.nan, np.float32) for k in keys}
    for code, g in P.groupby("code", observed=True):
        s = subject_flow(code, subj)
        if s is None:
            continue
        pos, neg = s > 0, s < 0
        up = pos.groupby((~pos).cumsum()).cumsum()
        dn = neg.groupby((~neg).cumsum()).cumsum()
        s5 = s.rolling(5).sum()
        raw = {"m1": pos.astype(float), "m2": s, "m3": s5, "m4": s.rolling(20).sum(), "m5": s.rolling(60).sum(),
               "m6": (up >= 5).astype(float), "m8": s5 - s5.shift(5), "s3": (up >= 3).astype(float), "s10": (up >= 10).astype(float),
               "s20": (up >= 20).astype(float), "m120": s.rolling(120).sum(), "d5": (dn >= 5).astype(float), "d10": (dn >= 10).astype(float),
               "sum5": s5}
        adv = g.adv.to_numpy(float)
        for k, v in raw.items():
            vv = v.reindex(g.date).to_numpy(float)
            if k in ("m2", "m3", "m4", "m5", "m8", "m120"):
                with np.errstate(all="ignore"):
                    vv = np.where(adv > 0, vv / adv, np.nan)
            out[k][g.index.to_numpy()] = vv.astype(np.float32)
    M = pd.DataFrame(out, index=P.index)
    pct = M.m4.groupby(P.date).rank(pct=True)
    M["m7"] = ((pct > 0.9) & (P.pr20 <= 0)).astype(np.float32).where(M.m4.notna())
    return M


def fm_series(P: pd.DataFrame, sel: pd.Series, val: pd.Series, H: int, cond: bool) -> pd.Series:
    """날짜별 수급 계수(통제 후)."""
    d = pd.DataFrame({"date": P.date, "ind": P.ind, "y": P[f"x{H}"], "v": val, **{k: P[f"q_{k}"] for k in CTRL}})[sel].dropna()
    if not cond:
        d["v"] = d.groupby("date").v.rank(pct=True) - 0.5
    cnt = d.groupby("date").v.transform("size") if not cond else d.groupby("date").v.transform("sum")
    d = d[cnt >= (100 if not cond else 10)]
    if d.empty:
        return pd.Series(dtype=float)
    cols = ["y", "v"] + CTRL
    d[cols] = d[cols] - d.groupby(["date", "ind"], observed=True)[cols].transform("mean")
    d = d.sort_values("date")
    dates, starts = np.unique(d.date.to_numpy(), return_index=True)
    Y, X = d.y.to_numpy(float), d[["v"] + CTRL].to_numpy(float)
    out = []
    for a, b in zip(starts, list(starts[1:]) + [len(d)]):
        xs, ys = X[a:b], Y[a:b]
        if len(ys) < 50 or np.allclose(xs[:, 0], 0):
            out.append(np.nan)
            continue
        out.append(np.linalg.lstsq(xs, ys, rcond=None)[0][0])
    return pd.Series(out, index=pd.DatetimeIndex(dates)).dropna()


def raw_series(P, sel, val, H, cond, by=None) -> pd.Series:
    """통제 없는 원 스프레드(9.320 방식). by가 있으면 그 분위 안에서 스프레드 → 평균(이중 정렬)."""
    d = pd.DataFrame({"date": P.date, "x": P[f"x{H}"], "v": val, "g": by if by is not None else 0})[sel].dropna()
    if cond:
        d["dx"] = d.x - d.groupby(["date", "g"]).x.transform("mean")
        f = d[d.v > 0.5]
        g = f.groupby("date").dx
        return g.mean()[g.size() >= 10]
    d = d[d.groupby(["date", "g"]).v.transform("size") >= 20]
    pct = d.groupby(["date", "g"]).v.rank(pct=True)
    top = d[pct > 0.9].groupby(["date", "g"]).x.mean()
    bot = d[pct <= 0.1].groupby(["date", "g"]).x.mean()
    return (top - bot).dropna().groupby(level=0).mean()


def judged(s: pd.Series, rng) -> dict:
    df = pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)})
    jp, jn = judge(df, rng), judge(df.assign(R=-df.R), rng)
    e, r_ = s[s.index < m.SPLIT], s[s.index >= m.SPLIT]
    d = 1 if r_.mean() >= 0 else -1
    return {"날 수 앞/최근": [len(e), len(r_)], "계수 앞/최근": [round(float(e.mean()), 3), round(float(r_.mean()), 3)],
            "최근 CI": jp.get("최근 CI"), "최근1/최근2": [jp.get("R 최근1"), jp.get("R 최근2")],
            "상위1% · 1주 뺀 최근": [jp.get("상위1% 뺀 최근"), jp.get("상위1주 뺀 최근")],
            "이긴 날 비율 최근(최근 방향)": round(float((d * r_ > 0).mean()), 3),
            "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": boot_p(s, rng)}


def cell(P, M, fam, subj, mname, mk, cond, H, rng, cells, store, val=None):
    sel = P.wk if H == 5 else P.mo
    v = M[mk] if val is None else val
    s = fm_series(P, sel, v, H, cond)
    if len(s) < 40:
        return
    c_ = {"가족": fam, "주체": subj, "측정": mname, "기간": H, **judged(s, rng)}
    cells.append(c_)
    store[(subj, mname, H)] = (mk, cond, v if val is not None else None)


def run_subject(P, j, rng) -> None:
    f = PARTS / f"subj_{j:02d}.pkl"
    if f.exists():
        return
    subj = SUBJ[j]
    M = measures(P, subj)
    cells, store = [], {}
    if subj in A9:
        for mname, (mk, cond) in BASE_M.items():
            for H in (5, 20, 60):
                cell(P, M, "A", subj, mname, mk, cond, H, rng, cells, store)
    for mname, (mk, cond) in BASE_M.items():
        cell(P, M, "B 기간 120일", subj, mname, mk, cond, 120, rng, cells, store)
    for mname, (mk, cond) in NEW_M.items():
        for H in (5, 20, 60, 120):
            cell(P, M, "B 연속 · 120일 누적", subj, mname, mk, cond, H, rng, cells, store)
    if subj in SELL3:
        for mname, (mk, cond) in SELL_M.items():
            for H in (5, 20, 60, 120):
                cell(P, M, "B 매도 대칭", subj, mname, mk, cond, H, rng, cells, store)
    keep = {k: M[k].to_numpy() for k in ("m6", "d5", "sum5", "m4")}          # 조합 · 9.322용
    with open(f, "wb") as fh:
        pickle.dump({"cells": cells, "keep": keep}, fh)
    del M
    gc.collect()


def combos(P, rng) -> list:
    f = PARTS / "combos.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    k = {SUBJ[j]: pickle.load(open(PARTS / f"subj_{j:02d}.pkl", "rb"))["keep"] for j in range(len(SUBJ))}
    nan = lambda *a: np.isnan(np.vstack(a)).any(0)
    defs = {
        "연기금 연속 매수 5일+ ∧ 개인 연속 매도 5일+": ((k["연기금"]["m6"] > 0.5) & (k["개인"]["d5"] > 0.5), nan(k["연기금"]["m6"], k["개인"]["d5"])),
        "기관합계 5일 누적 > 0 ∧ 외국인 5일 누적 < 0": ((k["기관합계"]["sum5"] > 0) & (k["외국인"]["sum5"] < 0), nan(k["기관합계"]["sum5"], k["외국인"]["sum5"])),
        "외국인 · 기관합계 · 연기금 모두 연속 매수 5일+": ((k["외국인"]["m6"] > 0.5) & (k["기관합계"]["m6"] > 0.5) & (k["연기금"]["m6"] > 0.5),
                                              nan(k["외국인"]["m6"], k["기관합계"]["m6"], k["연기금"]["m6"])),
    }
    cells, store = [], {}
    for name, (flag, bad) in defs.items():
        val = pd.Series(np.where(bad, np.nan, flag.astype(np.float32)), index=P.index)
        for H in (5, 20, 60, 120):
            cell(P, None, "B 조합", "조합", name, "combo", True, H, rng, cells, store, val=val)
    out = {"cells": cells, "vals": {nm: np.where(bad, np.nan, fl.astype(np.float32)) for nm, (fl, bad) in defs.items()}}
    pickle.dump(out, open(f, "wb"))
    return out


def long_only(P) -> dict:
    """9.322 — 월 리밸런스 20일, 동일 가중, 비용 왕복 0.25%."""
    k = {s: pickle.load(open(PARTS / f"subj_{SUBJ.index(s):02d}.pkl", "rb"))["keep"] for s in ("연기금", "개인")}
    d = pd.DataFrame({"date": P.date, "r": P.ret20, "pen": k["연기금"]["m6"], "ind4": k["개인"]["m4"]})[P.mo].dropna(subset=["r"])
    d["top"] = d.groupby("date").ind4.rank(pct=True) > 0.9
    allm = d.groupby("date").r.mean()
    avoid = d[~(d.pen > 0.5)].groupby("date").r.mean()
    buy = d[d.top & d.ind4.notna()].groupby("date").r.mean()

    def stat(x: pd.Series, base: pd.Series | None, cost: float) -> dict:
        net = x - cost
        eq = (1 + net / 100).cumprod()
        res = {"달 수": len(x), "월 평균% (비용 뺀)": round(float(net.mean()), 3), "이긴 달 비율": round(float((net > 0).mean()), 3),
               "최대 낙폭%": round(float(((eq / eq.cummax()) - 1).min() * 100), 1), "누적 배수": round(float(eq.iloc[-1]), 2)}
        if base is not None:
            dd = (x - base).dropna()
            res.update({"모집단 대비 월 평균%p": round(float(dd.mean()), 3), "모집단 대비 이긴 달": round(float((dd > 0).mean()), 3)})
        return res

    out = {}
    for per, lo in (("전체 2016 –", START), ("최근 3년 2023-10 –", pd.Timestamp("2023-10-01"))):
        sl = lambda z: z[z.index >= lo]
        out[per] = {"모집단": stat(sl(allm), None, 0.25), "① 연기금 연속 5일+ 뺀 모집단": stat(sl(avoid), sl(allm), 0.25),
                    "② 개인 20일 누적 상위 10%": stat(sl(buy), sl(allm), 0.25)}
    rng = np.random.default_rng(1)
    for nm, x in (("① 피하기 − 모집단", (avoid - allm).dropna()), ("② 사기 − 모집단", (buy - allm).dropna())):
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), rng)
        out[f"판정 {nm}"] = {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "판정")}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = build_base()
    print("base", P.shape, round(P.memory_usage(deep=True).sum() / 1e6), "MB", flush=True)
    for j, subj in enumerate(SUBJ):
        wait_hub_window()
        run_subject(P, j, np.random.default_rng(100 + j))
        print("subject done", j, subj, flush=True)
    cb = combos(P, np.random.default_rng(999))
    cells = []
    for j in range(len(SUBJ)):
        cells += pickle.load(open(PARTS / f"subj_{j:02d}.pkl", "rb"))["cells"]
    cells += cb["cells"]
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기" if c_["따라가기 판정"] == "검증됨" else "되돌림" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
    surv = [c_ for c_ in cells if c_["살아남음"]]
    print("cells", len(cells), "survive", len(surv), flush=True)
    # 보조 — 살아남은 칸만, 주체별로 측정을 다시 계산
    r20q = np.floor(P.groupby("date").r20p.rank(pct=True).mul(5).clip(upper=4.999))
    lookup = {**{nm: v for nm, v in BASE_M.items()}, **NEW_M, **SELL_M}
    for subj in sorted({c_["주체"] for c_ in surv}):
        wait_hub_window()
        M = measures(P, subj) if subj != "조합" else None
        for c_ in [z for z in surv if z["주체"] == subj]:
            H = c_["기간"]
            if subj == "조합":
                val, cond = pd.Series(cb["vals"][c_["측정"]], index=P.index), True
            else:
                mk, cond = lookup[c_["측정"]]
                val = M[mk]
            sel = P.wk if H == 5 else P.mo
            raw = raw_series(P, sel, val, H, cond)
            dbl = raw_series(P, sel, val, H, cond, by=r20q)
            bsk = raw_series(P, sel & P.basket, val, H, cond)
            mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
            c_["원 스프레드 앞/최근"], c_["이중 정렬(20일 수익 5분위) 앞/최근"], c_["바스켓 안 앞/최근"] = mm(raw), mm(dbl), mm(bsk)
            c_["경로 누적 초과 앞/최근"] = {f"{h}일": mm(raw_series(P, P.mo, val, h, cond)) for h in (1, 5, 10, 20, 40, 60, 120)}
        del M
        gc.collect()
    lo = long_only(P)
    out = results_dir()
    pd.DataFrame(cells).to_csv(out / "flow_scan2_cells.csv", index=False, encoding="utf-8-sig")
    t = pd.DataFrame(cells)
    summ = {"칸 수": len(cells), "A 칸": int((t["가족"] == "A").sum()), "B 칸": int((t["가족"] != "A").sum()), "살아남은 칸": len(surv),
            "살아남은 A": int(sum(c_["가족"] == "A" for c_ in surv)), "살아남은 B": int(sum(c_["가족"] != "A" for c_ in surv))}
    (out / "flow_scan2.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "flow_long_only.json").write_text(json.dumps(lo, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    for c_ in surv:
        print({k: v for k, v in c_.items() if k not in ("p", "경로 누적 초과 앞/최근")})
    print(json.dumps(lo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
