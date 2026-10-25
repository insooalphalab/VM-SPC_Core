"""9.345 (1부) 국장 기술 분석을 미국에서 다시 — 거래량(9.328) · 이평선(9.330) · 기술 지표 단일(9.331 B) · 주봉 · 월봉(9.342) · 모멘텀(9.299) · 섹터 순환(9.343)
— docs/검증/07_수급_외부자료.md 사전 등록 그대로. 국장 스크립트의 측정 함수에 미국 일봉 읽기를 바꿔 끼워 같은 정의로 계산.

  python research/validate_us_rerun.py   → results/us_rerun.json · us_rerun_cells.csv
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

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge
from v2_config import results_dir
from validate_flow_scan import boot_p
from validate_flow_scan2 import CTRL, fm_series, judged, raw_series
from validate_hub_themes2 import bh
from validate_pension_why import fm
import us_base as ub

PARTS = ub.PARTS
RECENT3 = pd.Timestamp("2023-10-01")
SPY = lambda *a, **k: ub.us_bars("SPY")


def finish(cells: list, scan: str) -> list:
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        c_["검증"] = scan
        c_["방향"] = "따라가기(+)" if c_.get("따라가기 판정") == "검증됨" else "되돌림(−)" if c_.get("되돌림 판정") == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and c_.get("q") is not None and c_["q"] <= 0.10)
        c_["통제 겹침 — 해석 보류"] = bool(c_["살아남음"] and (c_.get("통제 R²") or 0) >= 0.9)
    return cells


def scan_cells(P, M, defs: dict, hs, rng, ctrl=None, r2f=None, sel_of=None) -> list:
    """defs: 측정 이름 → (키, 조건형). ctrl 주면 fm(P, …, ctrl), 아니면 9.321 fm_series."""
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)] if len(z) else None
    cells = []
    for nm, (k, cond) in defs.items():
        rr = r2f(P, M[k], cond) if r2f else None
        for H in hs:
            sel = sel_of(nm, H) if sel_of else (P.wk if H == 5 else P.mo)
            s = fm(P, sel, M[k], H, cond, ctrl) if ctrl else fm_series(P, sel, M[k], H, cond)
            if len(s) < 40:
                cells.append({"측정": nm, "기간": H, "판정": "표본 부족", "p": None})
                continue
            raw = raw_series(P, sel, M[k], H, cond)
            jr = judged(raw, rng) if len(raw) >= 40 else {"따라가기 판정": "표본 부족", "되돌림 판정": "표본 부족"}
            cells.append({"측정": nm, "기간": H, "조건형": cond, **judged(s, rng), "통제 R²": rr, "_s": s, "_k": k,
                          "원 스프레드 앞/최근": mm(raw), "원 판정(따라가기 / 되돌림)": [jr["따라가기 판정"], jr["되돌림 판정"]]})
    return cells


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = ub.us_base()
    print("US base", P.shape, P.code.nunique(), flush=True)
    out, Ms = {}, {}
    # 1 거래량(9.328)
    import validate_volume_scan as vs
    vs.stock_series, vs.PARTS, vs.load_bars = ub.us_series, PARTS / "volume", SPY
    vs.PARTS.mkdir(parents=True, exist_ok=True)
    Mv, Tv = vs.measures(P)
    Mv["indrank"] = vs.industry_rank(P, Tv)
    vs.conditions(P, Mv)
    defs = {**{k: (v, False) for k, v in vs.CONT.items()}, **{k: (v, True) for k, v in vs.COND.items()}}
    c1 = scan_cells(P, Mv, defs, (5, 20, 60, 120), rng)
    for c_ in vs.market_cells(Tv.where(Tv.notna().sum(axis=1) >= 100), rng) if False else []:
        pass
    Tv2 = Tv.copy()
    try:
        mc = vs.market_cells(Tv2, rng)
    except Exception as e:
        mc = [{"측정": f"E 시장 단위 오류 {e!r}", "판정": "계산 안 됨", "p": None}]
    out["1 거래량(9.328)"] = finish(c1 + mc, "9.328")
    Ms["1"] = (Mv, defs)
    print("volume done", flush=True)
    # 2 이평선(9.330)
    import validate_ma_scan as ms
    ms.stock_series, ms.PARTS, ms.load_bars = ub.us_series, PARTS / "ma", SPY
    ms.PARTS.mkdir(parents=True, exist_ok=True)
    Mm = ms.measures(P)
    Mm["tf"] = ms.trend_factor(P, Mm)
    defs = {**{k: (v, False) for k, v in ms.CONT.items()}, **{k: (v, True) for k, v in ms.COND.items()}}
    c2 = scan_cells(P, Mm, defs, (5, 20, 60, 120), rng, r2f=ms.r2)
    out["2 이평선(9.330)"] = finish(c2 + ms.market_cells(rng), "9.330")
    Ms["2"] = (Mm, defs)
    print("ma done", flush=True)
    # 3 기술 지표 단일(9.331 B)
    import validate_indicator_scan as ins
    ins.stock_series, ins.PARTS = ub.us_series, PARTS / "indicators"
    ins.PARTS.mkdir(parents=True, exist_ok=True)
    Mi = ins.indicators(P)
    defs = {nm: (k, cnd) for nm, (k, cnd) in ins.IND.items()}
    c3 = scan_cells(P, Mi, defs, (5, 20, 60), rng, r2f=ms.r2)
    out["3 기술 지표 단일(9.331 B)"] = finish(c3, "9.331 B")
    Ms["3"] = (Mi, defs)
    print("indicators done", flush=True)
    # 4 주봉 · 월봉(9.342)
    import validate_weekly_monthly as wm
    wm.load_bars = lambda b, c: ub.us_bars("SPY" if c == "069500" else c)
    wm.PARTS = PARTS / "weekly_monthly"
    wm.PARTS.mkdir(parents=True, exist_ok=True)
    Mw, cond = wm.measures(P)
    P["q_r250"] = (pd.Series(Mw["_r250"].to_numpy(), index=P.index).groupby(P.date).rank(pct=True) - 0.5).astype(np.float32)
    defs = {nm: (nm, c) for nm, c in cond.items()}
    sel_of = lambda nm, H: (P.wk if nm.startswith("W") else P.mo) & (P.date >= ub.START)
    c4 = scan_cells(P, Mw, defs, (20, 60, 120), rng, ctrl=wm.BASE, r2f=lambda P_, v, c: wm.r2c(P_, v, c, P_.mo), sel_of=sel_of)
    try:
        mk4 = wm.market_cells(rng)
    except Exception as e:
        mk4 = [{"측정": f"시장 단위 오류 {e!r}", "판정": "계산 안 됨", "p": None}]
    out["4 주봉 · 월봉(9.342)"] = finish(c4 + mk4, "9.342")
    Ms["4"] = (Mw, defs)
    print("weekly monthly done", flush=True)
    # 5 모멘텀(9.299)
    mom = {"12-1 모멘텀": np.full(len(P), np.nan), "6-1 모멘텀": np.full(len(P), np.nan)}
    for code, g in P.groupby("code", observed=True):
        b = ub.us_bars(code)
        c = b.close
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        mom["12-1 모멘텀"][idx] = (c.shift(21) / c.shift(252) - 1).reindex(dts).to_numpy()
        mom["6-1 모멘텀"][idx] = (c.shift(21) / c.shift(126) - 1).reindex(dts).to_numpy()
    Mo = pd.DataFrame(mom, index=P.index)
    Mo["1개월 수익(되돌림)"] = P.pr20
    defs = {k: (k, False) for k in Mo.columns}
    c5 = scan_cells(P, Mo, defs, (20, 60, 120), rng, r2f=ms.r2, sel_of=lambda nm, H: P.mo)
    out["5 모멘텀(9.299)"] = finish(c5, "9.299")
    Ms["5"] = (Mo, defs)
    print("momentum done", flush=True)
    # 6 섹터 순환(9.343)
    import validate_theme_rotation as tr
    etfs = [t for t in ub.US_ETFS() if t not in ("SPY", "QQQ")]
    C = pd.DataFrame({t: ub.us_bars(t).close for t in etfs}).sort_index()
    V = pd.DataFrame({t: ub.us_bars(t).close * ub.us_bars(t).volume for t in etfs}).sort_index()
    G = C.pct_change(fill_method=None) * 100
    G, V = G[G.index >= tr.START], V.reindex(G.index)[G.index >= tr.START]
    c6, d6 = tr.tests("미국 섹터 ETF", G, V, rng)
    for lab, key, blk in (("일", "rel", 21), ("주", "relw", 63)):
        pc, _ = tr.pair_cells("미국 섹터 ETF", d6[key], lab, blk, rng)
        c6 += pc
    rel = d6["rel"]
    cm = rel.rolling(126, min_periods=126).sum()
    fwd = rel[::-1].rolling(21, min_periods=21).sum()[::-1].shift(-1)
    me = rel.groupby(rel.index.to_period("M")).apply(lambda z: z.index[-1])
    s = tr.spread_series(cm.loc[me.to_numpy()], fwd.loc[me.to_numpy()], 1)
    c6.append({"소속표": "미국 섹터 ETF", "칸": "산업 모멘텀(Moskowitz – Grinblatt) 직전 6개월 → 다음 1개월(상위 3 − 하위 3, 월)", **tr.jb(s, 21, rng)})
    for c_ in c6:
        c_["측정"], c_["기간"] = c_.pop("칸"), None
    out["6 섹터 순환(9.343)"] = finish(c6, "9.343")
    print("sector done", flush=True)
    # 2단계
    cand = []
    for key, cells in out.items():
        for c_ in cells:
            if c_["살아남음"] and "_s" in c_ and (c_["기간"] or 0) >= 60 and not c_["통제 겹침 — 해석 보류"]:
                cost = 0.1 if c_["조건형"] else 0.2
                cand.append((abs(c_["계수 앞/최근"][1]) - cost, key[0], c_))
    from validate_ma_scan import stage2_series, topflag
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    mo = P.mo & (P.date >= ub.START)
    stage2, seen = [], set()
    for eff, sk, c_ in sorted(cand, key=lambda z: -z[0]):
        if eff <= 0 or c_["측정"] in seen:
            continue
        seen.add(c_["측정"])
        Mx, _ = Ms[sk]
        val = Mx[c_["_k"]]
        if str(c_["측정"]).startswith("W "):                     # 주 지표 → 그 달 마지막 주 값을 월 행에(9.342와 같음)
            wk_ = pd.DataFrame({"code": P.code, "date": P.date, "v": val})[P.wk].dropna()
            last = wk_.sort_values("date").groupby(["code", wk_.date.dt.to_period("M")], observed=True).v.last()
            key = list(zip(P.code[mo], P.date[mo].dt.to_period("M")))
            val = pd.Series(np.nan, index=P.index)
            val[mo] = [last.get(k, np.nan) for k in key]
        mode = "빼기" if c_["방향"].startswith("되돌림") else "사기"
        fl = topflag(P, val, c_["조건형"], pd.Series(True, index=P.index))
        x = stage2_series(P, fl, mode, "ret20", mo)
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), np.random.default_rng(7))
        hold = {}
        for Hh in (60, 250):
            xh = stage2_series(P, fl, mode, f"x{Hh}", mo)
            hold[f"{Hh}일 보유 앞/최근 · 최근 3년 · 이긴 달"] = mm(xh) + [round(float(xh[xh.index >= RECENT3].mean()), 3), round(float((xh > 0).mean()), 3)]
        stage2.append({"칸": f"{c_['측정']} · {c_['기간']}일 → {mode}", "모집단 대비 월 차이 앞/최근": mm(x), "최근 3년": round(float(x[x.index >= RECENT3].mean()), 3),
                       "이긴 달": round(float((x > 0).mean()), 3), "판정 세부": {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2")},
                       "판정": j["판정"], "p": boot_p(x, np.random.default_rng(9)), **hold})
        if len(stage2) == 3:
            break
    for c2, q in zip(stage2, bh([z["p"] for z in stage2])):
        c2["q"] = q
    # 국장 나란히
    kr = {}
    for f_, scan in (("volume_scan_cells.csv", "1"), ("ma_scan_cells.csv", "2"), ("indicator_scan_b_cells.csv", "3"), ("weekly_monthly_cells.csv", "4")):
        p = results_dir() / f_
        if p.exists():
            t = pd.read_csv(p)
            for _, r in t.iterrows():
                kr[(scan, str(r["측정"]), None if pd.isna(r.get("기간")) else int(r["기간"]))] = bool(r.get("살아남음"))
    th = json.loads((results_dir() / "theme_rotation.json").read_text(encoding="utf-8"))
    for c_ in th["칸"]:
        if c_["소속표"] in ("새 · 시점별", "이전 23군"):
            k_ = ("6", c_["칸"].replace("주 ", "주 ").strip(), None)
            kr[k_] = kr.get(k_, False) or bool(c_.get("살아남음"))
    side = {}
    rows = []
    for key, cells in out.items():
        cnt = {"양쪽 다": 0, "미장만": 0, "국장만": 0, "양쪽 다 안 됨": 0, "국장 칸 없음": 0}
        for c_ in cells:
            kk = (key[0], str(c_["측정"]), c_["기간"])
            us = c_["살아남음"]
            if kk not in kr:
                cnt["국장 칸 없음"] += 1
                lab = "국장 칸 없음"
            else:
                k_ = kr[kk]
                lab = "양쪽 다" if us and k_ else "미장만" if us else "국장만" if k_ else "양쪽 다 안 됨"
                cnt[lab] += 1
            c_["국장 대비"] = lab
        side[key] = {"칸": len(cells), "미장 살아남음": int(sum(c_["살아남음"] for c_ in cells)),
                     "국장 살아남음(같은 칸 기준)": int(sum(1 for c_ in cells if kr.get((key[0], str(c_["측정"]), c_["기간"])))), **cnt,
                     "우연 기대(미장)": round(sum(1 for c_ in cells if c_.get("p") is not None) * 0.05, 1)}
        for c_ in cells:
            c_.pop("_s", None)
            rows.append(c_)
    res = {"표본": {"행": int(len(P)), "종목": int(P.code.nunique()), "기간": [str(P.date.min().date()), str(P.date.max().date())]},
           "검증별 나란히": side, "살아남은 칸": [c_ for c_ in rows if c_["살아남음"]], "2단계": stage2}
    pd.DataFrame(rows).drop(columns=["_k"], errors="ignore").to_csv(results_dir() / "us_rerun_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "us_rerun.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"검증별 나란히": side, "2단계": stage2}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
