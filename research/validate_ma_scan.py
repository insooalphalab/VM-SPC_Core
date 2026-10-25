"""9.330 이평선 전수 탐색(측정 29 × 기간 4 + 시장 단위 12 = 128칸 한 가족 BH) + 2단계 쓸모 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_ma_scan.py   → results/ma_scan.json · ma_scan_cells.csv
                                           (중간 results/ma_scan_parts/measures.pkl)

9.321 base · 통제(fm_series) · 판정(judged) · 원 스프레드(raw_series), 9.328 종목 일봉 읽기(stock_series)를 그대로 쓴다.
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
from rejudge_top_rules import judge, judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_flow_path250 import add_long_returns
from validate_flow_scan import boot_p, wait_hub_window
from validate_flow_scan2 import CTRL, PARTS as PARTS2, fm_series, judged, raw_series
from validate_hub_themes2 import bh
from validate_trendlines import diff_p
from validate_volume_scan import stock_series

vb.BLOCK = 63
PARTS = results_dir() / "ma_scan_parts"
HS = (5, 20, 60, 120)
START = pd.Timestamp("2016-01-01")
RECENT3 = pd.Timestamp("2023-10-01")
TF_L = (3, 5, 10, 20, 50, 100, 200)
CONT = {"A 이격 5일": "d5", "A 이격 10일": "d10", "A 이격 20일": "d20", "A 이격 60일": "d60", "A 이격 120일": "d120", "A 이격 250일": "d250",
        "B 20일선 기울기": "s20", "B 60일선 기울기": "s60", "B 120일선 기울기": "s120",
        "C 5/20 비율": "r5_20", "C 20/60 비율": "r20_60", "C 60/120 비율": "r60_120", "C 50/200 비율": "r50_200", "C 수렴도(5 · 20 · 60 · 120 표준편차 ÷ 종가)": "conv",
        "F 60일선 위 연속 일수": "up60", "F 지난 60일 중 20일선 위 비율": "frac20", "G 추세 요인(Han · Zhou · Zhu)": "tf"}
COND = {"D 완전 정배열": "bull", "D 완전 역배열": "bear", "D 최근 20일 안 정배열 성립": "bull_new", "D 최근 20일 안 역배열 성립": "bear_new",
        "E 20/60 골든(20일 안)": "g20_60", "E 20/60 데드(20일 안)": "x20_60", "E 50/200 골든(20일 안)": "g50_200", "E 50/200 데드(20일 안)": "x50_200",
        "E 종가 60일선 상향 돌파(20일 안)": "u60", "E 종가 60일선 하향 이탈(20일 안)": "b60", "E 종가 120일선 상향 돌파(20일 안)": "u120", "E 종가 120일선 하향 이탈(20일 안)": "b120"}
SEEN = {"A 이격 250일": "9.299 52주 고가 · 모멘텀과 비슷"}


def within20(ev: pd.Series, base: pd.Series) -> pd.Series:
    return ev.astype(float).rolling(20).max().where(base.notna())


def measures(P: pd.DataFrame) -> pd.DataFrame:
    f = PARTS / "measures.pkl"
    if f.exists():
        return pd.read_pickle(f)
    out = {k: np.full(len(P), np.nan, np.float32) for k in list(CONT.values()) + list(COND.values()) + [f"tf{L}" for L in TF_L] if k != "tf"}
    for i, (code, g) in enumerate(P.groupby("code", observed=True)):
        x = stock_series(code)
        if x is None:
            continue
        c = x.close.astype(float)
        ma = {L: c.rolling(L).mean() for L in sorted({3, 5, 10, 20, 50, 60, 100, 120, 200, 250})}
        bull = (c > ma[5]) & (ma[5] > ma[20]) & (ma[20] > ma[60]) & (ma[60] > ma[120])
        bear = (c < ma[5]) & (ma[5] < ma[20]) & (ma[20] < ma[60]) & (ma[60] < ma[120])
        okb = ma[120].notna()
        cross_up = lambda a, b: (a > b) & (a.shift(1) <= b.shift(1))
        cross_dn = lambda a, b: (a < b) & (a.shift(1) >= b.shift(1))
        above60 = c > ma[60]
        s = {**{f"d{L}": c / ma[L] - 1 for L in (5, 10, 20, 60, 120, 250)},
             **{f"s{L}": ma[L] / ma[L].shift(20) - 1 for L in (20, 60, 120)},
             "r5_20": ma[5] / ma[20] - 1, "r20_60": ma[20] / ma[60] - 1, "r60_120": ma[60] / ma[120] - 1, "r50_200": ma[50] / ma[200] - 1,
             "conv": pd.concat([ma[5], ma[20], ma[60], ma[120]], axis=1).std(axis=1) / c,
             "up60": above60.groupby((~above60).cumsum()).cumsum().astype(float).where(ma[60].notna()),
             "frac20": (c > ma[20]).astype(float).where(ma[20].notna()).rolling(60).mean(),
             "bull": bull.astype(float).where(okb), "bear": bear.astype(float).where(okb),
             "bull_new": within20(bull & ~bull.shift(1, fill_value=False), ma[120].shift(20)),
             "bear_new": within20(bear & ~bear.shift(1, fill_value=False), ma[120].shift(20)),
             "g20_60": within20(cross_up(ma[20], ma[60]), ma[60].shift(20)), "x20_60": within20(cross_dn(ma[20], ma[60]), ma[60].shift(20)),
             "g50_200": within20(cross_up(ma[50], ma[200]), ma[200].shift(20)), "x50_200": within20(cross_dn(ma[50], ma[200]), ma[200].shift(20)),
             "u60": within20(cross_up(c, ma[60]), ma[60].shift(20)), "b60": within20(cross_dn(c, ma[60]), ma[60].shift(20)),
             "u120": within20(cross_up(c, ma[120]), ma[120].shift(20)), "b120": within20(cross_dn(c, ma[120]), ma[120].shift(20)),
             **{f"tf{L}": ma[L] / c for L in TF_L}}
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        for k, ser in s.items():
            out[k][idx] = ser.replace([np.inf, -np.inf], np.nan).reindex(dts).to_numpy(np.float32)
        if i % 200 == 0:
            print("measures", i, flush=True)
    M = pd.DataFrame(out, index=P.index)
    PARTS.mkdir(parents=True, exist_ok=True)
    M.to_pickle(f)
    return M


def trend_factor(P: pd.DataFrame, M: pd.DataFrame) -> np.ndarray:
    cols = [f"tf{L}" for L in TF_L]
    mo = P.mo & (P.date >= START)
    beta = {}
    for d, g in pd.concat([P.loc[mo, ["date", "x20"]], M.loc[mo, cols]], axis=1).dropna().groupby("date"):
        if len(g) < 100:
            continue
        X = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]
        beta[d] = np.linalg.lstsq(X, g.x20.to_numpy(float), rcond=None)[0][1:]
    B = pd.DataFrame(beta).T.sort_index()
    out = np.full(len(P), np.nan, np.float32)
    X = M[cols].to_numpy(float)
    for d in P.date.unique():
        usable = B[B.index <= pd.Timestamp(d) - pd.Timedelta(days=35)]
        if len(usable) < 12:
            continue
        b = usable.iloc[-12:].mean().to_numpy()
        rows = np.where((P.date == d).to_numpy())[0]
        out[rows] = (X[rows] @ b).astype(np.float32)
    return out


def r2(P, val, cond) -> float:
    d = pd.DataFrame({"date": P.date, "v": val, **{k: P[f"q_{k}"] for k in CTRL}})[P.mo].dropna()
    y = d.v.to_numpy(float) if cond else (d.groupby("date").v.rank(pct=True) - 0.5).to_numpy()
    X = np.c_[np.ones(len(d)), d[list(CTRL)].to_numpy(float)]
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return round(float(1 - res.var() / y.var()), 3) if y.var() > 0 else np.nan


def market_cells(rng) -> list:
    k = load_bars(LONG_HISTORY, "069500")["close"]
    cells = []
    for L in (20, 60, 120, 200):
        above = k > k.rolling(L).mean()
        for H in (5, 20, 60):
            fwd = (k.shift(-H) / k - 1) * 100
            base = pd.DataFrame({"code": "K", "entry_date": fwd.index, "R": fwd.to_numpy(), "on": above.to_numpy()}).dropna()
            base = base[(base.entry_date >= START) & k.rolling(L).mean().reindex(base.entry_date).notna().to_numpy()]
            a, b = base[base.on.astype(bool)][["code", "entry_date", "R"]], base[~base.on.astype(bool)][["code", "entry_date", "R"]]
            jp, jn = judge_diff(a, b, rng), judge_diff(b, a, rng)
            cells.append({"가족": "H 시장 단위", "측정": f"H KODEX 200 {L}일선 위 − 아래", "기간": H, "조건형": True,
                          "날 수 위 / 아래": [len(a), len(b)], "계수 앞/최근": [jp["앞"], jp["최근"]], "최근 CI": jp["최근 CI"],
                          "최근1/최근2": [jp["최근1"], jp["최근2"]], "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": diff_p(a, b, rng)})
    return cells


def stage2_series(P, flag, mode, ycol, sel) -> pd.Series:
    d = pd.DataFrame({"date": P.date, "r": P[ycol], "f": flag})[sel].dropna()
    allm = d.groupby("date").r.mean()
    port = d[d.f < 0.5] if mode == "빼기" else d[d.f > 0.5]
    g = port.groupby("date").r
    x = (g.mean()[g.size() >= (1 if mode == "빼기" else 10)] - allm).dropna()
    return x


def topflag(P, val, cond, sel) -> np.ndarray:
    v = pd.Series(val, index=P.index).where(sel)
    if cond:
        return v.to_numpy()
    r = v.groupby(P.date).rank(pct=True)
    return np.where(v.isna(), np.nan, (r > 0.9).astype(float))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    wait_hub_window()
    M = measures(P)
    M["tf"] = trend_factor(P, M)
    print("measures ready", M[list(CONT.values()) + list(COND.values())].notna().mean().round(2).to_dict(), flush=True)
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells, store = [], {}
    for fam_d, cond in ((CONT, False), (COND, True)):
        for nm, k in fam_d.items():
            rr = r2(P, M[k], cond)
            for H in HS:
                sel = P.wk if H == 5 else P.mo
                s = fm_series(P, sel, M[k], H, cond)
                if len(s) < 40:
                    continue
                raw = raw_series(P, sel, M[k], H, cond)
                jr = judged(raw, rng)
                cells.append({"가족": nm[0], "측정": nm, "기간": H, "조건형": cond, **judged(s, rng), "_s": s,
                              "통제 R²": rr, "원 스프레드 앞/최근": mm(raw),
                              "원 스프레드 판정(따라가기 / 되돌림, BH 밖)": [jr["따라가기 판정"], jr["되돌림 판정"]],
                              "이미 본 측정": SEEN.get(nm, "사건형으로 본 적 있음" if nm[0] in "DE" else "")})
                store[(nm, H)] = (k, cond)
        wait_hub_window()
    cells += market_cells(rng)
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기(+)" if c_["따라가기 판정"] == "검증됨" else "되돌림(−)" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
        c_["통제 겹침 — 해석 보류"] = bool(c_["살아남음"] and (c_.get("통제 R²") or 0) >= 0.9)
        if "_s" in c_:
            s = c_["_s"]
            cost = 0.25 if c_["조건형"] else 0.5
            dd = 1 if c_["계수 앞/최근"][1] >= 0 else -1
            c_["최근 3년 계수"] = round(float(s[s.index >= RECENT3].mean()), 3)
            c_["비용 뺀 앞/최근(최근 방향, 서술)"] = [round(dd * c_["계수 앞/최근"][0] - cost, 3), round(dd * c_["계수 앞/최근"][1] - cost, 3)]
            ro = c_["원 스프레드 판정(따라가기 / 되돌림, BH 밖)"]
            c_["원 스프레드 검증됨"] = "검증됨" in ro
    surv = [c_ for c_ in cells if c_["살아남음"]]
    print("cells", len(cells), "survive", len(surv), flush=True)
    reg = regime()
    r20q = np.floor(P.groupby("date").r20p.rank(pct=True).mul(5).clip(upper=4.999))
    medadv = P.adv >= P.groupby("date").adv.transform("median")
    for c_ in surv:
        if "_s" not in c_:
            continue
        k, cond = store[(c_["측정"], c_["기간"])]
        H, val, s = c_["기간"], M[k], c_["_s"]
        sel = P.wk if H == 5 else P.mo
        rg = reg.reindex(s.index, method="pad")
        raw = raw_series(P, sel, val, H, cond)
        c_["원 스프레드 최근 3년"] = round(float(raw[raw.index >= RECENT3].mean()), 3)
        c_["이중 정렬(20일 수익 5분위) 앞/최근"] = mm(raw_series(P, sel, val, H, cond, by=r20q))
        c_["장세별 계수 앞/최근"] = {g: mm(s[rg == g]) for g in ("상승장", "횡보·전환", "하락장")}
        c_["거래대금 상 · 하 절반 원 앞/최근"] = [mm(raw_series(P, sel & medadv, val, H, cond)), mm(raw_series(P, sel & ~medadv, val, H, cond))]
        c_["바스켓 안 원 앞/최근"] = mm(raw_series(P, sel & P.basket, val, H, cond))
        c_["경로 원 앞/최근(월)"] = {f"{h}일": mm(raw_series(P, P.mo, val, h, cond)) for h in (1, 5, 20, 60, 120, 250)}
    # 2단계
    cand = sorted([c_ for c_ in surv if "_s" in c_ and c_["기간"] >= 60 and not c_["통제 겹침 — 해석 보류"]], key=lambda z: z["q"])
    picks, seen_m = [], set()
    for c_ in cand:
        if c_["측정"] in seen_m:
            continue
        picks.append(c_)
        seen_m.add(c_["측정"])
        if len(picks) == 3:
            break
    stage2 = []
    mo = P.mo & (P.date >= START)
    for c_ in picks:
        k, cond = store[(c_["측정"], c_["기간"])]
        mode = "빼기" if c_["방향"].startswith("되돌림") else "사기"
        fl = topflag(P, M[k], cond, pd.Series(True, index=P.index))
        x = stage2_series(P, fl, mode, "ret20", mo)
        vb.BLOCK = 63
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), np.random.default_rng(7))
        flb = topflag(P, M[k], cond, P.basket)
        xb = stage2_series(P, flb, mode, "ret20", mo & P.basket)
        jb = judge(pd.DataFrame({"code": "X", "entry_date": xb.index, "R": xb.to_numpy(float)}), np.random.default_rng(8))
        hold = {}
        for Hh in (60, 250):
            xh = stage2_series(P, fl, mode, f"x{Hh}", mo)
            hold[f"{Hh}일 보유 차이 앞/최근 · 최근 3년 · 이긴 달"] = mm(xh) + [round(float(xh[xh.index >= RECENT3].mean()), 3), round(float((xh > 0).mean()), 3)]
        d = pd.DataFrame({"date": P.date, "f": fl})[mo].dropna()
        stage2.append({"칸": f"{c_['측정']} · {c_['기간']}일 → {('상위 10%' if not cond else '해당 종목')} {mode}", "방식": mode,
                       "매달 해당 비율": round(float(d.groupby("date").f.mean().mean()), 3),
                       "모집단 대비 월 차이 앞/최근": mm(x), "최근 3년": round(float(x[x.index >= RECENT3].mean()), 3), "이긴 달": round(float((x > 0).mean()), 3),
                       "판정 세부": {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근")},
                       "판정": j["판정"], "p": boot_p(x, np.random.default_rng(9)),
                       "바스켓 안(바스켓 안 순위)": {"차이 앞/최근": mm(xb), "이긴 달": round(float((xb > 0).mean()), 3), "판정": jb["판정"], "최근 CI": jb.get("최근 CI")},
                       **hold})
    for c2, q in zip(stage2, bh([z["p"] for z in stage2])):
        c2["q"] = q
    for c_ in cells:
        c_.pop("_s", None)
    t = pd.DataFrame(cells)
    out = results_dir()
    t.to_csv(out / "ma_scan_cells.csv", index=False, encoding="utf-8-sig")
    sv = pd.DataFrame(surv) if surv else pd.DataFrame(columns=["측정", "방향", "가족"])
    summ = {"칸 수": len(cells), "가족별 칸": t.groupby("가족").size().to_dict(), "살아남은 칸": len(surv),
            "통제 겹침 보류": int(sum(c_["통제 겹침 — 해석 보류"] for c_ in surv)),
            "측정 · 방향별 살아남음": {f"{a} · {b}": int(n) for (a, b), n in sv.groupby(["측정", "방향"]).size().items()},
            "원 스프레드만 검증됨(통제 후 아님) 칸 수": int(sum(1 for c_ in cells if c_.get("원 스프레드 검증됨") and not c_["살아남음"]))}
    (out / "ma_scan.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv, "2단계": stage2}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    print(json.dumps(stage2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
