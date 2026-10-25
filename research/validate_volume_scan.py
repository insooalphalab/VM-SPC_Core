"""9.328 거래량 전수 탐색(측정 27 × 기간 4 + 시장 단위 6 = 114칸 한 가족 BH) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_volume_scan.py   → results/volume_scan.json · volume_scan_cells.csv
                                               (중간 results/volume_scan_parts/ — 측정 계산을 저장해 두고 다시 실행하면 이어서)

9.321(validate_flow_scan2.py)의 base · 통제(fm_series) · 판정(judged) · 원 스프레드(raw_series)를 그대로 쓴다.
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
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_flow_scan import wait_hub_window
from validate_flow_scan2 import PARTS as PARTS2, fm_series, judged, raw_series
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

vb.BLOCK = 63
PARTS = results_dir() / "volume_scan_parts"
HS = (5, 20, 60, 120)
RECENT3 = pd.Timestamp("2023-10-01")
START = pd.Timestamp("2016-01-01")
CONT = {"① 비정상 거래량(그날 ÷ 직전 20일)": "ab1", "② 5일 ÷ 60일 평균": "v5_60", "③ 20일 ÷ 250일 평균": "v20_250",
        "④ 20일 거래대금 60일 변화율": "tv_chg60", "⑤ 2배 이상 날 수(20일)": "n2x", "⑥ 거래량 변동계수 60일": "cv60",
        "⑦ Amihud 20일": "ami20", "⑦ Amihud 60일": "ami60", "⑨ 범위당 거래대금 20일": "rngv",
        "⑩ OBV 20일 변화 ÷ 거래량 합": "obv", "⑪ 상승일 ÷ 하락일 거래량 20일": "ud20", "⑪ 상승일 ÷ 하락일 거래량 60일": "ud60",
        "⑫ 수익 · 거래량 변화 20일 상관": "corr", "⑬ 종가 ÷ 20일 VWAP − 1": "vwap", "⑭ CMF 20일": "cmf", "⑮ 매물대(현재가 위 0 – 20%) 비중": "overhang",
        "⑱ 20일 평균 거래량 20일 변화율": "v20_chg", "⑲ 업종 안 거래대금 순위 20일 변화": "indrank"}
COND = {"⑧ 거래량 가뭄(자기 250일 하위 10%)": "drought",
        "⑯ 비정상 상위 10% ∧ 그날 상승": "q_hu", "⑯ 비정상 상위 10% ∧ 그날 하락 · 보합": "q_hd",
        "⑯ 비정상 하위 10% ∧ 그날 상승": "q_lu", "⑯ 비정상 하위 10% ∧ 그날 하락 · 보합": "q_ld",
        "⑰ 250일 신고가 ∧ 2배 이상": "nh_hi", "⑰ 250일 신고가 ∧ 1배 미만": "nh_lo", "⑰ 250일 신저가 ∧ 2배 이상": "nl_hi", "⑰ 250일 신저가 ∧ 1배 미만": "nl_lo"}
SEEN = {"⑦ Amihud 20일": "횡단면 9.235 · 9.299", "⑦ Amihud 60일": "횡단면 9.235 · 9.299"}
EVENT_SEEN = ("①", "⑤", "⑧", "⑮", "⑭", "⑯", "⑰")


def stock_series(code: str) -> pd.DataFrame | None:
    b = load_bars(LONG_HISTORY, code)
    if b is None or len(b) < 300:
        return None
    b = m.clean(b)[["open", "high", "low", "close", "volume"]]
    pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
    pg.index = pd.to_datetime(pg.date)
    x = b.join(pg[["value"]], how="inner")
    x = x[~x.index.duplicated()]
    return x if len(x) >= 300 else None


def measures(P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, fp = PARTS / "measures.pkl", PARTS / "tv20_panel.pkl"
    if f.exists():
        return pd.read_pickle(f), pd.read_pickle(fp)
    keys = list(CONT.values()) + ["ret1", "nh", "nl"]
    out = {k: np.full(len(P), np.nan, np.float32) for k in keys if k != "indrank"}
    panel = {}
    for i, (code, g) in enumerate(P.groupby("code", observed=True)):
        x = stock_series(code)
        if x is None:
            continue
        o, h, l, c, v = (x[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
        tv = x.value.where(x.value > 0, c * v).astype(float)
        r = c.pct_change()
        a20 = v.shift(1).rolling(20).mean()
        ab1 = v / a20.where(a20 > 0)
        v20 = v.rolling(20).mean()
        tv20 = tv.rolling(20).mean()
        panel[code] = tv20
        ami = (r.abs() / tv.where(tv > 0)) * 1e9
        rng_ = (h - l) / c
        upv, dnv = (v * (r > 0)), (v * (r < 0))
        tp = (h + l + c) / 3
        mfm = (((c - l) - (h - c)) / (h - l)).where(h > l, 0.0)
        s = {"ab1": ab1, "v5_60": v.rolling(5).mean() / v.rolling(60).mean(), "v20_250": v20 / v.rolling(250).mean(),
             "tv_chg60": tv20 / tv20.shift(60) - 1, "n2x": (ab1 >= 2).astype(float).rolling(20).sum().where(ab1.notna()),
             "cv60": v.rolling(60).std() / v.rolling(60).mean(), "ami20": ami.rolling(20).mean(), "ami60": ami.rolling(60).mean(),
             "rngv": (tv / rng_.where(h > l)).rolling(20, min_periods=15).median(),
             "obv": (np.sign(r) * v).rolling(20).sum() / v.rolling(20).sum(),
             "ud20": np.log((upv.rolling(20).sum() + 1) / (dnv.rolling(20).sum() + 1)),
             "ud60": np.log((upv.rolling(60).sum() + 1) / (dnv.rolling(60).sum() + 1)),
             "corr": r.rolling(20).corr(np.log(v).diff()),
             "vwap": c / ((tp * v).rolling(20).sum() / v.rolling(20).sum()) - 1,
             "cmf": (mfm * v).rolling(20).sum() / v.rolling(20).sum(), "v20_chg": v20 / v20.shift(20) - 1,
             "ret1": r, "nh": (c >= c.rolling(250).max()).astype(float).where(c.shift(249).notna()),
             "nl": (c <= c.rolling(250).min()).astype(float).where(c.shift(249).notna()),
             "drought": (v20.rolling(250).rank(pct=True) <= 0.1).astype(float).where(v20.shift(249).notna())}
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        for k, ser in s.items():
            if k not in out:
                out[k] = np.full(len(P), np.nan, np.float32)
            out[k][idx] = ser.replace([np.inf, -np.inf], np.nan).reindex(dts).to_numpy(np.float32)
        pos = x.index.get_indexer(dts)
        cv, vv = c.to_numpy(), v.to_numpy()
        oh = np.full(len(pos), np.nan)
        for j, p in enumerate(pos):
            if p < 250:
                continue
            wc, wv = cv[p - 250:p], vv[p - 250:p]
            tot = wv.sum()
            if tot > 0:
                oh[j] = wv[(wc > cv[p]) & (wc <= 1.2 * cv[p])].sum() / tot
        out["overhang"][idx] = oh.astype(np.float32)
        if i % 200 == 0:
            print("measures", i, flush=True)
    M = pd.DataFrame(out, index=P.index)
    T = pd.DataFrame(panel).sort_index()
    PARTS.mkdir(parents=True, exist_ok=True)
    M.to_pickle(f)
    T.to_pickle(fp)
    return M, T


def industry_rank(P: pd.DataFrame, T: pd.DataFrame) -> np.ndarray:
    ind = P.drop_duplicates("code").set_index("code").ind.astype(str)
    R = pd.DataFrame(np.nan, index=T.index, columns=T.columns)
    for g, codes in ind.groupby(ind).groups.items():
        cols = [c for c in codes if c in T.columns]
        if g.endswith(":0000") or len(cols) < 5:
            continue
        sub = T[cols]
        rk = sub.rank(axis=1, pct=True).where(sub.notna().sum(1) >= 5, axis=0)
        R[cols] = rk
    D = R - R.shift(20)
    out = np.full(len(P), np.nan, np.float32)
    for code, g in P.groupby("code", observed=True):
        if code in D.columns:
            out[g.index.to_numpy()] = D[code].reindex(pd.DatetimeIndex(g.date)).to_numpy(np.float32)
    return out


def conditions(P: pd.DataFrame, M: pd.DataFrame) -> None:
    pct = M.ab1.groupby(P.date).rank(pct=True)
    ok = M.ab1.notna() & M.ret1.notna()
    up = M.ret1 > 0
    for k, f in (("q_hu", (pct > 0.9) & up), ("q_hd", (pct > 0.9) & ~up), ("q_lu", (pct <= 0.1) & up), ("q_ld", (pct <= 0.1) & ~up)):
        M[k] = f.astype(np.float32).where(ok)
    okh = ok & M.nh.notna()
    for k, base, f in (("nh_hi", "nh", M.ab1 >= 2), ("nh_lo", "nh", M.ab1 < 1), ("nl_hi", "nl", M.ab1 >= 2), ("nl_lo", "nl", M.ab1 < 1)):
        M[k] = ((M[base] > 0.5) & f).astype(np.float32).where(okh)


def market_cells(T: pd.DataFrame, rng) -> list:
    tot = T.sum(axis=1, min_count=100)
    ratio = tot.rolling(20).mean() / tot.rolling(250).mean()
    pr = ratio.rolling(250).apply(lambda w: (w[-1] >= w).mean(), raw=True)
    k = load_bars(LONG_HISTORY, "069500")["close"]
    cells = []
    for lab, sig in (("상위 20%", pr >= 0.8), ("하위 20%", pr <= 0.2)):
        for H in (5, 20, 60):
            fwd = (k.shift(-H) / k - 1) * 100
            base = pd.DataFrame({"code": "K", "entry_date": fwd.index, "R": fwd.to_numpy()}).dropna()
            base = base[base.entry_date >= START]
            on = sig.reindex(base.entry_date).fillna(False).to_numpy()
            a, b = base[on], base[~on]
            jp, jn = judge_diff(a, b, rng), judge_diff(b, a, rng)
            cells.append({"가족": "E 시장 단위", "측정": f"E 시장 거래대금 20일 ÷ 250일 {lab}", "기간": H, "조건형": True,
                          "날 수 앞/최근": [int((a.entry_date < m.SPLIT).sum()), int((a.entry_date >= m.SPLIT).sum())],
                          "계수 앞/최근": [jp["앞"], jp["최근"]], "최근 CI": jp["최근 CI"], "최근1/최근2": [jp["최근1"], jp["최근2"]],
                          "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"], "p": diff_p(a, b, rng)})
    return cells


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = pd.read_pickle(PARTS2 / "base.pkl")
    wait_hub_window()
    M, T = measures(P)
    M["indrank"] = industry_rank(P, T)
    conditions(P, M)
    print("measures ready", M.notna().mean().round(2).to_dict(), flush=True)
    cells, store = [], {}
    for fam_d, cond in ((CONT, False), (COND, True)):
        for nm, k in fam_d.items():
            for H in HS:
                sel = P.wk if H == 5 else P.mo
                s = fm_series(P, sel, M[k], H, cond)
                if len(s) < 40:
                    continue
                fam = "ABCD"[["①②③④⑤", "⑥⑦⑧⑨", "⑩⑪⑫⑬⑭⑮⑯⑰", "⑱⑲"].index(next(z for z in ["①②③④⑤", "⑥⑦⑧⑨", "⑩⑪⑫⑬⑭⑮⑯⑰", "⑱⑲"] if nm[0] in z))]
                cells.append({"가족": fam, "측정": nm, "기간": H, "조건형": cond, **judged(s, rng), "_s": s,
                              "이미 본 측정": SEEN.get(nm, "사건형으로 본 적 있음" if nm[0] in EVENT_SEEN else "")})
                store[(nm, H)] = (k, cond)
        wait_hub_window()
    cells += market_cells(T, rng)
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기(+)" if c_["따라가기 판정"] == "검증됨" else "되돌림(−)" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
        if "_s" in c_:
            s = c_["_s"]
            cost = 0.25 if c_["조건형"] else 0.5
            d = 1 if c_["계수 앞/최근"][1] >= 0 else -1
            c_["최근 3년 계수"] = round(float(s[s.index >= RECENT3].mean()), 3)
            c_["비용 뺀 앞/최근(최근 방향, 서술)"] = [round(d * c_["계수 앞/최근"][0] - cost, 3), round(d * c_["계수 앞/최근"][1] - cost, 3)]
    surv = [c_ for c_ in cells if c_["살아남음"]]
    print("cells", len(cells), "survive", len(surv), flush=True)
    reg = regime()
    r20q = np.floor(P.groupby("date").r20p.rank(pct=True).mul(5).clip(upper=4.999))
    medadv = P.adv >= P.groupby("date").adv.transform("median")
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    for c_ in surv:
        if "_s" not in c_:
            continue
        k, cond = store[(c_["측정"], c_["기간"])]
        H, val, s = c_["기간"], M[k], c_["_s"]
        sel = P.wk if H == 5 else P.mo
        raw = raw_series(P, sel, val, H, cond)
        rg = reg.reindex(s.index, method="pad")
        c_["원 스프레드 앞/최근"] = mm(raw)
        c_["원 스프레드 최근 3년"] = round(float(raw[raw.index >= RECENT3].mean()), 3)
        c_["이중 정렬(20일 수익 5분위) 앞/최근"] = mm(raw_series(P, sel, val, H, cond, by=r20q))
        c_["장세별 계수 앞/최근"] = {g: mm(s[rg == g]) for g in ("상승장", "횡보·전환", "하락장")}
        c_["거래대금 상 · 하 절반 원 앞/최근"] = [mm(raw_series(P, sel & medadv, val, H, cond)), mm(raw_series(P, sel & ~medadv, val, H, cond))]
        c_["바스켓 안 원 앞/최근"] = mm(raw_series(P, sel & P.basket, val, H, cond))
        c_["경로 원 앞/최근(월)"] = {f"{h}일": mm(raw_series(P, P.mo, val, h, cond)) for h in (1, 5, 20, 60, 120)}
    for c_ in cells:
        c_.pop("_s", None)
    t = pd.DataFrame(cells)
    out = results_dir()
    t.to_csv(out / "volume_scan_cells.csv", index=False, encoding="utf-8-sig")
    sv = pd.DataFrame(surv) if surv else pd.DataFrame(columns=["측정", "방향", "가족"])
    summ = {"칸 수": len(cells), "가족별 칸": t.groupby("가족").size().to_dict(), "살아남은 칸": len(surv),
            "가족별 살아남음": sv.groupby("가족").size().to_dict(),
            "측정 · 방향별 살아남음": {f"{a} · {b}": int(n) for (a, b), n in sv.groupby(["측정", "방향"]).size().items()}}
    (out / "volume_scan.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
