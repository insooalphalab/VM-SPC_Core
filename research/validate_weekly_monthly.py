"""9.342 주봉 · 월봉 지표 넓은 탐색(207칸 한 가족 BH) + 시장 단위 + 2단계 보유 쓸모 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_weekly_monthly.py   → results/weekly_monthly.json · weekly_monthly_cells.csv
                                                  (중간 results/weekly_monthly_parts/measures.pkl)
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
from validate_flow_scan2 import CTRL, PARTS as PARTS2, judged, raw_series
from validate_hub_themes2 import bh
from validate_indicator_scan import stock_indicators
from validate_ma_scan import stage2_series, topflag
from validate_pension_why import fm
from validate_trendlines import diff_p

vb.BLOCK = 63
PARTS = results_dir() / "weekly_monthly_parts"
START, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2015-12-31")
RECENT3 = pd.Timestamp("2023-10-01")
HS = (20, 60, 120)
BASE = [f"q_{k}" for k in CTRL] + ["q_r250"]
COMMON = {"rsi": "RSI(14)", "stoch": "스토캐스틱 %K", "macdh": "MACD 히스토그램 ÷ 종가", "bbp": "볼린저 %b(20)", "adx": "ADX(14)",
          "dmi": "+DI − −DI", "ichi": "일목 구름 위치", "donch": "돈치안 20봉 위치", "bull": "엘더 불 파워"}


def resample(b: pd.DataFrame, rule: str) -> pd.DataFrame:
    per = b.index.to_period(rule)
    g = b.groupby(per)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(), "volume": g.volume.sum()})
    out.index = pd.DatetimeIndex(g.apply(lambda z: z.index[-1]).to_numpy())
    return out


def within(ev: pd.Series, n=2) -> pd.Series:
    return ev.astype(float).rolling(n, min_periods=1).max()


def bar_measures(x: pd.DataFrame, kind: str) -> dict:
    """kind 'W' 또는 'M' — 봉 단위 측정 (이름 → (시리즈, 조건형))."""
    o, h, l, c, v = (x[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    ind = stock_indicators(x)
    out = {f"{kind} {nm}": (ind[k], False) for k, nm in COMMON.items()}
    ma = lambda n: c.rolling(n).mean()
    up = c > o
    sg = np.sign(c - o)
    streak = sg.groupby((sg != sg.shift()).cumsum()).cumcount().add(1) * sg
    rng_ = (h - l).replace(0, np.nan)
    uw, lw = (h - np.maximum(o, c)) / rng_, (np.minimum(o, c) - l) / rng_
    po, pc_ = o.shift(1), c.shift(1)
    eng_b = (c > o) & (pc_ < po) & (c >= po) & (o <= pc_)
    eng_s = (c < o) & (pc_ > po) & (c <= po) & (o >= pc_)
    hac = (o + h + l + c) / 4
    hao = hac.copy()
    for i in range(1, len(hao)):
        hao.iloc[i] = (hao.iloc[i - 1] + hac.iloc[i - 1]) / 2 if i > 1 else (o.iloc[0] + c.iloc[0]) / 2
    hag = hac > hao
    ha_up, ha_dn = hag & ~hag.shift(1, fill_value=False), ~hag & hag.shift(1, fill_value=False)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    gold, dead = (macd > sig) & (macd.shift(1) <= sig.shift(1)), (macd < sig) & (macd.shift(1) >= sig.shift(1))
    rsi = ind["rsi"]
    rsi70dn, rsi30up = (rsi < 70) & (rsi.shift(1) >= 70), (rsi > 30) & (rsi.shift(1) <= 30)
    ok = c.shift(30).notna()
    if kind == "W":
        volr = v / v.rolling(52).mean()
        m10, m20, m40 = ma(10), ma(20), ma(40)
        out.update({"W 10주선 이격": (c / m10 - 1, False), "W 20주선 이격": (c / m20 - 1, False), "W 40주선 이격": (c / m40 - 1, False),
                    "W 10주선 기울기": (m10 / m10.shift(4) - 1, False), "W 40주선 기울기": (m40 / m40.shift(4) - 1, False),
                    "W 연속 양봉(+) · 음봉(−) 주 수": (streak, False), "W 윗꼬리 비율": (uw, False), "W 아랫꼬리 비율": (lw, False),
                    "W 거래량 ÷ 52주 평균": (volr, False)})
        okm = m40.notna()
        cond = {"W 정배열(종가 > 10 > 20 > 40주선)": ((c > m10) & (m10 > m20) & (m20 > m40)).where(okm),
                "W 상승 장악형": eng_b.where(ok), "W 하락 장악형": eng_s.where(ok), "W 하이킨아시 음 → 양": ha_up.where(ok), "W 하이킨아시 양 → 음": ha_dn.where(ok),
                "W 거래량 2배 ∧ 양봉": ((volr >= 2) & up).where(volr.notna()), "W 거래량 2배 ∧ 음봉": ((volr >= 2) & ~up).where(volr.notna()),
                "W 52주 신고가 돌파": (c > h.shift(1).rolling(52).max()).where(c.shift(52).notna()),
                "W 52주 신저가 이탈": (c < l.shift(1).rolling(52).min()).where(c.shift(52).notna()),
                "W RSI 70 하향 이탈(2봉 안)": within(rsi70dn).where(ok), "W RSI 30 상향 돌파(2봉 안)": within(rsi30up).where(ok),
                "W 40주선 이탈(2봉 안)": within((c < m40) & (c.shift(1) >= m40.shift(1))).where(okm),
                "W 40주선 회복(2봉 안)": within((c > m40) & (c.shift(1) <= m40.shift(1))).where(okm),
                "W MACD 골든(2봉 안)": within(gold).where(ok), "W MACD 데드(2봉 안)": within(dead).where(ok),
                "W MACD 0선 위로(2봉 안)": within((macd > 0) & (macd.shift(1) <= 0)).where(ok), "W MACD 0선 아래로(2봉 안)": within((macd < 0) & (macd.shift(1) >= 0)).where(ok)}
    else:
        volr = v / v.rolling(12).mean()
        m10, m12 = ma(10), ma(12)
        out.update({"M 10개월선 이격": (c / m10 - 1, False), "M 12개월선 이격": (c / m12 - 1, False), "M 10개월선 기울기": (m10 / m10.shift(3) - 1, False),
                    "M 연속 양봉(+) · 음봉(−) 달 수": (streak, False), "M 윗꼬리 비율": (uw, False), "M 아랫꼬리 비율": (lw, False),
                    "M 거래량 ÷ 12개월 평균": (volr, False)})
        okm = m10.notna()
        cond = {"M Faber(종가 > 10개월선)": (c > m10).where(okm), "M 상승 장악형": eng_b.where(ok), "M 하락 장악형": eng_s.where(ok),
                "M 하이킨아시 음 → 양": ha_up.where(ok), "M 하이킨아시 양 → 음": ha_dn.where(ok),
                "M 거래량 2배 ∧ 양봉": ((volr >= 2) & up).where(volr.notna()), "M 거래량 2배 ∧ 음봉": ((volr >= 2) & ~up).where(volr.notna()),
                "M MACD 골든(2봉 안)": within(gold).where(ok), "M MACD 데드(2봉 안)": within(dead).where(ok),
                "M 10개월선 이탈(2봉 안)": within((c < m10) & (c.shift(1) >= m10.shift(1))).where(okm),
                "M 10개월선 회복(2봉 안)": within((c > m10) & (c.shift(1) <= m10.shift(1))).where(okm),
                "M RSI 70 하향 이탈(2봉 안)": within(rsi70dn).where(ok), "M RSI 30 상향 돌파(2봉 안)": within(rsi30up).where(ok)}
    out.update({k: (s.astype(float), True) for k, s in cond.items()})
    return out


def measures(P: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    f = PARTS / "measures.pkl"
    if f.exists():
        return pd.read_pickle(f), json.loads((PARTS / "cond.json").read_text(encoding="utf-8"))
    cols, cond = {}, {}
    r250 = np.full(len(P), np.nan, np.float32)
    for i, (code, g) in enumerate(P.groupby("code", observed=True)):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)[["open", "high", "low", "close", "volume"]]
        idx, dts = g.index.to_numpy(), pd.DatetimeIndex(g.date)
        r250[idx] = (b.close / b.close.shift(250) - 1).reindex(dts).to_numpy(np.float32)
        for kind, rule, rowmask in (("W", "W-FRI", g.wk.to_numpy()), ("M", "M", g.mo.to_numpy())):
            x = resample(b, rule)
            for nm, (s, cnd) in bar_measures(x, kind).items():
                if nm not in cols:
                    cols[nm], cond[nm] = np.full(len(P), np.nan, np.float32), cnd
                vals = s.replace([np.inf, -np.inf], np.nan).reindex(dts).to_numpy(np.float32)
                vals[~rowmask] = np.nan
                cols[nm][idx] = vals
        if i % 200 == 0:
            print("measures", i, flush=True)
    M = pd.DataFrame(cols, index=P.index)
    M["_r250"] = r250
    PARTS.mkdir(parents=True, exist_ok=True)
    M.to_pickle(f)
    (PARTS / "cond.json").write_text(json.dumps(cond, ensure_ascii=False), encoding="utf-8")
    return M, cond


def r2c(P, val, cond, sel) -> float:
    d = pd.DataFrame({"date": P.date, "v": val, **{k: P[k] for k in BASE}})[sel].dropna()
    y = d.v.to_numpy(float) if cond else (d.groupby("date").v.rank(pct=True) - 0.5).to_numpy()
    X = np.c_[np.ones(len(d)), d[BASE].to_numpy(float)]
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return round(float(1 - res.var() / y.var()), 3) if y.var() > 0 else np.nan


def market_cells(rng) -> list:
    b = m.clean(load_bars(LONG_HISTORY, "069500"))[["open", "high", "low", "close", "volume"]]
    w, mo_ = resample(b, "W-FRI"), resample(b, "M")
    iw, im = stock_indicators(w), stock_indicators(mo_)
    ms = mo_.index
    flags = {"Faber(KODEX 종가 > 10개월선)": mo_.close > mo_.close.rolling(10).mean(),
             "KODEX 40주선 위": (w.close > w.close.rolling(40).mean()).reindex(ms, method="ffill"),
             "KODEX 월 MACD 히스토그램 양": im["macdh"] > 0, "KODEX 주 RSI > 70": (iw["rsi"] > 70).reindex(ms, method="ffill"),
             "KODEX 월 RSI > 70": im["rsi"] > 70}
    c = b.close
    cells = []
    for nm, fl in flags.items():
        for H in (21, 63, 126):
            pos = c.index.get_indexer(ms)
            fwd = pd.Series([(c.iloc[p + H] / c.iloc[p] - 1) * 100 if p >= 0 and p + H < len(c) else np.nan for p in pos], index=ms)
            z = pd.DataFrame({"f": fl.reindex(ms).astype(float), "y": fwd}).dropna()
            old = z[z.index <= OLD1]
            z = z[z.index >= START]
            A = pd.DataFrame({"code": "K", "entry_date": z.index[z.f > 0.5], "R": z.y[z.f > 0.5].to_numpy()})
            B = pd.DataFrame({"code": "K", "entry_date": z.index[z.f <= 0.5], "R": z.y[z.f <= 0.5].to_numpy()})
            if min(len(A), len(B)) < 10:
                cells.append({"가족": "시장", "측정": nm, "기간": H, "판정": "표본 부족", "p": None})
                continue
            vb.BLOCK = H
            jp, jn = judge_diff(A, B, rng), judge_diff(B, A, rng)
            cells.append({"가족": "시장", "측정": nm, "기간": H, "조건형": True, "해당 달 수": [len(A), len(B)], "계수 앞/최근": [jp["앞"], jp["최근"]],
                          "최근 CI": jp["최근 CI"], "최근1/최근2": [jp["최근1"], jp["최근2"]], "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"],
                          "p": diff_p(A, B, rng), "2006 – 2015 차이(서술)": round(float(old.y[old.f > 0.5].mean() - old.y[old.f <= 0.5].mean()), 3) if len(old) else None})
    vb.BLOCK = 63
    return cells


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    wait_hub_window()
    M, cond = measures(P)
    P["q_r250"] = (pd.Series(M["_r250"].to_numpy(), index=P.index).groupby(P.date).rank(pct=True) - 0.5).astype(np.float32)
    print("measures ready", len(cond), flush=True)
    mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
    cells = []
    for nm, cnd in cond.items():
        sel = (P.wk if nm.startswith("W") else P.mo) & (P.date >= START)
        rr = r2c(P, M[nm], cnd, sel)
        for H in HS:
            s = fm(P, sel, M[nm], H, cnd, BASE)
            if len(s) < 40:
                cells.append({"가족": nm[0], "측정": nm, "기간": H, "판정": "표본 부족", "p": None})
                continue
            raw = raw_series(P, sel, M[nm], H, cnd)
            jr = judged(raw, rng) if len(raw) >= 40 else {"따라가기 판정": "표본 부족", "되돌림 판정": "표본 부족"}
            cells.append({"가족": nm[0], "측정": nm, "기간": H, "조건형": cnd, **judged(s, rng), "통제 R²": rr, "_s": s,
                          "원 스프레드 앞/최근": mm(raw), "원 판정(따라가기 / 되돌림)": [jr["따라가기 판정"], jr["되돌림 판정"]]})
        wait_hub_window()
    cells += market_cells(rng)
    fam = [c_ for c_ in cells if c_.get("p") is not None]
    for c_, q in zip(fam, bh([c_["p"] for c_ in fam])):
        c_["q"] = q
    for c_ in cells:
        c_["방향"] = "따라가기(+)" if c_.get("따라가기 판정") == "검증됨" else "되돌림(−)" if c_.get("되돌림 판정") == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and c_.get("q") is not None and c_["q"] <= 0.10)
        c_["통제 겹침 — 해석 보류"] = bool(c_["살아남음"] and (c_.get("통제 R²") or 0) >= 0.9)
    surv = [c_ for c_ in cells if c_["살아남음"]]
    print("cells", len(cells), "survive", len(surv), flush=True)
    # 서술(살아남은 칸)
    reg = regime()
    import pickle
    daily = pd.read_pickle(results_dir() / "indicator_scan_parts" / "indicators.pkl")
    d250 = pd.read_pickle(results_dir() / "ma_scan_parts" / "measures.pkl")["d250"]
    for c_ in surv:
        if "_s" not in c_:
            continue
        nm, H, s = c_["측정"], c_["기간"], c_["_s"]
        sel = (P.wk if nm.startswith("W") else P.mo) & (P.date >= START)
        rg = reg.reindex(s.index, method="pad")
        c_["장세별 계수 앞/최근"] = {g: mm(s[rg == g]) for g in ("상승장", "횡보·전환", "하락장")}
        c_["바스켓 안 원 앞/최근"] = mm(raw_series(P, sel & P.basket, M[nm], H, cond[nm]))
        c_["최근 3년 계수"] = round(float(s[s.index >= RECENT3].mean()), 3)
        z = pd.DataFrame({"date": P.date, "v": M[nm], "rsi": daily["rsi"], "d250": d250, "r250": M["_r250"]})[sel].dropna()
        rk = lambda col: z.groupby("date")[col].rank(pct=True)
        c_["일봉 겹침(같은 날 순위 상관): 일 RSI · 250일 이격 · 12개월 수익"] = [round(float(rk("v").corr(rk(k))), 3) for k in ("rsi", "d250", "r250")]
    # 2단계
    cand = []
    for c_ in surv:
        if "_s" in c_ and c_["기간"] >= 60 and not c_["통제 겹침 — 해석 보류"]:
            cost = 0.25 if c_["조건형"] else 0.5
            cand.append((abs(c_["계수 앞/최근"][1]) - cost, c_))
    picks, seen = [], set()
    for eff, c_ in sorted(cand, key=lambda z: -z[0]):
        if eff <= 0 or c_["측정"] in seen:
            continue
        picks.append(c_)
        seen.add(c_["측정"])
        if len(picks) == 3:
            break
    mo = P.mo & (P.date >= START)
    stage2 = []
    for c_ in picks:
        nm = c_["측정"]
        mode = "빼기" if c_["방향"].startswith("되돌림") else "사기"
        val = M[nm] if nm.startswith("M") else pd.Series(np.nan, index=P.index)
        if nm.startswith("W"):                                   # 주 지표 → 그 달 마지막 주 값을 월 행에
            wk = pd.DataFrame({"code": P.code, "date": P.date, "v": M[nm]})[P.wk].dropna()
            last = wk.sort_values("date").groupby(["code", wk.date.dt.to_period("M")], observed=True).v.last()
            key = list(zip(P.code[mo], P.date[mo].dt.to_period("M")))
            val = pd.Series(np.nan, index=P.index)
            val[mo] = [last.get(k, np.nan) for k in key]
        fl = topflag(P, val, cond[nm], pd.Series(True, index=P.index))
        x = stage2_series(P, fl, mode, "ret20", mo)
        j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": x.to_numpy(float)}), np.random.default_rng(7))
        flb = topflag(P, val, cond[nm], P.basket)
        xb = stage2_series(P, flb, mode, "ret20", mo & P.basket)
        hold = {}
        for Hh in (60, 250):
            xh = stage2_series(P, fl, mode, f"x{Hh}", mo)
            hold[f"{Hh}일 보유 차이 앞/최근 · 최근 3년 · 이긴 달"] = mm(xh) + [round(float(xh[xh.index >= RECENT3].mean()), 3), round(float((xh > 0).mean()), 3)]
        d_ = pd.DataFrame({"date": P.date, "f": fl})[mo].dropna()
        stage2.append({"칸": f"{nm} · {c_['기간']}일 → {('상위 10%' if not cond[nm] else '해당 종목')} {mode}", "매달 해당 비율": round(float(d_.groupby("date").f.mean().mean()), 3),
                       "모집단 대비 월 차이 앞/최근": mm(x), "최근 3년": round(float(x[x.index >= RECENT3].mean()), 3), "이긴 달": round(float((x > 0).mean()), 3),
                       "판정 세부": {kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근")}, "판정": j["판정"],
                       "p": boot_p(x, np.random.default_rng(9)), "바스켓 안 앞/최근": mm(xb) if len(xb) else None, **hold})
    for c2, q in zip(stage2, bh([z["p"] for z in stage2])):
        c2["q"] = q
    for c_ in cells:
        c_.pop("_s", None)
    out = results_dir()
    t = pd.DataFrame(cells)
    t.to_csv(out / "weekly_monthly_cells.csv", index=False, encoding="utf-8-sig")
    sv = pd.DataFrame(surv) if surv else pd.DataFrame(columns=["측정", "방향", "가족"])
    summ = {"칸 수": len(cells), "p 있는 칸": len(fam), "살아남은 칸": len(surv), "주 · 월 · 시장": sv.groupby("가족").size().to_dict(),
            "통제 겹침 보류": int(sum(c_["통제 겹침 — 해석 보류"] for c_ in surv)), "측정 · 방향별": {f"{a} · {b}": int(n) for (a, b), n in sv.groupby(["측정", "방향"]).size().items()},
            "우연 기대": round(len(fam) * 0.05, 1)}
    (out / "weekly_monthly.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv, "시장 칸": [c_ for c_ in cells if c_.get("가족") == "시장"], "2단계": stage2},
                                                         ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    print(json.dumps(stage2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
