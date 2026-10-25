"""9.355 실전 기록 — 월말 세 목록(① 걷는 앞 합성 W_C 하위 1/5 · ② 9.325 합집합 피하기 · ③ 9.332 칸)과 그 뒤 20 · 60거래일 초과수익.
2026-10-21 사용자 결정 "기록만 하자" — 리포트 반영 없음. 2027-10에 같은 달 짝 비교(① vs ②, ③은 허브 track_retail_mom과 같은 정의).

  python research/track_stock_combo.py --date 2026-10-30   # 그 월말(국내 마지막 거래일) 목록 기록(있으면 덮어씀)
  python research/track_stock_combo.py                     # 20 · 60거래일 지난 기록의 결과 채우기 + 요약 출력
  python research/track_stock_combo.py --check 2026-09-28  # 검증 패널(9.355)과 같은 날 항목 값이 같은지 대조(개발용)

정의는 research/validate_stock_combo.py(9.355)와 같다 — 항목 11개 · 합성 순위 · 걷는 앞 가중(|t| ≥ 2, t − 3개월까지 결과가 나온 달).
걷는 앞 가중의 과거 달은 9.355 패널(2016-01 – 2026-09, results/stock_combo_parts.pkl · flow_scan2_parts/base.pkl)에
이 스크립트가 기록한 달(전 종목 항목 값 + 채운 결과, results/track_stock_combo_universe.csv)을 이어 붙여 쓴다.
일봉은 운영 일봉(바스켓 센서 · data/_scenario — 매일 갱신)을 쓰고 없으면 data/_long_history. 9.355 패널과 값이 같음을 확인(2026-10-21).
월말 실행 전에 최신이어야 하는 자료: _investor_detail(collect_investor_detail.py --validation) · _short(collect_short.py --update) ·
_program(매일 hub_pm --screen) · 운영 일봉(매일) · DART financials · prelim(Core 금요일 dart_events/collect.py --validation · --validation-prelim).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

import validate_fail_doe_market as m
from fundamentals import quarterly
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import INV, codes as flow_codes
from validate_flow_scan3 import BANS

ITEMS = ["1 연기금 연속 5일+", "2 기관 꾸준함", "3 양인 주체 수 상위", "4 공매도 비중 상위", "5 ROC20 ∧ 개인20", "6 실적 서프라이즈",
         "7 매물대 상위", "8 120일선 기울기 상위", "9 12-1 모멘텀", "10 외국인+기관 20일 상위", "11 개인 20일 상위"]
START = pd.Timestamp("2016-01-01")
OUT = results_dir() / "track_stock_combo.json"
UNI = results_dir() / "track_stock_combo_universe.csv"
HIST = results_dir() / "track_stock_combo_hist.csv"          # 패널 끝 달들(결과 미정) 60일 결과를 운영 일봉으로 채운 것
LISTS = ("① 걷는 앞 합성 하위 1/5 (피하기)", "② 9.325 합집합 (피하기)", "③ 9.332 칸 (사기)")
MIN_N = 400


# ── 자료 ─────────────────────────────────────────────────────────────────
def bars(code: str, full: bool = False) -> pd.DataFrame | None:
    """운영 일봉(바스켓 센서 · _scenario) 우선, 없으면 _long_history. stock_series처럼 _program 날짜와 맞춤(inner).
    full=True면 _program과 맞추기 전 정리한 일봉(12 – 1 모멘텀용 — 9.355는 _long_history 격자)."""
    b = None
    try:
        import render_risk as rr
        _, b = rr.load_stock(code)
    except Exception:
        b = None
    if b is None or len(b) < 300:
        b = load_bars(LONG_HISTORY, code)
    if b is None or len(b) < 300:
        return None
    b = m.clean(b)[["open", "high", "low", "close", "volume"]]
    if full:
        return b
    pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
    pg.index = pd.to_datetime(pg.date)
    x = b.join(pg[["value"]], how="inner")
    x = x[~x.index.duplicated()]
    return x if len(x) >= 300 else None


def market_calendar() -> pd.DatetimeIndex:
    for c in ("069500", "005930"):
        try:
            import render_risk as rr
            _, b = rr.load_stock(c)
            if b is not None and len(b) > 300:
                return b.index
        except Exception:
            continue
    return load_bars(LONG_HISTORY, "069500").index


def month_end(cal: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp:
    s = cal[(cal.year == day.year) & (cal.month == day.month)]
    return s.max()


def investor(code: str) -> pd.DataFrame | None:
    p = data_dir() / "_investor_detail" / f"{code}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"date": str})
    d.index = pd.to_datetime(d.date)
    d = d[~d.index.duplicated()].drop(columns="date").astype(float) * 1e6
    return d if len(d) >= 300 else None


def surprise_table() -> pd.DataFrame:
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    op, rv = quarterly(fin, "op"), quarterly(fin, "rev")
    df = op.merge(rv[["stock_code", "year", "q", "value"]].rename(columns={"value": "rev"}), on=["stock_code", "year", "q"])
    df["year"], df["q"] = df["year"].astype(int), df["q"].astype(int)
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
        a, ds = r.rep, pre.get(r.stock_code)
        if ds is not None:
            mm = ds[(ds > np.datetime64(r.qend)) & (ds <= np.datetime64(r.rep))]
            if len(mm):
                a = pd.Timestamp(mm[0])
        ann.append(a)
    df["ann"] = ann
    return df[["stock_code", "ann", "sue"]].sort_values("ann")


# ── 한 날짜의 밑 값(9.355 build와 같은 정의) ────────────────────────────────
def raw_values(day: pd.Timestamp, cal: pd.DatetimeIndex, codes: list[str]) -> pd.DataFrame:
    sue_t = surprise_table()
    p_cal = cal.searchsorted(day, side="right") - 1
    lo63 = cal[max(p_cal - 63, 0)]
    rows = {}
    for i, code in enumerate(codes):
        x = bars(code)
        if x is None or day not in x.index:
            continue
        p = x.index.get_loc(day)
        c, v = x.close.astype(float), x.volume.astype(float)
        tv = x.value.where(x.value > 0, c * v).astype(float)
        adv = tv.rolling(20).mean().shift(1).iloc[p]
        r = {"adv": adv, "r20": c.iloc[p] / c.iloc[p - 20] - 1 if p >= 20 else np.nan}
        inv = investor(code)
        if inv is not None and day in inv.index:
            q = inv.index.get_loc(day)

            def s20(cols):
                s = inv[cols].sum(axis=1)
                return float(s.iloc[q - 19:q + 1].sum()) if q >= 19 else np.nan
            pen = inv["연기금"]
            pos = (pen > 0).to_numpy()
            k = 0
            while q - k >= 0 and pos[q - k]:
                k += 1
            r["pen"] = float(k >= 5)
            inst = inv["기관합계"]
            i20 = s20(["기관합계"])
            r["inst"] = float(((inst.iloc[q - 19:q + 1] > 0).sum() >= 15) and i20 > 0) if q >= 19 else np.nan
            p20 = [s20([s_]) for s_ in INV]
            r["f3"] = float(sum(z > 0 for z in p20)) if not any(np.isnan(p20)) else np.nan
            r["ind20"] = s20(["개인"]) / adv if adv > 0 else np.nan
            r["fi20"] = s20(["외국인", "기관합계"]) / adv if adv > 0 else np.nan
        sh = data_dir() / "_short" / f"{code}.csv"
        if sh.exists():
            d = pd.read_csv(sh, usecols=["date", "ssts_amt_pct"], dtype={"date": str})
            d.index = pd.to_datetime(d.date)
            d = d[~d.index.duplicated()].reindex(cal[(cal >= d.index.min()) & (cal <= max(d.index.max(), day))]).ffill(limit=5)
            ss = d.ssts_amt_pct.astype(float)
            for a, b in BANS:
                ss[(ss.index >= a) & (ss.index <= b)] = np.nan
            r["ss"] = ss.rolling(20).mean().get(day, np.nan)
        if p >= 250:
            rel, wv = c.to_numpy()[p - 250:p] / c.iloc[p] - 1, v.to_numpy()[p - 250:p]
            tot = wv.sum()
            r["oh"] = wv[(rel > 0) & (rel <= 0.2)].sum() / tot if tot > 0 else np.nan
        ma120 = c.rolling(120).mean()
        r["s120"] = ma120.iloc[p] / ma120.iloc[p - 20] - 1 if p >= 140 else np.nan
        cb = bars(code, full=True).close.astype(float)      # 12 – 1 모멘텀(9.355처럼 _program과 맞추지 않은 일봉 격자)
        pb = cb.index.get_loc(day)
        r["mom"] = cb.iloc[pb - 20] / cb.iloc[pb - 250] - 1 if pb >= 250 else np.nan
        e = sue_t[(sue_t.stock_code == code) & (sue_t.ann > lo63) & (sue_t.ann <= day)]
        r["sue"] = float(e.sue.iloc[-1]) if len(e) else np.nan
        rows[code] = r
        if i % 200 == 0:
            print("값", i, len(codes), flush=True)
    return pd.DataFrame(rows).T.astype(float)


def items(V: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    R = {k: V[k].rank(pct=True) for k in ("f3", "ss", "r20", "ind20", "sue", "oh", "s120", "mom", "fi20")}
    top10 = lambda k: np.where(R[k].isna(), np.nan, (R[k] > 0.9).astype(float))
    terc = lambda k: np.where(R[k].isna(), np.nan, np.where(R[k] > 2 / 3, 1.0, np.where(R[k] <= 1 / 3, -1.0, 0.0)))
    flag = lambda s: np.where(s.isna(), np.nan, (s > 0.5).astype(float))
    X = pd.DataFrame(index=V.index)
    X[ITEMS[0]] = -flag(V.pen)
    X[ITEMS[1]] = -flag(V.inst)
    X[ITEMS[2]] = -top10("f3")
    X[ITEMS[3]] = -top10("ss")
    X[ITEMS[4]] = np.where(R["r20"].isna() | R["ind20"].isna(), np.nan, ((R["r20"] > 2 / 3) & (R["ind20"] > 2 / 3)).astype(float))
    X[ITEMS[5]] = terc("sue")
    X[ITEMS[6]] = -top10("oh")
    X[ITEMS[7]] = top10("s120")
    X[ITEMS[8]] = terc("mom")
    X[ITEMS[9]] = -top10("fi20")
    X[ITEMS[10]] = top10("ind20")
    C = pd.DataFrame(index=V.index)
    C[ITEMS[0]], C[ITEMS[1]] = X[ITEMS[0]] * 0.5, X[ITEMS[1]] * 0.5
    C[ITEMS[2]], C[ITEMS[3]] = -(R["f3"] - 0.5), -(R["ss"] - 0.5)
    C[ITEMS[4]] = ((R["r20"] - 0.5) + (R["ind20"] - 0.5)) / 2
    C[ITEMS[5]], C[ITEMS[6]] = R["sue"] - 0.5, -(R["oh"] - 0.5)
    C[ITEMS[7]], C[ITEMS[8]] = R["s120"] - 0.5, R["mom"] - 0.5
    C[ITEMS[9]], C[ITEMS[10]] = -(R["fi20"] - 0.5), R["ind20"] - 0.5
    return X, C


# ── 걷는 앞 가중 ─────────────────────────────────────────────────────────
def history() -> pd.DataFrame:
    """(date, code, 항목 11, x60) — 9.355 패널 월말 + 패널 끝 달 결과 보충 + 이 스크립트 기록 달."""
    from validate_flow_scan2 import PARTS as PARTS2
    P = pd.read_pickle(PARTS2 / "base.pkl")
    X, _ = pd.read_pickle(results_dir() / "stock_combo_parts.pkl")
    sel = P.mo & (P.date >= START)
    H = pd.concat([P.loc[sel, ["date", "code", "x60"]].reset_index(drop=True), X[sel].reset_index(drop=True)], axis=1)
    H["code"] = H.code.astype(str)
    if HIST.exists():
        f = pd.read_csv(HIST, dtype={"code": str}, parse_dates=["date"]).set_index(["date", "code"]).x60
        k = pd.MultiIndex.from_frame(H[["date", "code"]])
        fill = f.reindex(k).to_numpy()
        H["x60"] = np.where(H.x60.isna(), fill, H.x60)
    if UNI.exists():
        U = pd.read_csv(UNI, dtype={"code": str}, parse_dates=["date"])
        U = U[~U.date.isin(set(H.date))]
        H = pd.concat([H, U[["date", "code", "x60"] + ITEMS]], ignore_index=True)
    return H


def weights(H: pd.DataFrame, t: pd.Timestamp) -> dict:
    cut = t - pd.DateOffset(months=3)
    out = {}
    for c in ITEMS:
        d = H[(H.date >= START) & (H.date <= cut)].dropna(subset=[c, "x60"])
        g = d.groupby(["date", c]).x60.mean().unstack()
        has = lambda v: v in g.columns and g[v].notna().sum() > 12
        if has(1.0):
            z = g[1.0] - (g[-1.0] if has(-1.0) else g[0.0])
        elif has(-1.0) and 0.0 in g.columns:
            z = g[0.0] - g[-1.0]
        else:
            out[c] = 0
            continue
        z = z.dropna()
        if len(z) < 24:
            out[c] = 0
            continue
        ts = z.mean() / (z.std() / np.sqrt(len(z) / 3))
        out[c] = int(np.sign(z.mean())) if abs(ts) >= 2 else 0
    return out


# ── 결과(9.355 x20 · x60: D+1 시가 → H거래일 뒤 종가, 같은 날 범위 평균 대비) ──
def fwd_returns(day: pd.Timestamp, codes, H: int) -> pd.Series:
    out = {}
    for code in codes:
        x = bars(code)
        if x is None or day not in x.index:
            continue
        p = x.index.get_loc(day)
        if p + H < len(x):
            out[code] = (x.close.iloc[p + H] / x.open.iloc[p + 1] - 1) * 100
    r = pd.Series(out, dtype=float)
    return r - r.mean()


def names() -> dict:
    try:
        from universe_all import all_common_stocks
        return {c: n for c, n, _ in all_common_stocks()}
    except Exception:
        return {}


def load() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"기록": []}


def save(J: dict) -> None:
    J["기록"] = sorted(J["기록"], key=lambda r: r["date"])
    OUT.write_text(json.dumps(J, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def record(day: pd.Timestamp) -> int:
    cal = market_calendar()
    me = month_end(cal, day)
    if pd.isna(me) or me != day:
        print(f"{day.date()}는 그 달 마지막 거래일이 아님(달력 {me.date() if pd.notna(me) else '-'}) — 기록하지 않음", flush=True)
        return 1
    codes = flow_codes()
    V = raw_values(day, cal, codes)
    ok = V[["r20", "ind20"]].notna().all(axis=1).sum()
    if ok < MIN_N:
        print(f"값 있는 종목 {ok}개 < {MIN_N} — 수집 실패 의심, 기록하지 않음", flush=True)
        return 1
    X, C = items(V)
    H = history()
    H = H[H.date != day]
    w = weights(H, day)
    wv = pd.Series(w)[ITEMS].to_numpy(float)
    Wc = pd.Series(np.nan_to_num(C[ITEMS].to_numpy(float)) @ wv, index=C.index)
    nm = names()
    q = Wc.rank(pct=True, method="first")
    l1 = Wc[q <= 0.2].sort_values()
    un = (X[ITEMS[:4]] == -1).any(axis=1) & X[ITEMS[:4]].notna().all(axis=1)
    l3 = X.index[X[ITEMS[4]] == 1]
    item = lambda code, score: {"code": code, "name": nm.get(code, ""), "score": None if score is None else round(float(score), 4),
                                "체크": {k.split(" ", 1)[1]: int(X.at[code, k]) for k in ITEMS if pd.notna(X.at[code, k]) and X.at[code, k] != 0}}
    rec = {"date": str(day.date()), "기록 시각": datetime.now().strftime("%Y-%m-%d %H:%M"), "범위 종목 수": int(len(V)),
           "W_C 값 있는 종목 수": int(len(Wc)), "가중(항목별 부호, 0 = 뺌)": w,
           "목록": {LISTS[0]: [item(c, s) for c, s in l1.items()],
                   LISTS[1]: [item(c, Wc.get(c)) for c in X.index[un]],
                   LISTS[2]: [item(c, Wc.get(c)) for c in l3]},
           "결과": {}}
    J = load()
    J["정의"] = __doc__.split("\n\n")[0]
    J["기록"] = [r for r in J["기록"] if r["date"] != rec["date"]] + [rec]
    save(J)
    U = pd.concat([pd.DataFrame({"date": day, "code": X.index}), X.reset_index(drop=True)], axis=1).assign(x20=np.nan, x60=np.nan)
    if UNI.exists():
        old = pd.read_csv(UNI, dtype={"code": str}, parse_dates=["date"])
        U = pd.concat([old[old.date != day], U], ignore_index=True)
    U.to_csv(UNI, index=False, encoding="utf-8-sig")
    print(f"{day.date()} 기록 — 범위 {len(V)} · ① {len(l1)} · ② {int(un.sum())} · ③ {len(l3)} · 가중 {w}", flush=True)
    return 0


def fill() -> int:
    cal = market_calendar()
    last = cal[-1]
    J = load()
    U = pd.read_csv(UNI, dtype={"code": str}, parse_dates=["date"]) if UNI.exists() else None
    changed = False
    for r in J["기록"]:
        day = pd.Timestamp(r["date"])
        p = cal.searchsorted(day)
        for H in (20, 60):
            key = f"{H}일"
            if key in r["결과"] or p + H > len(cal) - 1:
                continue
            uni = U[U.date == day].code.tolist() if U is not None else []
            x = fwd_returns(day, uni, H)
            if len(x) < MIN_N:
                continue
            res = {"채운 날": str(last.date()), "범위 종목 수": int(len(x))}
            for ln, lst in r["목록"].items():
                v = [x.get(it["code"]) for it in lst]
                for it, vv in zip(lst, v):
                    it[f"x{H}"] = None if vv is None or pd.isna(vv) else round(float(vv), 3)
                vv = [z for z in v if z is not None and pd.notna(z)]
                res[ln] = {"종목 수": len(vv), "평균 초과수익 %": round(float(np.mean(vv)), 3) if vv else None}
            r["결과"][key] = res
            if U is not None:
                k = U.date == day
                U.loc[k, f"x{H}"] = U.loc[k, "code"].map(x).to_numpy()
            changed = True
    # 9.355 패널 끝 달(결과 미정)의 60일 결과 보충 — 걷는 앞 가중용
    from validate_flow_scan2 import PARTS as PARTS2
    P = pd.read_pickle(PARTS2 / "base.pkl")
    cnt = P[P.mo & (P.date >= START)].groupby("date").x60.count()
    miss = cnt.index[cnt == 0]                                   # 결과가 하나도 없는 끝 달만
    done = pd.read_csv(HIST, dtype={"code": str}, parse_dates=["date"]) if HIST.exists() else pd.DataFrame(columns=["date", "code", "x60"])
    for day in sorted(pd.DatetimeIndex(miss)):
        if day in set(done.date) or cal.searchsorted(day) + 60 > len(cal) - 1:
            continue
        x = fwd_returns(day, P[P.mo & (P.date == day)].code.astype(str).tolist(), 60)
        if len(x) >= MIN_N:
            done = pd.concat([done, pd.DataFrame({"date": day, "code": x.index, "x60": x.to_numpy()})], ignore_index=True)
            done.to_csv(HIST, index=False, encoding="utf-8-sig")
            print(f"패널 {day.date()} 60일 결과 보충 {len(x)}종목", flush=True)
    if changed:
        save(J)
        U.to_csv(UNI, index=False, encoding="utf-8-sig")
    # 요약
    for H in (20, 60):
        rs = [r["결과"].get(f"{H}일") for r in J["기록"] if r["결과"].get(f"{H}일")]
        if rs:
            s = {ln: round(float(np.mean([z[ln]["평균 초과수익 %"] for z in rs if z[ln]["평균 초과수익 %"] is not None])), 3) for ln in LISTS}
            print(f"{H}일 누적 {len(rs)}달 — 평균 초과수익 %(① · ②는 낮을수록 피하기가 맞음, ③은 높을수록):", s, flush=True)
    return 0


def check(day: pd.Timestamp) -> int:
    """9.355 패널과 같은 날 항목 값 대조."""
    from validate_flow_scan2 import PARTS as PARTS2
    P = pd.read_pickle(PARTS2 / "base.pkl")
    X0, _ = pd.read_pickle(results_dir() / "stock_combo_parts.pkl")
    k = P.mo & (P.date == day)
    A = X0[k].set_index(P.code[k].astype(str))
    V = raw_values(day, market_calendar(), flow_codes())
    B, _ = items(V)
    j = A.join(B, rsuffix="_n", how="inner")
    print("겹친 종목", len(j), "/ 패널", len(A), "/ 새로", len(B))
    for c in ITEMS:
        a, b = j[c], j[f"{c}_n"]
        both = a.notna() & b.notna()
        print(f"{c}: 같음 {float((a[both] == b[both]).mean()):.3f} · 패널만 값 {int((a.notna() & b.isna()).sum())} · 새로만 값 {int((a.isna() & b.notna()).sum())}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        return check(pd.Timestamp(a.check))
    if a.date:
        rc = record(pd.Timestamp(a.date))
        fill()
        return rc
    return fill()


if __name__ == "__main__":
    raise SystemExit(main())
