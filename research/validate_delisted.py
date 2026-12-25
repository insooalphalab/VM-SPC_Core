"""9.358 생존 편향의 크기 — 상장폐지 276종목을 넣은 결과 vs 뺀 결과 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.
자료는 research/collect_delisted.py 로 먼저 모은다(data/_delisted/).

  python research/validate_delisted.py P0            # 기준(지금 검증 종목)만 — 기존 기록과 맞는지 점검
  python research/validate_delisted.py P1 in         # P0 + 상장폐지 전부 · 정리매매 포함 (ex = 제외)
  python research/validate_delisted.py P2 in         # P0 + 그 시점 거래대금이 P0 하위 20% 이상인 상장폐지
  python research/validate_delisted.py report        # 위 결과를 모아 등급 비교 → results/delisted.json · delisted_cells.csv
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

import track_stock_combo as tk
import validate_avoid_flags as va
import validate_box as vb
import validate_breakout_exits as vx
import validate_entry_trigger as et
import validate_factor_shape as fs
import validate_fail_doe_market as m
import validate_fscore as vf
import validate_recover_sector as rs
import validate_stock_combo as sc
from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_calendar import year_ci
from validate_compression_regime import regime
from validate_disclosure_events import nxt
from validate_flow_scan import INV, boot_p, codes as flow_codes, rebalance_dates
from validate_flow_scan3 import BANS
from validate_hub_themes2 import bh
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

DATA, DEL = _ROOT / "data", _ROOT / "data" / "_delisted"
PARTS = results_dir() / "delisted_parts"
PAD, OHLC = 260, ["open", "high", "low", "close"]
CAL = load_bars(LONG_HISTORY, "069500").index
# KIS 수정주가에 빠진 주식병합 — 제일바이오 1,500:1(DART 감자결정 20260127000384, 재상장 2026-02-09). 그대로 두면 하루 ×300으로 잡힌다.
SPLIT_FIX = {"052670": (pd.Timestamp("2026-02-09"), 1500.0)}


# ── 자료: 상장폐지 종목은 마지막 거래일 뒤를 마지막 종가(현금)로 채운다 ─────────────────
def liquidation(b: pd.DataFrame) -> int:
    """정리매매 거래일 수(뒤에서부터). b = 거래된 날만. 3일 이상 멈춘 뒤 10일 이하 묶음 → 그 묶음, 아니면 마지막 7일 안 ±30.5% 초과 → 7일."""
    pos = CAL.searchsorted(b.index)
    cut = np.flatnonzero(np.diff(pos) >= 4)
    run = len(b) - (cut[-1] + 1) if len(cut) else len(b)
    if run <= 10:
        return int(run)
    r = b.close.pct_change().iloc[-7:].abs()
    return 7 if (r > 0.305).any() else 0


class Src:
    """표본 하나(P0 · P1 · P2)와 수익 처리(in = 정리매매 포함, ex = 제외)의 일봉 공급자."""

    def __init__(self, sample: str, mode: str = "in"):
        self.sample, self.mode = sample, mode
        self.dead, self.last = {}, {}
        self.info = pd.read_csv(DEL / "list.csv", dtype=str)
        if sample != "P0":
            have = set(validation_codes()) | set(flow_codes())      # 이미 P0에 있는 최근 폐지 종목(012510)은 두 번 세지 않음
            for code in self.info.code:
                if code in have:
                    continue
                b = self.raw_dead(code)
                if b is None:
                    continue
                k = liquidation(b)
                if mode == "ex" and k:
                    b = b.iloc[:-k]
                if len(b) < 60:
                    continue
                self.last[code] = b.index[-1]
                self.dead[code] = self.pad(b)
        self._adv_cut()

    @staticmethod
    def raw_dead(code):
        p = DEL / LONG_HISTORY / f"{code}.csv"
        if not p.exists():
            return None
        d = pd.read_csv(p, dtype={"date": str})
        if d.empty:
            return None
        d.index = pd.to_datetime(d.date, format="%Y%m%d")
        d = d[~d.index.duplicated()].sort_index()[OHLC + ["volume"]].astype(float)
        d = d[(d > 0).all(axis=1)]
        if code in SPLIT_FIX:
            day, k = SPLIT_FIX[code]
            d.loc[d.index >= day, OHLC] /= k
            d.loc[d.index >= day, "volume"] *= k
        return d if len(d) else None

    @staticmethod
    def pad(b):
        days = CAL[CAL > b.index[-1]][:PAD]
        px = float(b.close.iloc[-1])
        return pd.concat([b, pd.DataFrame({**{k: px for k in OHLC}, "volume": 1.0}, index=days)])

    def _adv_cut(self):
        """그 시점 거래대금(종가 × 거래량 20일 평균)이 P0 같은 날 하위 20% 이상인 날 — P2에서만 쓴다."""
        self.ok = {}
        if self.sample != "P2":
            return
        a = {}
        for c in validation_codes():
            b = load_bars(LONG_HISTORY, c)
            if b is not None:
                a[c] = (b.close * b.volume).rolling(20).mean()
        q = pd.DataFrame(a).reindex(CAL).quantile(0.20, axis=1)
        for c, b in self.dead.items():
            v = (b.close * b.volume).rolling(20).mean()
            self.ok[c] = (v >= q.reindex(b.index)) & (b.index <= self.last[c])

    def bars(self, min_len: int):
        def f(basket, code):
            if code not in self.dead:
                return load_bars(basket, code)
            b = self.dead[code]
            return b if (b.index <= self.last[code]).sum() >= min_len else None
        return f

    def codes(self, base: list) -> list:
        return sorted(set(base) | set(self.dead))

    def allowed(self, code, day) -> bool:
        """day(신호일)에 신호를 낼 수 있는가 — 살아 있는 종목은 항상, 폐지 종목은 다음 실제 거래일이 있고(P2는 크기 조건) ."""
        if code not in self.dead:
            return True
        return day < self.last[code] and (self.sample != "P2" or bool(self.ok[code].get(day, False)))

    def keep(self, code, entry) -> bool:
        """진입일 기준 — 신호일 = 그 종목의 직전 거래일."""
        if code not in self.dead:
            return True
        i = self.dead[code].index
        return self.allowed(code, i[i.searchsorted(entry) - 1])


# ── 1 · 2 가짜 이탈 ──────────────────────────────────────────────────────
def fail_events(S: Src) -> pd.DataFrame:
    """살아 있는 종목 사건은 P0에서 한 번만 계산해 같이 쓴다(종목마다 독립). 대량 복귀일은 P0 섹터 ≥ 20으로 고정."""
    f = PARTS / "fail_p0.pkl"
    if f.exists():
        e0 = pd.read_pickle(f)
    else:
        e0 = m.events(regime())
        keep = rs.pd.read_csv
        rs.pd.read_csv = lambda *a, **k: e0.copy()          # load_events 가 읽는 사건 표 대신 방금 계산한 것
        try:
            x = rs.load_events()
        finally:
            rs.pd.read_csv = keep
        e0 = e0.assign(mass=e0.rec_date.isin(set(x[x.ns >= 20].rec_date)), sec_ok=e0.set_index(["code", "bb_date"]).index.isin(x.set_index(["code", "bb_date"]).index))
        e0.to_pickle(f)
    e0 = e0[e0.sec_ok].assign(dead=False)
    if S.sample == "P0":
        return e0
    lb, vc = m.load_bars, m.validation_codes
    m.load_bars, m.validation_codes = S.bars(400), lambda: sorted(S.dead)
    try:
        d = m.events(regime())
    finally:
        m.load_bars, m.validation_codes = lb, vc
    d = d[[S.keep(c, t) for c, t in zip(d.code, d.entry_date)]]
    return pd.concat([e0, d.assign(mass=d.rec_date.isin(set(e0[e0.mass].rec_date)), dead=True)], ignore_index=True)


# ── 3 돌파 ───────────────────────────────────────────────────────────
def breakout_events(S: Src) -> pd.DataFrame:
    lb = S.bars(300)
    raw, bars = {}, {}
    for code in S.codes(validation_codes()):
        b = lb(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = b[(b[OHLC] > 0).all(axis=1)]
        c = b.close
        r = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
        if code in S.dead:
            r = r[r.index <= S.last[code]]
            if S.sample == "P2":
                r = r.where(S.ok[code].reindex(r.index).fillna(False).astype(bool))
        raw[code], bars[code] = r, b
    RS = pd.DataFrame(raw).sort_index().rank(axis=1, pct=True) * 100
    up = regime() == "상승장"
    keep = et.load_bars
    et.load_bars = lambda _b, code: bars.get(code)
    rows = []
    try:
        for code in bars:
            b = bars[code]
            o, h, l, c = (b[k].to_numpy(float) for k in OHLC)
            tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
            atr, ma = pd.Series(tr).rolling(14).mean().to_numpy(), pd.Series(c).rolling(30).mean().to_numpy()
            for x in et.trades(code, up, RS, True, np.random.default_rng(0)):
                if x["trig"] != "A 박스 돌파" or not S.keep(code, x["entry_date"]):
                    continue
                e = int(b.index.searchsorted(x["entry_date"]))
                stop0 = c[e - 1] - atr[e - 1]
                ret, hold = vx.simulate(o, h, l, c, ma, atr, e, stop0, (30, None, False, None, False, 120))
                sp = max(1 - stop0 / o[e], 0.01)
                rows.append({"code": code, "entry_date": x["entry_date"], "sp": sp, "net": ret - vb.COST, "R": (ret - vb.COST) / sp, "hold": hold, "dead": code in S.dead})
    finally:
        et.load_bars = keep
    return pd.DataFrame(rows)


# ── 4 – 9 월말 종목 패널(9.325 · 9.355) ───────────────────────────────────
def one_stock(S: Src, code: str, mo: set) -> pd.DataFrame | None:
    dead = code in S.dead
    root = DEL if dead else DATA
    full = S.bars(300)(LONG_HISTORY, code)
    if full is None or len(full) < 300:
        return None
    full = m.clean(full)
    ps = root / "_program" / f"{code}.csv"
    if not ps.exists() or ps.stat().st_size < 50:
        return None
    pg = pd.read_csv(ps, usecols=["date", "value"], dtype={"date": str})
    pg.index = pd.to_datetime(pg.date)
    pg = pg[~pg.index.duplicated()]
    x = full[["open", "close", "volume"]].join(pg[["value"]], how="left" if dead else "inner")
    if dead:                                                    # 채운 날은 살리고, 그 밖에 프로그램 자료 없는 날은 기존처럼 뺀다
        x = x[x.value.notna() | (x.index > S.last[code])]
    x = x[~x.index.duplicated()]
    if (x.index <= S.last[code]).sum() < 300 if dead else len(x) < 300:
        return None
    c, o, v, n = x.close.to_numpy(float), x.open.to_numpy(float), x.volume.astype(float), len(x)
    cs = x.close.astype(float)
    sel = np.array([d in mo and S.allowed(code, d) for d in x.index])
    if not sel.any():
        return None
    adv = x.value.where(x.value > 0, x.close * x.volume).astype(float).rolling(20).mean().shift(1)
    D = pd.DataFrame({"date": x.index, "code": code, "dead": dead, "adv": adv.to_numpy(), "r20p": (cs / cs.shift(20) - 1).to_numpy()})
    for H in (20, 60):
        r = np.full(n, np.nan)
        r[:n - H] = (c[H:] / o[1:n - H + 1] - 1) * 100
        D[f"ret{H}"] = r
    ma = cs.rolling(120).mean()
    D["s120"] = (ma / ma.shift(20) - 1).to_numpy()
    D = D[sel].reset_index(drop=True)
    dts = pd.DatetimeIndex(D.date)
    # 매물대: 현재가 위 0 – 20% 안 지난 250일 거래량 비중
    vv, oh = v.to_numpy(), []
    for p in np.flatnonzero(sel):
        if p < 250:
            oh.append(np.nan)
            continue
        rel, w = c[p - 250:p] / c[p] - 1, vv[p - 250:p]
        oh.append(w[(rel > 0) & (rel <= 0.2)].sum() / w.sum() if w.sum() > 0 else np.nan)
    D["oh"] = oh
    fc = full.close.astype(float)
    D["mom"] = (fc.shift(20) / fc.shift(250) - 1).reindex(dts).to_numpy()
    # 투자자별
    for k in ("pen", "inst", "f3", "ind20", "fi20", "ss"):
        D[k] = np.nan
    pi = root / "_investor_detail" / f"{code}.csv"
    if pi.exists() and pi.stat().st_size > 50:
        q = pd.read_csv(pi, dtype={"date": str})
        q.index = pd.to_datetime(q.date)
        q = q[~q.index.duplicated()].drop(columns="date").astype(float) * 1e6
        if len(q) >= 300:
            up = q["연기금"] > 0
            s20 = q[INV].rolling(20).sum()
            D["pen"] = (up.groupby((~up).cumsum()).cumsum() >= 5).astype(float).reindex(dts).to_numpy()
            i20 = s20["기관합계"]
            D["inst"] = (((q["기관합계"] > 0).rolling(20).sum() >= 15) & (i20 > 0)).astype(float).where(i20.notna()).reindex(dts).to_numpy()
            D["f3"] = (s20 > 0).sum(axis=1).astype(float).where(s20.notna().all(axis=1)).reindex(dts).to_numpy()
            a = D.adv.where(D.adv > 0)
            D["ind20"] = s20["개인"].reindex(dts).to_numpy() / a
            D["fi20"] = (q["외국인"] + q["기관합계"]).rolling(20).sum().reindex(dts).to_numpy() / a
    sh = root / "_short" / f"{code}.csv"
    if sh.exists() and sh.stat().st_size > 50:
        d = pd.read_csv(sh, usecols=["date", "ssts_amt_pct"], dtype={"date": str})
        d.index = pd.to_datetime(d.date)
        s = d[~d.index.duplicated()].ssts_amt_pct.astype(float).reindex(CAL[(CAL >= d.index.min()) & (CAL <= d.index.max())]).ffill(limit=5)
        for a, b in BANS:
            s[(s.index >= a) & (s.index <= b)] = np.nan
        D["ss"] = s.rolling(20).mean().reindex(dts).to_numpy()
    return D


def month_panel(S: Src) -> pd.DataFrame:
    mo = {d for d in rebalance_dates()[1] if d >= m.START}
    P = pd.concat([d for d in (one_stock(S, c, mo) for c in S.codes(flow_codes())) if d is not None], ignore_index=True)
    for H in (20, 60):
        P[f"x{H}"] = P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")
    P["mo"] = True
    # 실적 서프라이즈 — 직전 63거래일 안 마지막 발표
    t = [surprise(DATA)] + ([surprise(DEL)] if S.sample != "P0" else [])
    t = pd.concat(t).rename(columns={"stock_code": "code"}).drop_duplicates(["code", "ann"], keep="last").sort_values("ann")
    P = pd.merge_asof(P.sort_values("date"), t, left_on="date", right_on="ann", by="code")
    lo = pd.Series(CAL[np.maximum(CAL.searchsorted(P.date, side="right") - 1 - 63, 0)], index=P.index)
    P["sue"] = P.sue.where(P.ann > lo)
    return P.sort_values(["code", "date"]).reset_index(drop=True)


def surprise(root) -> pd.DataFrame:
    keep = tk.data_dir
    tk.data_dir = lambda: root
    try:
        return tk.surprise_table()
    finally:
        tk.data_dir = keep


def avoid_cells(P: pd.DataFrame) -> dict:
    vb.BLOCK = 63
    f = lambda v: np.where(np.isnan(v), np.nan, (v > 0.5).astype(float))
    F1, F2, F3, F0 = va.top10(P, P.ss.to_numpy()), va.top10(P, P.f3.to_numpy()), f(P.inst.to_numpy()), f(P.pen.to_numpy())
    z = np.vstack([np.nan_to_num(F1, nan=0), F2, F3, F0])
    un = np.where(np.isnan(np.vstack([F2, F3, F0])).any(0), np.nan, (z > 0.5).any(0).astype(float))
    r = va.run(P, {"③": F3, "④": un}, P.mo, "ret20", np.random.default_rng(0), True)
    return {f"9.325 {k} 빼기 월 20일": {**r[n]["판정 세부"], "p": r[n]["p"], "이긴 달": r[n]["전체"]["모집단 대비 이긴 달"], "빠지는 비율": r[n]["빠지는 비율 평균"]}
            for k, n in (("③ 기관 꾸준함", "③"), ("④ 합집합", "④"))}


def avoid_bottom(s: pd.Series, P: pd.DataFrame, H: int) -> pd.Series:
    """−(하위 1/5 평균 x). 동점은 종목코드 순서가 아니라 고르게 나눠 담는다 — 점수가 모두 같은 달(걷는 앞이 고른 항목 없음)은 범위 평균 = 0."""
    d = pd.DataFrame({"date": P.date, "s": s, "x": P[f"x{H}"]}).dropna()
    g = d.groupby(["date", "s"]).x.agg(["sum", "size"])
    n = g["size"].groupby(level=0).transform("sum")
    before = g["size"].groupby(level=0).cumsum() - g["size"]
    take = np.minimum(np.maximum(0.2 * n - before, 0), g["size"])
    return -((g["sum"] / g["size"] * take).groupby(level=0).sum() / take.groupby(level=0).sum())


def combo_cells(P: pd.DataFrame) -> dict:
    """9.355 build · main 의 걷는 앞 부분 그대로(항목 → 월 차이 → t ≥ 2 가중 → 하위 1/5 피하기)."""
    I = sc.ITEMS
    rk = lambda k: P[k].groupby(P.date).rank(pct=True)
    V = {"pen": "pen", "inst": "inst", "f3": "f3", "ss": "ss", "r20": "r20p", "ind20": "ind20", "sue": "sue", "oh": "oh", "s120": "s120", "mom": "mom", "fi20": "fi20"}
    R = {k: rk(v) for k, v in V.items()}
    top = lambda k: np.where(R[k].isna(), np.nan, (R[k] > 0.9).astype(float))
    ter = lambda k: np.where(R[k].isna(), np.nan, np.where(R[k] > 2 / 3, 1.0, np.where(R[k] <= 1 / 3, -1.0, 0.0)))
    flag = lambda k: np.where(P[k].isna(), np.nan, (P[k] > 0.5).astype(float))
    both = np.where(R["r20"].isna() | R["ind20"].isna(), np.nan, ((R["r20"] > 2 / 3) & (R["ind20"] > 2 / 3)).astype(float))
    X = pd.DataFrame(dict(zip(I, (-flag("pen"), -flag("inst"), -top("f3"), -top("ss"), both, ter("sue"), -top("oh"), top("s120"), ter("mom"), -top("fi20"), top("ind20")))), index=P.index)
    C = pd.DataFrame(dict(zip(I, (X[I[0]] * 0.5, X[I[1]] * 0.5, -(R["f3"] - 0.5), -(R["ss"] - 0.5), ((R["r20"] - 0.5) + (R["ind20"] - 0.5)) / 2, R["sue"] - 0.5,
                                  -(R["oh"] - 0.5), R["s120"] - 0.5, R["mom"] - 0.5, -(R["fi20"] - 0.5), R["ind20"] - 0.5))), index=P.index)
    months = pd.DatetimeIndex(sorted(P.date.unique()))
    D60 = {}
    for c in I:
        g = pd.DataFrame({"date": P.date, "v": X[c], "x": P.x60}).dropna().groupby(["date", "v"]).x.mean().unstack()
        has = lambda v: v in g.columns and g[v].notna().sum() > 12
        D60[c] = g[1.0] - (g[-1.0] if has(-1.0) else g[0.0]) if has(1.0) else g[0.0] - g[-1.0]
    w = pd.DataFrame(0.0, index=months[months >= sc.WF0], columns=I)
    for t in w.index:
        for c in I:
            z = D60[c][D60[c].index <= t - pd.DateOffset(months=3)].dropna()
            if len(z) >= 24 and abs(z.mean() / (z.std() / np.sqrt(len(z) / 3))) >= 2:
                w.at[t, c] = np.sign(z.mean())
    WTS[0] = {"항목별 넣은 달 비율": {c: round(float((w[c] != 0).mean()), 2) for c in I}, "아무 항목도 못 넣은 달": int((w == 0).all(axis=1).sum()),
              "평균 항목 수": round(float((w != 0).sum(axis=1).mean()), 1), "달": len(w)}
    wr = np.nan_to_num(w.reindex(P.date).to_numpy())
    on = P.date >= sc.WF0
    Ws = pd.Series((np.nan_to_num(X.to_numpy(float)) * wr).sum(1), index=P.index).where(on)
    Wc = pd.Series((np.nan_to_num(C.to_numpy(float)) * wr).sum(1), index=P.index).where(on)
    out = {}
    for nm, s in (("W_C", Wc), ("W_S", Ws + 0.001 * Wc)):
        for H in (20, 60):
            q = pd.DataFrame({"date": P.date, "s": s, "x": P[f"x{H}"], "dead": P.dead}).dropna()
            q["r"] = q.groupby("date").s.rank(pct=True, method="first")
            j = sc.jser(avoid_bottom(s, P, H), H, 11)
            old = sc.jser(sc.views(s, P, on, H)["하위 피하기"], H, 11)
            j["원 코드(동점 = 종목코드 순)"] = {k: old[k] for k in ("앞", "최근", "최근 CI", "판정", "p")}
            j.update({"R 앞": j.pop("앞"), "R 최근": j.pop("최근"), "하위 1/5 중 폐지 종목 비율": round(float(q[q.r <= 0.2].dead.mean()), 4), "전체 중 폐지 종목 비율": round(float(q.dead.mean()), 4)})
            out[f"9.355 {nm} 하위 1/5 피하기 {H}일"] = j
    vb.BLOCK = 20
    return out


# ── 10 – 13 달력 행렬(9.235 · 9.244 · 9.245) ─────────────────────────────
def matrix(S: Src) -> dict:
    """fs.panel 과 같고, 폐지 종목은 멈춘 날을 다음 거래 가격으로(그때까지 못 팜), 폐지 뒤는 마지막 가격으로 채운다. sig = 신호 · 진입할 수 있는 실제 거래일."""
    P = fs.panel()
    c, o, v = P["close"], P["open"], P["vol"]
    sig = c.notna()
    if S.dead:
        C, O, W, G = {}, {}, {}, {}
        for code, b in S.dead.items():
            if (b.index <= S.last[code]).sum() < 400:
                continue
            f = b.close.reindex(c.index).bfill().ffill()
            C[code] = f.where((c.index >= b.index[0]) & (c.index <= b.index[-1]))
            real = b[b.index <= S.last[code]]
            O[code], W[code] = real.open.reindex(c.index), real.volume.reindex(c.index)
            g = real.close.reindex(c.index).notna() & (c.index < S.last[code])
            G[code] = g & S.ok[code].reindex(c.index).fillna(False).astype(bool) if S.sample == "P2" else g
        c, o, v = c.join(pd.DataFrame(C)), o.join(pd.DataFrame(O)), v.join(pd.DataFrame(W))
        sig = sig.join(pd.DataFrame(G)).astype(bool)
    return {"close": c, "open": o, "vol": v, "sig": sig}


def diff_p(a: pd.DataFrame, b: pd.DataFrame, rng) -> float:
    x = pd.concat([a.assign(hi=True), b.assign(hi=False)]).dropna(subset=["R"])
    x = x[x.entry_date >= m.SPLIT]
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    g = x.assign(b=blk).groupby(["b", "hi"]).R.agg(["sum", "size"]).unstack(fill_value=0)
    A = np.c_[g["sum"][True], g["size"][True], g["sum"][False], g["size"][False]].astype(float)
    s = A[rng.integers(0, len(A), (vb.N_BOOT, len(A)))].sum(1)
    with np.errstate(all="ignore"):
        d = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    d = d[np.isfinite(d)]
    return float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / vb.N_BOOT))


def illiq_cells(M: dict, dead: set) -> dict:
    vb.BLOCK = FS_BLOCK
    c, v, sig = M["close"], M["vol"], M["sig"]
    r = c.where(v.notna()).pct_change()                         # 살아 있는 종목은 c 와 같음
    f = c.shift(-20) / c - 1
    f = f.where(sig)
    ex = f.sub(f.mean(axis=1), axis=0) * 100
    ill = (r.abs() / (c * v)).rolling(20, min_periods=15).mean() * 1e9
    idx = c.index
    wk = pd.Series(idx, index=idx)
    wk = wk[(wk >= m.START) & (wk.index < idx[-61])]
    dates = wk.groupby(wk.dt.to_period("W")).first().values
    d = pd.concat([fs.long(ex, dates, "R"), fs.long(ill.where(sig), dates, "ill")], axis=1).reset_index()
    d.columns = ["entry_date", "code", "R", "ill"]
    d = d.dropna(subset=["R"])
    d["reg"], d["sp"], d["dead"] = d.entry_date.map(regime()), 1.0, d.code.isin(dead)
    d["q"] = d.groupby("entry_date").ill.rank(pct=True)
    out = {}
    for rg in ("전체", "횡보·전환"):
        x = d if rg == "전체" else d[d.reg == rg]
        a, b = x[x.q >= 0.8], x[x.q <= 0.2]
        out[f"9.235 ILLIQ 상위 − 하위 20일 · {rg}"] = {**judge_diff(a, b, np.random.default_rng(0)), "p": diff_p(a, b, np.random.default_rng(1)),
                                                 "얇은 쪽 중 폐지 종목 비율": round(float(a.dead.mean()), 4), "표본 중 폐지 종목 월 평균": round(float(x[x.dead].groupby("entry_date").size().mean()), 1) if x.dead.any() else 0}
    vb.BLOCK = 20
    return out


def fs_cells(M: dict, dead: set) -> dict:
    read = lambda root: pd.read_csv(root / "_dart" / "fs_full.csv", dtype={"stock_code": str, "rcept_dt": str})
    raw = pd.concat([read(DATA)] + ([read(DEL)] if dead else []))
    d = vf.scores(raw)
    c, o, sig = M["close"].to_numpy(), M["open"].to_numpy(), M["sig"].to_numpy()
    idx, cols = M["close"].index, {k: i for i, k in enumerate(M["close"].columns)}
    rows = []
    for x in d.itertuples():
        e = nxt(idx, pd.to_datetime(x.rcept_dt, format="%Y%m%d"))
        j = cols.get(x.stock_code)
        if j is None or e + 119 >= len(idx) or not (sig[e, j] or x.stock_code not in dead):
            continue
        rows.append({"code": x.stock_code, "form_year": idx[e].year, "e": e, "F": int(x.F), "accr": x.accr, "r": c[e + 119, j] / o[e, j] - 1})
    ev = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = {e: float(np.nanmean(np.where(sig[e], c[e + 119] / o[e] - 1, np.nan))) for e in ev.e.unique()}
    ev["R"] = (ev.r - ev.e.map(mean)) * 100
    ev = ev[ev.form_year >= 2016]
    ev["acc_p"] = ev.groupby("form_year").accr.rank(pct=True)
    out = {}
    for nm, a, b in (("9.244 F 높음 − 낮음 120일", ev[ev.F >= 8], ev[ev.F <= 3]), ("9.245 발생액 하위 − 상위 120일", ev[ev.acc_p <= 0.2], ev[ev.acc_p >= 0.8])):
        dd = (a.groupby("form_year").R.mean() - b.groupby("form_year").R.mean()).dropna()
        y = year_ci(dd.tolist(), np.random.default_rng(0))
        z = dd.to_numpy()
        bs = z[np.random.default_rng(1).integers(0, len(z), (vb.N_BOOT, len(z)))].mean(1)
        e_, r_ = float(dd[dd.index <= 2021].mean()), float(dd[dd.index >= 2022].mean())
        ok = y["CI"][0] > 0 and y["양 횟수"] >= 8 and e_ > 0 and r_ > 0
        out[nm] = {"R 앞": round(e_, 2), "R 최근": round(r_, 2), "평균": y["평균"], "CI": y["CI"], "양 횟수": f"{y['양 횟수']}/{y['n']}", "판정": "검증됨" if ok else "아님",
                   "p": float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / vb.N_BOOT)), "n": [len(a), len(b)], "폐지 종목 n": [int(a.code.isin(dead).sum()), int(b.code.isin(dead).sum())],
                   "형성 n · 폐지": [len(ev), int(ev.code.isin(dead).sum())], "해별": {int(k): round(float(v), 1) for k, v in dd.items()}}
    return out


# ── 실행 ─────────────────────────────────────────────────────────────
def event_cells(S: Src) -> dict:
    vb.BLOCK = 20
    rng = lambda: np.random.default_rng(0)
    fr = lambda x: x.sort_values(["entry_date", "code"]).reset_index(drop=True)
    ev, bo = fr(fail_events(S)), fr(breakout_events(S))
    ev.to_pickle(PARTS / f"fail_{S.sample}_{S.mode}.pkl")
    bo.to_pickle(PARTS / f"breakout_{S.sample}_{S.mode}.pkl")

    def rp(x):
        s = x[x.entry_date >= m.SPLIT]
        return boot_p(pd.Series(s.R.to_numpy(), index=pd.DatetimeIndex(s.entry_date)), np.random.default_rng(1))

    def dead(x):
        z = x[x.dead]
        r = z[z.entry_date >= m.SPLIT]
        return {"n 앞/최근": [int(len(z) - len(r)), int(len(r))], "R 앞": round(float(z[z.entry_date < m.SPLIT].R.mean()), 2) if len(z) > len(r) else None,
                "R 최근": round(float(r.R.mean()), 2) if len(r) else None, "승률": round(float((z.R > 0).mean()), 2) if len(z) else None}
    dn = ev[ev.mass & (ev.reg == "하락장")]
    return {"1 하락장 대량 복귀일 가짜 이탈": {**judge(dn, rng()), "p": rp(dn), "폐지 사건": dead(dn)},
            "2 대량 복귀일 − 그 밖의 날(횡보 · 하락)": {**judge_diff(ev[ev.mass], ev[~ev.mass], rng()), "p": diff_p(ev[ev.mass], ev[~ev.mass], np.random.default_rng(1)),
                                            "폐지 사건": {"대량일": dead(ev[ev.mass]), "그 밖": dead(ev[~ev.mass])}},
            "_대량 복귀일 전체(횡보 · 하락) 서술": {**judge(ev[ev.mass], rng()), "폐지 사건": dead(ev[ev.mass])},
            "3 상승장 RS 70 돌파(30일선)": {**judge(bo, rng()), "p": rp(bo), "폐지 사건": dead(bo)}}


FS_BLOCK = 20
WTS = [None]                                                   # 걷는 앞이 넣은 항목(서술)


def run(sample: str, mode: str) -> dict:
    PARTS.mkdir(parents=True, exist_ok=True)
    S = Src(sample, mode)
    only = _sys.argv[3] if len(_sys.argv) > 3 else ""
    out, dead = {}, set(S.dead)
    if only in ("", "event"):
        out.update(event_cells(S))
    if only in ("", "month"):
        P = month_panel(S)
        P.to_pickle(PARTS / f"month_{sample}_{mode}.pkl")
        out.update(avoid_cells(P))
        out.update(combo_cells(P))
        out["_걷는 앞 항목"] = WTS[0]
        out["_월 폐지 종목 수"] = round(float(P[P.dead].groupby("date").size().reindex(P.date.unique(), fill_value=0).mean()), 1)
    if only in ("", "matrix"):
        M = matrix(S)
        out.update(illiq_cells(M, dead))
        out.update(fs_cells(M, dead))
    (PARTS / f"cells_{sample}_{mode}_{only or 'all'}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in out.items():
        print(k, v, flush=True)
    return out


def report() -> int:
    runs = {f"{s}_{k}": {} for s, k in (("P0", "in"), ("P1", "in"), ("P1", "ex"), ("P2", "in"), ("P2", "ex"))}
    for key, cells in runs.items():
        for part in ("event", "month", "matrix"):
            cells.update(json.loads((PARTS / f"cells_{key}_{part}.json").read_text(encoding="utf-8")))
        real = [c for c in cells if not c.startswith("_")]
        for c, q in zip(real, bh([cells[c].get("p") for c in real])):
            cells[c]["q"] = q
    rows = []
    for c in (x for x in runs["P0_in"] if not x.startswith("_")):
        for key, cells in runs.items():
            v = cells[c]
            rows.append({"칸": c, "표본": key, "앞": v.get("R 앞", v.get("앞")), "최근": v.get("R 최근", v.get("최근")), "CI": v.get("최근 CI", v.get("CI")),
                         "판정": v["판정"], "p": v.get("p"), "q": v.get("q")})
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "delisted_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "delisted.json").write_text(json.dumps({"칸": runs, "정리매매": liquidation_table()}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(d.to_string())
    print(json.dumps(liquidation_table(), ensure_ascii=False, indent=1))
    return 0


def liquidation_table() -> dict:
    """정리매매 유무별 수 · 정리매매 수익 · 폐지 전 1년 수익(서술)."""
    r = []
    for code in pd.read_csv(DEL / "list.csv", dtype=str).code:
        b = Src.raw_dead(code)
        if b is None:
            continue
        k = liquidation(b)
        c = b.close.to_numpy()
        r.append({"liq": k > 0, "ret": c[-1] / c[-k - 1] - 1 if 0 < k < len(c) else np.nan, "y1": c[-1] / c[-min(250, len(c))] - 1, "n": len(c)})
    d = pd.DataFrame(r)
    q = lambda s: [round(float(v), 3) for v in s.dropna().quantile([0.25, 0.5, 0.75])]
    return {"일봉 있는 종목": len(d), "정리매매 있음": int(d.liq.sum()), "정리매매 없음": int((~d.liq).sum()), "정리매매 수익 25 · 50 · 75%": q(d.ret),
            "정리매매 수익 −30% 이하": int((d.ret <= -0.3).sum()), "마지막 1년 수익 25 · 50 · 75% 있음": q(d[d.liq].y1), "없음": q(d[~d.liq].y1)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        raise SystemExit(report())
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
