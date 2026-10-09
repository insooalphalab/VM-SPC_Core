"""오늘의 후보 — 검증용 791종목(센서 · 코스피 1–400 · 코스닥 1–200 · 관심)에서 **현재 장세의 전략표(PLAYBOOK)** 에 맞는 규칙이 오늘 종가로 충족된 종목.

장세(render_risk.market_state: 상승장 / 횡보·전환 / 하락장, 검증이력 9.37~9.40)가 바뀌면 전략표의 해당 줄이 자동으로 쓰인다.
전략을 추가·교체할 때는 finder 함수 하나와 PLAYBOOK 한 줄만 고치면 된다. 목록마다 상위 PICK개를 관심 종목 페이지와
같은 양식으로 results/scenario/screen.html 에 만든다. 추천이 아니라 규칙 충족 목록이다.

  python scenario/screen.py            # 일봉 갱신 포함(첫 실행은 비센서 종목 5년치 수집으로 수 분)
  python scenario/screen.py --no-fetch
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "dart_events", _ROOT / "stock_track", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import html
import io
import json
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import requests

import render_risk as rr
from box_rules import BOX, EXIT_MA, t2_flags
from v2_compression import compression_frame, current_state
from v2_config import results_dir

MASTER_URL = "https://new.real.download.dws.co.kr/common/master/kospi_code.mst.zip"
MASTER = _ROOT / "state" / "kospi_code_master.txt"
TOP_N, PICK = 200, 5
LIMIT_UP = 0.29     # 돌파일 상승률 ≥ 29% = 상한가 돌파 — 경고 칩만(9.134 아님 · 사용자 결정: 기대값 ≈ 0, 손실 시 −16%)
HOT_MARGIN = 0.04    # 돌파일 종가가 상단 +4% 넘게 마감 = 과열 표시(9.67, 방향만 일치 → 약함 근거로 표시만)
WIDE_BOX = 0.204     # 30일 박스 폭(H ÷ L − 1) 상승장 돌파 상위 1/3 경계 — 최근경향(9.85)
RS_CUT = 0.70        # 돌파 목록은 RS 등급 70 이상만(9.62: 상승장 +0.27R vs 나머지 +0.06R, 2021 이후 차이 +0.32R)
MASS_SECTORS = 20    # 대량 복귀일 = 그날 가짜 이탈 복귀가 나온 섹터 ≥ 20(9.152 검증됨, 복귀일 종가 기준 집계 9.153). 그 밖의 날은 −0.04R이라 매수 없음
MIN_DEPTH, MAX_STAY, RECOVER_DAYS = 0.035, 3, 5   # 9.152 사건 정의와 같게: 첫 이탈 · 깊이 3.5%↑ · 이탈 후 3일 안 복귀
DUMP_BASE = 20       # 투매 배수 = 이탈 ~ 복귀 최대 일거래량 ÷ 이탈 전 20거래일 평균(9.216: 응축 평균 대비가 가장 안정, 순위 상관 +0.13 / +0.16)
DUMP_HIGH, DUMP_DRY = 2.12, 1.0   # 2.12배 = 9.216 앞 기간 상위 1/3 경계 · 1배 미만 = 거래량 없는 이탈(9.215 승률 27–29%, 가장 나쁨)
SQ_SHRINK, SQ_LAG = 0.7, 20       # 박스 응축 = 이탈일 30일 박스 폭 ≤ 20거래일 전 폭의 70%(9.200 B) — 9.39의 변동성 응축과 다른 정의


# ── 규칙(finder): (bars, 오늘 시나리오 상태) → {"t2", "score", "why", "info"…} 또는 None. score 가 클수록 위 ─────────
WEAK_CLOSE = 0.70    # 복귀 캔들 종가 위치 < 0.70 = "턱걸이 복귀"(9.46, 진입 직후 휩쏘 5~12%p 많음)


def close_pos(bars, i: int) -> float | None:
    h, l, c = (float(bars[k].iloc[i]) for k in ("high", "low", "close"))
    return (c - l) / (h - l) if h > l else None


def failure_entry(bars, st):
    """가짜 이탈: 오늘 하단 위로 복귀 → 내일 시가 진입. 순위 = T² 동반 먼저, 이탈 깊이(9.35 방향 일관)."""
    if st.get("kind") == "failure" and st["status"] == "진입 신호":
        d = 1 - st["stop"] / st["L"]
        c = float(bars["close"].iloc[-1])
        return {"t2": st["t2"], "score": d, "depth": d, "tgt_pct": st["H"] / c - 1, "cpos": close_pos(bars, -1), "stop_pct": 1 - st["stop"] / c,
                "rec_day": f"{bars.index[-1]:%Y-%m-%d}",
                "why": f"{'T² 동반 · ' if st['t2'] else ''}이탈 깊이 {d:.1%} · 손절 {st['stop']:,.0f} · 목표 {st['H']:,.0f}",
                "info": f"종가 {c:,.0f} · 손절 {st['stop']:,.0f} · 목표 {st['H']:,.0f}"}


def breakout_first(bars, st):
    """추세 추종 돌파: 오늘 박스 상단 첫 돌파 마감 → 내일 시가, 손절 오늘 종가 − 1ATR, 30일선 이탈 마감까지(최대 120일) 보유(9.68·9.72 · 청산선 9.251)."""
    c, h, l = (bars[k].to_numpy(float) for k in ("close", "high", "low"))
    H, prevH = h[-BOX - 1:-1].max(), h[-BOX - 2:-2].max()
    if not (c[-1] > H and c[-2] <= prevH):
        return None
    tr = np.maximum(h[-14:] - l[-14:], np.maximum(abs(h[-14:] - c[-15:-1]), abs(l[-14:] - c[-15:-1])))
    stop = c[-1] - tr.mean()
    width = H / l[-BOX - 1:-1].min() - 1
    return {"t2": False, "score": float(width > WIDE_BOX) - (c[-1] / H - 1), "margin": c[-1] / H - 1, "width": width, "kind": "breakout",
            "limit_up": c[-1] / c[-2] - 1 >= LIMIT_UP, "b_day": bars.index[-1], "info": f"종가 {c[-1]:,.0f} · 손절 {stop:,.0f} · 30일선 이탈 시 정리",
            "why": f"상단 {H:,.0f} 첫 돌파 · 손절 {stop:,.0f} · 30일선 이탈까지 보유"}


def retest_entry(bars, st):
    """돌파 리테스트(9.18 규칙): 되밀림 후 중간선 위 마감 → 내일 시가."""
    if st.get("kind") == "retest" and st["status"] == "진입 신호":
        return {"t2": False, "score": float(bars["close"].iloc[-1]) / st["H"] - 1, "kind": "retest",
                "info": f"손절 {st['stop']:,.0f} · 목표 {st['H'] + (st['H'] - st['L']):,.0f}", "why": f"리테스트 확인 · 손절 {st['stop']:,.0f}"}


RECENT = 5      # 최근 며칠 안에 신호가 났고 아직 살아 있는 거래까지 본다


def failure_recent(bars, st):
    """가짜 이탈: 최근 RECENT일 안에 복귀(진입 신호)했고 아직 손절·목표 전. 순위 = T² 동반, 진입가에서 덜 올라간 순."""
    if st.get("kind") != "failure" or st["status"] != "진행 중":
        return None
    c = bars["close"].to_numpy(float)
    b = int(bars.index.get_loc(st["b_date"]))
    rec = next(k for k in range(b + 1, len(c)) if c[k] > st["L"])
    if len(c) - 1 - rec > RECENT:
        return None
    gain = c[-1] / st["entry"] - 1
    return {"t2": st["t2"], "score": -gain, "depth": 1 - st["stop"] / st["L"], "tgt_pct": st["H"] / c[-1] - 1, "cpos": close_pos(bars, rec),
            "stop_pct": 1 - st["stop"] / c[-1],
            "rec_day": f"{bars.index[rec]:%Y-%m-%d}",
            "info": f"{bars.index[rec]:%m/%d} 복귀 · 매수가 {st['entry']:,.0f} → {gain:+.1%} · 손절 {st['stop']:,.0f} · 목표 {st['H']:,.0f}",
            "why": f"{bars.index[rec]:%m/%d} 복귀 · 규칙상 매수가 {st['entry']:,.0f} → 지금 {gain:+.1%} · 손절 {st['stop']:,.0f} · 목표 {st['H']:,.0f}"}


def breakout_recent(bars, st):
    """돌파: 최근 RECENT일 안(오늘 제외) 첫 돌파, 그 뒤 손절(돌파일 종가 − 1ATR) 안 닿고 30일선 위 유지. 순위 = 돌파선에서 덜 올라간 순."""
    c, h, l = (bars[k].to_numpy(float) for k in ("close", "high", "low"))
    n = len(c)
    ma_x = pd.Series(c).rolling(EXIT_MA).mean().to_numpy()
    for t in range(n - 2, n - 2 - RECENT, -1):
        H, prevH = h[t - BOX:t].max(), h[t - BOX - 1:t - 1].max()
        if c[t] > H and c[t - 1] <= prevH:
            tr = np.maximum(h[t - 13:t + 1] - l[t - 13:t + 1],
                            np.maximum(abs(h[t - 13:t + 1] - c[t - 14:t]), abs(l[t - 13:t + 1] - c[t - 14:t])))
            stop = c[t] - tr.mean()
            if l[t + 1:].min() <= stop or (c[t + 1:] < ma_x[t + 1:]).any():
                return None
            gain = c[-1] / H - 1
            width = H / l[t - BOX:t].min() - 1
            return {"t2": False, "score": float(width > WIDE_BOX) - gain, "margin": c[t] / H - 1, "width": width, "kind": "breakout",
                    "limit_up": c[t] / c[t - 1] - 1 >= LIMIT_UP, "stop_pct": 1 - stop / c[-1], "b_day": bars.index[t],
                    "info": f"{bars.index[t]:%m/%d} 돌파 · 상단 대비 {gain:+.1%} · 손절 {stop:,.0f} · 30일선 이탈 시 정리",
                    "why": f"{bars.index[t]:%m/%d} 첫 돌파 · 상단 {H:,.0f} 대비 지금 {gain:+.1%} · 손절 {stop:,.0f} · 30일선 이탈까지 보유"}
    return None


_OP = None


def earnings_fresh(code: str, bars) -> bool:
    """최근 6일 안 돌파일이 실적 좋은 정기보고서(영업이익 YoY ≥ +20% 또는 흑자 전환) 접수 뒤 0–5거래일 안인가(9.124: 두 기간 같은 방향 → 약함 칩)."""
    global _OP
    try:
        if _OP is None:
            from client import dart_dir
            from growth import table
            _OP = table(pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str}), "op")
        ot = _OP.get(code)
        if ot is None:
            return False
        h, c = bars["high"].to_numpy(float), bars["close"].to_numpy(float)
        n = len(c)
        for t in range(n - 1, n - 7, -1):
            H, pH = h[t - BOX:t].max(), h[t - BOX - 1:t - 1].max()
            if not (c[t] > H and c[t - 1] <= pH):
                continue
            known = ot[ot.rcept <= bars.index[t]]
            if known.empty:
                return False
            k = int(known.index.max())
            cur, prev = known.at[k, "value"], known["value"].get(k - 4)
            good = pd.notna(cur) and prev is not None and pd.notna(prev) and cur > 0 and (prev <= 0 or cur / prev - 1 >= 0.20)
            return bool(good and t - bars.index.searchsorted(known.at[k, "rcept"]) <= 5)
    except Exception as e:
        print(f"실적 공시 판정 생략 {code}: {e}", file=sys.stderr)
    return False


def cup_handle(bars) -> bool:
    """최근 6일 안 돌파일이 룰북 컵앤핸들 손잡이 고점 돌파였는가(9.115: 상승장 검증됨, 현행 돌파 대비 두 기간 같은 방향 → 약함 칩)."""
    try:
        import validate_base_patterns as vbp
        s = vbp.S(bars[(bars[["open", "high", "low", "close", "volume"]] > 0).all(axis=1)])
        n = len(s.c)
        for t in range(n - 1, n - 7, -1):
            bp = vbp.bp_cup(s, t)
            if bp is not None and s.c[t] > bp >= s.c[t - 1]:
                return True
    except Exception as e:
        print(f"컵앤핸들 판정 생략: {e}", file=sys.stderr)
    return False


_FUNDA = None


def pbr_low(code: str, bars, b_date) -> bool | None:
    """이탈일 PBR(종가 ÷ 공시일 기준 자본)이 자기 직전 1,250거래일 중 하위 10%인가(9.121: 횡보 · 하락장 가짜 이탈 최근경향 → 별 반 개). 자료 없으면 None."""
    global _FUNDA
    try:
        if _FUNDA is None:
            from client import dart_dir
            from valuation import stock_fundamentals
            fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
            _FUNDA = stock_fundamentals(fin)
        from valuation import _asof
        f = _FUNDA.get(code, {})
        if "eq" not in f:
            return None
        eq = _asof(f["eq"], "equity", bars.index)
        ser = bars["close"] / eq.where(eq > 0)
        i = bars.index.get_loc(b_date)
        w = ser.iloc[max(0, i - 1250):i + 1].dropna()
        if len(w) < 250 or pd.isna(ser.iloc[i]):
            return None
        return bool((w <= ser.iloc[i]).mean() <= 0.10)
    except Exception as e:
        print(f"PBR 밴드 생략 {code}: {e}", file=sys.stderr)
        return None


def rs_raw(bars) -> float | None:
    """오닐식 가중 상대강도 0.4·r63 + 0.2·r126 + 0.2·r189 + 0.2·r252 (9.62). 순위는 scan 에서 후보 종목 전체 안의 백분위."""
    c = bars["close"].to_numpy(float)
    if len(c) < 253:
        return None
    r = lambda k: c[-1] / c[-1 - k] - 1
    return 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)


def program_z(code: str, bars, b_date) -> float | None:
    """이탈일 프로그램 순매수 비중(÷ 거래대금)의 직전 60일 대비 z(9.79 승률 모형 변수). 자료 없으면 None → 모형 평균값."""
    try:
        from collect_program import load_program
        from validate_program_shock import share_z
        prog = load_program(code)
        if prog is None or prog.empty:
            return None
        z = share_z(bars, prog)[bars.index.get_loc(b_date)]
        return float(z) if np.isfinite(z) else None
    except Exception:
        return None


def dump_mult(bars, b_date, rec_day: str) -> float | None:
    """이탈일 ~ 복귀일 최대 일거래량 ÷ 이탈 전 20거래일 평균 일거래량."""
    v = bars["volume"].to_numpy(float)
    bb, r = int(bars.index.get_loc(b_date)), int(bars.index.searchsorted(pd.Timestamp(rec_day)))
    base = v[bb - DUMP_BASE:bb].mean() if bb >= DUMP_BASE else np.nan
    return float(v[bb:r + 1].max() / base) if base > 0 and r >= bb else None


def box_squeezed(bars, b_date) -> bool:
    """이탈일에 알려진 30일 박스 폭이 20거래일 전 폭의 70% 이하인가(9.200 B)."""
    H = bars["high"].rolling(BOX).max().shift(1)
    L = bars["low"].rolling(BOX).min().shift(1)
    W = (H / L - 1).to_numpy()
    bb = int(bars.index.get_loc(b_date))
    return bool(bb >= SQ_LAG and np.isfinite(W[bb]) and np.isfinite(W[bb - SQ_LAG]) and W[bb] <= SQ_SHRINK * W[bb - SQ_LAG])


def observe(code: str, bars) -> dict | None:
    """평소 날 관찰(관찰용 · 거래 규칙 아님): 9.152 사건 정의(첫 종가 이탈 · 깊이 3.5%↑ · 3일 안 복귀)로 최근 RECENT일 안 복귀했고
    아직 손절 · 목표 · 20일 전인 사건 중, 이탈일 박스 응축(9.200 B)이고 ① 이탈일 T²(9.207, 재판정 대기) 또는
    ② PBR 5년 하단 + 투매 2.12배 이상(9.215 · 9.216, 사후 선택 칸). 대량 복귀일 여부는 scan 에서 거른다.
    rr.active_state 는 가장 최근 이탈일을 잡아 검증 사건(첫 이탈일)과 어긋날 수 있어 따로 판정한다."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    H = bars["high"].rolling(BOX).max().shift(1).to_numpy()
    L = bars["low"].rolling(BOX).min().shift(1).to_numpy()
    n = len(c)
    for bb in range(n - 2, max(1, n - RECENT - 1 - RECOVER_DAYS) - 1, -1):
        if not (np.isfinite(L[bb]) and np.isfinite(L[bb - 1]) and c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
            continue
        r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER_DAYS, n)) if c[k] > L[bb]), None)
        if r is None or r < n - 1 - RECENT or r - bb > MAX_STAY:
            continue
        stop, tgt = float(l[bb:r + 1].min()), float(H[bb])
        depth = 1 - stop / L[bb]
        if depth < MIN_DEPTH or not box_squeezed(bars, bars.index[bb]):
            return None
        if r < n - 1 and (not stop < o[r + 1] < tgt or rr._open_trade(o, h, l, c, r + 1, stop, tgt) is None):
            return None
        t2 = bool(t2_flags(bars)[bb])
        rec_day = f"{bars.index[r]:%Y-%m-%d}"
        vm = dump_mult(bars, bars.index[bb], rec_day)
        pb = pbr_low(code, bars, bars.index[bb])
        why = [w for w, ok in (("응축 · T²", t2), ("응축 · 저평가 · 투매", bool(pb) and vm is not None and vm >= DUMP_HIGH)) if ok]
        if not why:
            return None
        when = "오늘 복귀 → 내일 시가" if r == n - 1 else f"{bars.index[r]:%m/%d} 복귀 · 매수가 {o[r + 1]:,.0f} → {c[-1] / o[r + 1] - 1:+.1%}"
        return {"t2": t2, "depth": depth, "star": "★" if depth >= FULL_STAR else "☆", "rec_day": rec_day, "vmult": vm, "stop_pct": 1 - stop / c[-1], "pbr_low": pb, "obs_why": " / ".join(why), "squeeze": True,
                "info": f"{bars.index[bb]:%m/%d} 이탈 · {when} · 손절 {stop:,.0f} · 목표 {tgt:,.0f}",
                "chart": obs_chart(bars, bb, r, stop, tgt, t2, vm)}
    return None


def obs_chart(bars, bb: int, r: int, stop: float, tgt: float, t2: bool, vm: float | None) -> str:
    """관찰 이유를 한 장으로: 20일 전 박스(점선) → 이탈 직전 박스(응축) · 이탈 ▼ · 복귀 ▲ · T² · 손절 · 목표 · 투매 거래량."""
    s = max(0, bb - BOX - SQ_LAG)
    d = bars.iloc[s:]
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n, b, rr_ = len(d), bb - s, r - s
    Hn, Ln = h[b - BOX:b].max(), l[b - BOX:b].min()
    p0 = b - SQ_LAG
    Hp, Lp = h[max(p0 - BOX, 0):p0].max(), l[max(p0 - BOX, 0):p0].min()
    W, Hh, padl, padr, padt, vh = 360, 210, 4, 62, 14, 46
    py = Hh - vh - 18
    lo, hi = min(l.min(), stop, Lp) * 0.985, max(h.max(), tgt, Hp) * 1.015
    y = lambda p: padt + (hi - p) / (hi - lo) * (py - padt)
    cw = (W - padl - padr) / n
    x = lambda i: padl + (i + 0.5) * cw
    xl = lambda i: padl + i * cw
    g = [f'<rect x="{xl(max(p0 - BOX, 0)):.1f}" y="{y(Hp):.1f}" width="{(p0 - max(p0 - BOX, 0)) * cw:.1f}" height="{y(Lp) - y(Hp):.1f}" class="ob-box0"/>',
         f'<rect x="{xl(b - BOX):.1f}" y="{y(Hn):.1f}" width="{BOX * cw:.1f}" height="{y(Ln) - y(Hn):.1f}" class="ob-box"/>',
         f'<text x="{xl(b - BOX) + 2:.1f}" y="{y(Hn) - 3:.1f}" class="ob-t">박스 폭 {Hp / Lp - 1:.0%} → {Hn / Ln - 1:.0%}</text>']
    for i in range(n):
        cls = "ob-up" if c[i] >= o[i] else "ob-dn"
        top, bot = y(max(o[i], c[i])), y(min(o[i], c[i]))
        g.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(h[i]):.1f}" y2="{y(l[i]):.1f}" class="{cls}"/>'
                 f'<rect x="{x(i) - cw * 0.35:.1f}" y="{top:.1f}" width="{cw * 0.7:.1f}" height="{max(bot - top, 0.8):.1f}" class="{cls}"/>')
    for p, lab, cls in ((stop, f"손절 {stop:,.0f}", "ob-st"), (tgt, f"목표 {tgt:,.0f}", "ob-tg")):
        g.append(f'<line x1="{xl(b):.1f}" x2="{W - padr:.1f}" y1="{y(p):.1f}" y2="{y(p):.1f}" class="{cls}"/>'
                 f'<text x="{W - padr + 3:.1f}" y="{y(p) + 3:.1f}" class="ob-t">{lab}</text>')
    g.append(f'<text x="{x(b):.1f}" y="{y(h[b]) - 4:.1f}" class="ob-mk dn" text-anchor="middle">▼이탈</text>'
             f'<text x="{x(rr_):.1f}" y="{y(l[rr_]) + 11:.1f}" class="ob-mk up" text-anchor="middle">▲복귀</text>')
    if t2:
        g.append(f'<circle cx="{x(b):.1f}" cy="{y((o[b] + c[b]) / 2):.1f}" r="{max(cw, 5):.1f}" class="ob-t2"/>')
    vtop, vbot = Hh - vh - 4, Hh - 14
    vmax = v.max() if v.max() > 0 else 1
    yv = lambda q: vbot - (vbot - vtop) * min(q / vmax, 1)
    k = b + int(np.argmax(v[b:rr_ + 1]))
    for i in range(n):
        g.append(f'<rect x="{x(i) - cw * 0.35:.1f}" y="{yv(v[i]):.1f}" width="{cw * 0.7:.1f}" height="{vbot - yv(v[i]):.1f}" '
                 f'class="ob-v{" hot" if i == k else ""}"/>')
    avg = v[max(b - DUMP_BASE, 0):b].mean()
    g.append(f'<line x1="{xl(max(b - DUMP_BASE, 0)):.1f}" x2="{xl(rr_ + 1):.1f}" y1="{yv(avg):.1f}" y2="{yv(avg):.1f}" class="ob-avg"/>'
             f'<text x="{W - padr + 3:.1f}" y="{yv(avg) + 3:.1f}" class="ob-t">20일 평균</text>')
    if vm is not None:
        g.append(f'<text x="{x(k):.1f}" y="{yv(v[k]) - 3:.1f}" class="ob-t{" hot" if vm >= DUMP_HIGH else ""}" text-anchor="middle">투매 {vm:.1f}배</text>')
    g.append(f'<text x="{padl}" y="{Hh - 2}" class="ob-ax">{d.index[0]:%m/%d}</text>'
             f'<text x="{W - padr}" y="{Hh - 2}" class="ob-ax" text-anchor="end">{d.index[-1]:%m/%d}</text>')
    return f'<svg viewBox="0 0 {W} {Hh}" class="ob-svg" role="img" aria-label="관찰 이유 차트">{"".join(g)}</svg>'


def not_compressed(bars) -> bool:
    cs = current_state(compression_frame(bars))
    return not (cs and cs["compressed"])


def recoveries(bars) -> list[str]:
    """최근 RECENT+1거래일 안에 9.152 사건 정의대로 박스 하단에 복귀한 날."""
    c, l = bars["close"].to_numpy(float), bars["low"].to_numpy(float)
    L = bars["low"].rolling(BOX).min().shift(1).to_numpy()
    n, out = len(c), []
    for bb in range(max(1, n - RECENT - 1 - RECOVER_DAYS), n - 1):
        if not (np.isfinite(L[bb]) and np.isfinite(L[bb - 1]) and c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
            continue
        r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER_DAYS, n)) if c[k] > L[bb]), None)
        if r is not None and r >= n - 1 - RECENT and r - bb <= MAX_STAY and 1 - l[bb:r + 1].min() / L[bb] >= MIN_DEPTH:
            out.append(f"{bars.index[r]:%Y-%m-%d}")
    return out


MASS_PATH = results_dir() / "scenario" / "mass_days.json"


def recovery_breadth(rec: dict[str, set]) -> dict:
    """날짜별 복귀 종목 수 · 섹터 수(9.136 매핑: ETF 기준은 ETF, 나머지는 업종)와 대량 복귀일 기록."""
    try:
        import sector_map
        from validate_industry_action import sectors
        m, ind = sector_map.load(), sectors()
    except Exception as e:
        print(f"섹터 매핑 생략: {e}", file=sys.stderr)
        m, ind = {}, {}
    key = lambda c: f"E{m[c]['key']}" if m.get(c) and m[c]["basis"] == "ETF" else ind.get(c, c)
    days = {d: {"n": len(cs), "sectors": len({key(c) for c in cs})} for d, cs in sorted(rec.items())}
    mass = [d for d, v in days.items() if v["sectors"] >= MASS_SECTORS]
    try:                                                     # 2016~ 과거분은 9.153에서 같은 방식으로 세어 채워 둠
        hist = json.loads(MASS_PATH.read_text(encoding="utf-8"))
    except Exception:
        hist = []
    hist = sorted(set(hist) | set(mass))
    MASS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MASS_PATH.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
    return {"days": days, "mass": mass, "last": hist[-1] if hist else None}


# ── 장세별 전략표 — 검증이력 근거와 함께. 새 전략이 검증되면 여기 한 줄 ─────────────────────────────
PLAYBOOK = {
    "상승장": {"strategy": "돌파", "why": "상승장 RS 70↑ 돌파: 승률 20% · +0.35R · ×1.4, 30일선까지 보유 — 자주 작게 지고 가끔 크게 번다(9.62·9.72), 리테스트 방향 일치(9.38)",
              "lists": [("돌파 완료(오늘 종가) → 내일 시가 매수", breakout_first), ("최근 5일 안 돌파 완료 · 아직 유효 → 지금 가격 매수 가능", breakout_recent),
                        ("리테스트 확인 완료(오늘 종가) → 내일 시가 매수", retest_entry)], "filter": None},
    "횡보·전환": {"strategy": "대량 복귀일 가짜 이탈 (관찰용 · 거래 규칙 아님)", "why": "횡보·전환만 따로는 증거 부족 — 최근 +0.93R이나 5주치, 앞 +0.06R, 2022년 −0.63R · 승률 13%(9.147 · 9.166). 하락장 포함 합산에서만 +0.57R",
                "lists": [("대량 복귀일 복귀(오늘 종가) · 관찰", failure_entry), ("최근 5일 안 대량 복귀일 복귀 · 관찰", failure_recent)], "filter": None},
    "하락장": {"strategy": "대량 복귀일 가짜 이탈 (응축 종목 제외)", "why": "대량 복귀일(복귀 섹터 ≥ 20) 후보 +0.56R · 승률 58%, 그 밖의 날 −0.04R · 33%(2021-06 이후, 9.152 · 9.153) · 응축 종목 제외(9.39)",
              "lists": [("대량 복귀일 복귀(오늘 종가) → 내일 시가 매수", failure_entry), ("최근 5일 안 대량 복귀일 복귀 · 아직 유효", failure_recent)], "filter": not_compressed},
}


def sector_cobreak(items: list[dict], closes: dict) -> None:
    """돌파 후보에 섹터 동반 여부를 붙인다(9.137, 약함): 돌파일 ±3거래일 안에 그 종목의 섹터 단위도 30일 박스 첫 돌파.
    섹터 단위 = state/sector_map.json — ETF 기준이면 그 ETF 일봉(고가 박스), 섹터 기준이면 같은 업종 종목 같은 비중 종가 지수(종가 박스)."""
    try:
        import sector_map
        from v2_config import LONG_HISTORY
        from v2_datastore import load_bars
        smap = sector_map.load()
    except Exception as e:
        print(f"섹터 동반 생략: {e}", file=sys.stderr)
        return
    cache = {}

    def first_breaks(key, basis):
        if (basis, key) in cache:
            return cache[(basis, key)]
        out = None
        if basis == "ETF":
            b = load_bars(LONG_HISTORY, key)
            if b is not None and len(b) > BOX + 60:
                h, c = b["high"], b["close"]
                out = (b.index, c.to_numpy(), h.rolling(BOX).max().shift(1).to_numpy())
        else:
            mem = [k for k in closes if SECTOR_OF.get(k) == key]          # 9.136처럼 그 업종 검증용 종목 전부
            if len(mem) >= 5:
                r = pd.DataFrame({k: closes[k].pct_change() for k in mem}).sort_index()
                r = r.loc[r.notna().sum(axis=1) >= 5].mean(axis=1).fillna(0)
                c = (1 + r).cumprod()
                out = (c.index, c.to_numpy(), c.rolling(BOX).max().shift(1).to_numpy())
        if out is not None:
            idx, c, H = out
            brk = (c > H) & ~(np.r_[False, c[:-1] > H[:-1]])
            out = (idx, brk)
        cache[(basis, key)] = out
        return out

    for x in items:
        v = smap.get(x["code"])
        if x.get("kind") != "breakout" or not v or x.get("b_day") is None:
            continue
        u = first_breaks(v["key"], v["basis"])
        if u is None:
            continue
        idx, brk = u
        k = int(idx.searchsorted(x["b_day"]))
        x["sector"] = ("ETF 기준 " if v["basis"] == "ETF" else "섹터 기준 ") + v["label"]
        x["co"] = bool(brk[max(k - 3, 0):k + 4].any())


SECTOR_OF: dict = {}       # 종목 → 거래소 업종 키(섹터 기준 지수 구성용) — scan()에서 채움


def universe() -> list[tuple[str, str]]:
    """검증용 종목(universe_all.validation_codes, 약 790) 중 지금 상장된 보통주 (코드, 이름) — 검증 범위와 같게(2026-10-03 사용자 결정, 전에는 코스피 시총 상위 200)."""
    from universe_all import all_common_stocks, validation_codes
    names = {c: n for c, n, _ in all_common_stocks()}
    return [(c, names[c]) for c in validation_codes() if c in names]


def universe_kospi200() -> list[tuple[str, str]]:
    """(예전 방식) KIS 코스피 마스터(7일마다 새로 받음)에서 보통주 시총 상위 TOP_N (코드, 이름)."""
    if not MASTER.exists() or time.time() - MASTER.stat().st_mtime > 7 * 86400:
        r = requests.get(MASTER_URL, timeout=60)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        MASTER.write_text(z.read(z.namelist()[0]).decode("cp949"), encoding="utf-8")
    rows = []
    for ln in MASTER.read_text(encoding="utf-8").splitlines():
        p2, code, name = ln[-228:], ln[:9].strip(), ln[21:len(ln) - 228].strip()
        if "ST" not in p2[:3] or not code.isdigit() or code[-1] != "0" or "스팩" in name:
            continue
        try:
            rows.append((int(p2[-15:-6]), code, name))              # 전일 기준 시가총액(억)
        except ValueError:
            continue
    rows.sort(reverse=True)
    return [(c, n) for _, c, n in rows[:TOP_N]]


def seed_from_long_history(codes: list[str]) -> int:
    """검증용으로 받아 둔 data/_long_history 일봉(2015~)이 있으면 data/_scenario 로 복사 — 첫 실행에 5년치를 다시 받지 않게.
    이후엔 load_stock 의 증분 갱신이 최근분만 받는다."""
    import shutil
    from v2_config import LONG_HISTORY, data_dir
    src, dst, n = data_dir() / LONG_HISTORY, data_dir() / rr.OWN_BASKET, 0
    dst.mkdir(parents=True, exist_ok=True)
    for code in codes:
        if not (dst / f"{code}.csv").exists() and (src / f"{code}.csv").exists() and not rr.in_baskets(code):
            shutil.copyfile(src / f"{code}.csv", dst / f"{code}.csv")
            n += 1
    return n


WINRATE = results_dir() / "scenario" / "winrate_table.json"
FULL_STAR, HALF_STAR = 0.06, 0.035   # 별점 = 이탈 깊이: 6% 이상 ★ · 3.5~6% ☆(반 개) · 3.5% 미만 별 없이 "얕은 이탈" 경고 — 9.43·9.45


def winrate_table() -> dict | None:
    """research/build_winrate_table.py 가 만든 묶음 승률표(없으면 None → 예전 순위)."""
    return json.loads(WINRATE.read_text(encoding="utf-8")) if WINRATE.exists() else None


def rate(x: dict, state: str, table: dict | None) -> dict:
    """승률 = 로지스틱 모형(T² 동반·장세·이탈 깊이, 검증이력 9.45), R·평소 승률 = 같은 T²·장세 사건 묶음.
    별점 = 이탈 깊이: ★ 6% 이상 · ☆(반 개) 3.5~6% · 3.5% 미만은 별 없이 경고. 돌파 목록은 깊이가 없어 별 없음."""
    dep = x.get("depth")
    star = "" if dep is None else "★" if dep >= FULL_STAR else "☆" if dep >= HALF_STAR else ""
    out = {"star": star, "win": None, "R": None, "pf": None, "ctrl_win": None, "n_hist": 0}
    if not table:
        return out
    if x.get("kind") in ("breakout", "retest"):
        c = (table.get("breakout_rs") or {}).get(state) if x.get("kind") == "breakout" else None
        c = c or table["breakout"].get(state)
    else:
        q1, q2 = table["tgt_cut"]
        b = "가까움" if x["tgt_pct"] <= q1 else "중간" if x["tgt_pct"] <= q2 else "멂"
        key = f"{'T2' if x['t2'] else '-'}|{state}"
        c = table["failure"].get(f"{key}|{b}")
        if not c or c["n"] < 100:                                  # 표본이 작으면 목표 거리 구분 없이
            c = table["failure_coarse"].get(key)
    if c:
        out.update(win=c["win"], R=c["R"], pf=c.get("pf"), ctrl_win=c.get("ctrl_win"), n_hist=c["n"])
    m = table.get("model")
    if m and dep is not None and x.get("kind") not in ("breakout", "retest"):
        z = (m["coef"][0] + m["coef"][1] * float(x["t2"]) + m["coef"][2] * (state == "횡보·전환") + m["coef"][3] * (state == "하락장")
             + m["coef"][4] * min(max(dep, 0.0), m["depth_cap"])
             + (m["coef"][5] * (x["cpos"] if x.get("cpos") is not None else m.get("cpos_mean", 0.75)) if len(m["coef"]) > 5 else 0.0)
             + (m["coef"][6] * (x["prog_z"] if x.get("prog_z") is not None else m.get("prog_z_mean", 0.0)) if len(m["coef"]) > 6 else 0.0)
             + (m["coef"][7] * (state == "횡보·전환") if len(m["coef"]) > 7 else 0.0))       # 최근경향(9.85): 오늘은 최근 구간
        out["win"] = round(1 / (1 + np.exp(-z)), 3)
        coarse = table["failure_coarse"].get(f"{'T2' if x['t2'] else '-'}|{state}")
        if coarse:
            out.update(R=coarse["R"], pf=coarse.get("pf"), ctrl_win=coarse.get("ctrl_win"), n_hist=coarse["n"])
    return out


def scan(fetch: bool) -> dict:
    uni = universe()
    names = rr._own_names()                                   # 탭 이름이 코드로 뜨지 않게 — 넓힌 모집단 이름을 리스크 페이지 이름표에 채움
    if any(c not in names for c, _ in uni):
        names.update({c: n for c, n in uni})
        (rr._own_dir() / "names.json").write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    seed_from_long_history([c for c, _ in uni])
    caller = None
    if fetch:
        from kis_client import RateLimitedCaller
        caller = RateLimitedCaller()
    _, kb = rr.load_stock("069500", caller)
    m = rr.market_state(kb)
    state = m["state"] if m else "횡보·전환"
    play = PLAYBOOK[state]
    found = [[] for _ in play["lists"]]
    import market_actions
    acts = market_actions.active()
    skipped, rs, trend_raw, closes, rec, obs = [], {}, {}, {}, {}, []
    for code, name in uni:
        if acts.get(code, {}).get("level") == "제외":        # 거래소 조치 중(투자경고·단기과열·실질심사 등) — 손절이 규칙대로 안 될 수 있어 제외
            skipped.append(name)
            continue
        try:
            _, bars = rr.load_stock(code, caller if not rr.in_baskets(code) else None)
        except Exception as e:  # 한 종목 실패로 멈추지 않는다
            print(f"건너뜀 {code}: {e}", file=sys.stderr)
            continue
        closes[code] = bars["close"]                         # 섹터 기준 업종 지수용(필터 전 전체)
        if state != "상승장" and len(bars) > BOX + RECENT + RECOVER_DAYS + 2:
            for d in recoveries(bars):                       # 대량 복귀일 판정은 응축 필터 전 전 종목 기준(9.152와 같음)
                rec.setdefault(d, set()).add(code)
        if state != "상승장" and len(bars) >= 300:            # 평소 날 관찰 — 9.207 사건처럼 하락장 응축 필터(9.39) 전 전 종목
            try:
                ob = observe(code, bars)
                if ob:
                    obs.append({"code": code, "name": name, **ob})
            except Exception as e:
                print(f"관찰 판정 생략 {code}: {e}", file=sys.stderr)
        if len(bars) < 300 or (play["filter"] and not play["filter"](bars)):
            continue
        rs[code] = rs_raw(bars)
        trend_raw[code] = rr.trend_components(bars, code)
        st = rr.active_state(bars)
        for i, (_, fn) in enumerate(play["lists"]):
            x = fn(bars, st)
            if x and x.get("kind") == "breakout":
                x["cup"] = cup_handle(bars)
                x["earn"] = earnings_fresh(code, bars)
            if x and x.get("kind") not in ("breakout", "retest") and st.get("b_date") is not None:
                x["prog_z"] = program_z(code, bars, st["b_date"])
                x["pbr_low"] = pbr_low(code, bars, st["b_date"])
                if x.get("rec_day"):
                    x["vmult"] = dump_mult(bars, st["b_date"], x["rec_day"])
            if x:
                found[i].append({"code": code, "name": name, **x})
    rs_pct = pd.Series({k: v for k, v in rs.items() if v is not None}).rank(pct=True)
    if any(x.get("kind") == "breakout" for xs in found for x in xs):
        try:
            from validate_industry_action import sectors
            SECTOR_OF.update(sectors())
        except Exception as e:
            print(f"업종 분류 생략: {e}", file=sys.stderr)
        sector_cobreak([x for xs in found for x in xs], closes)
    pd.DataFrame(trend_raw).T.to_csv(results_dir() / "scenario" / "trend_xs.csv")   # 리스크 시나리오의 추세 강도 순위 기준(9.81·9.85)
    try:                                                     # 실적 성장 표시(9.78, 방향만 일치 → 약함) — DART 재무 없으면 생략
        from growth import features as growth_features, load_tables
        ni_t, rev_t = load_tables()
    except Exception as e:
        print(f"실적 표시 생략: {e}", file=sys.stderr)
        ni_t = rev_t = None
    today = kb.index[-1] + pd.Timedelta(days=1)
    table = winrate_table()
    for xs in found:
        for x in xs:
            x["rs"] = rs_pct.get(x["code"])
            if ni_t is not None and x.get("kind") == "breakout":
                x["growth"] = growth_features(x["code"], today, ni_t, rev_t)
            x.update(rate(x, state, table))
    breadth = recovery_breadth(rec) if state != "상승장" else None
    massed = [0] * len(found)
    if breadth is not None:                                  # 가짜 이탈은 대량 복귀일에 복귀한 종목만(9.152) — 평소 날 복귀는 기대값 ≈ 0
        massed = [sum(1 for x in xs if x.get("rec_day") and x.get("star") and x["rec_day"] not in breadth["mass"]) for xs in found]
        found = [[x for x in xs if not x.get("rec_day") or x["rec_day"] in breadth["mass"]] for xs in found]
    # 돌파 목록은 RS 70 이상만(9.62) — 리테스트는 검증 대상이 아니라 그대로.
    weak = [sum(1 for x in xs if x.get("kind") == "breakout" and not (x["rs"] or 0) >= RS_CUT) for xs in found]
    found = [[x for x in xs if x.get("kind") != "breakout" or (x["rs"] or 0) >= RS_CUT] for xs in found]
    # 가짜 이탈 목록은 별(이탈 깊이 3.5% 이상)이 있는 종목만 — 얕은 이탈은 승률이 평소와 거의 같아 아예 뺀다(사용자 결정).
    # 돌파 목록은 깊이 개념이 없어 그대로 둔다.
    shallow = [sum(1 for x in xs if x.get("depth") is not None and not x.get("star")) for xs in found]
    found = [[x for x in xs if x.get("depth") is None or x.get("star")] for xs in found]
    for xs in found:                                         # 별 반 개 추가: 이탈일 PBR 5년 밴드 하위 10%(9.121, 횡보 · 하락장 최근경향)
        for x in xs:
            if x.get("star") and x.get("pbr_low") and state != "상승장":
                x["star"] += "☆"
    win_key = ((lambda x: (-(x["win"] if x["win"] is not None else -1), -(x["R"] or 0), -x["score"])) if table   # 같은 칸이면 기존 순위(이탈 깊이 등)
               else (lambda x: (not x["t2"], -x["score"])))
    # 가짜 이탈은 손절 거리(지금 가격 기준) 짧은 순 — 9.218: 칸이 모자라는 대량 복귀일에 손절 거리 짧은 순 매수가 무작위보다
    # 연수익÷낙폭 0.74 vs 0.50(앞) · 1.92 vs 1.21(최근), 2026-10-07 사용자 결정. 돌파는 승률 순 그대로.
    key = lambda x: (x["stop_pct"], -x["score"]) if x.get("stop_pct") is not None and x.get("depth") is not None else win_key(x)
    lists = [{"label": lab, "n": len(xs), "shallow_out": k, "weak_rs_out": w, "items": sorted(xs, key=key)[:PICK]}
             for (lab, _), xs, k, w in zip(play["lists"], found, shallow, weak)]
    strategy, mass = play["strategy"], None
    if breadth is not None:
        today = f"{kb.index[-1]:%Y-%m-%d}"
        t = breadth["days"].get(today, {"n": 0, "sectors": 0})
        mass = {"today": today in breadth["mass"], "n": t["n"], "sectors": t["sectors"], "cut": MASS_SECTORS,
                "recent": breadth["mass"], "last": breadth["last"], "ordinary_out": sum(massed)}
        if not any(ls["items"] for ls in lists):
            strategy = "신규 매수 없음 · 보유 관리"
    observe_out = None
    if breadth is not None:                                  # 대량 복귀일 복귀는 위 목록에 있으므로 평소 날 복귀만
        xs = [x for x in obs if x["rec_day"] not in breadth["mass"]]
        xs.sort(key=lambda x: x["stop_pct"])
        observe_out = {"n": len(xs), "items": xs[:PICK]}
    return {"state": state, "strategy": strategy, "why": play["why"], "lists": lists, "skipped": skipped, "n_universe": len(uni),
            "date": f"{kb.index[-1]:%Y-%m-%d}", "market": m, "mass": mass, "observe": observe_out}


def lead_html(r: dict) -> str:
    """시점별 목록 — 한 줄 = 한 종목: 별 | 이름 + 칩(깊이·T²·경고) | 승률(큰 숫자, 아래 평소). 둘째 줄은 숫자만."""
    def chips(x):
        out = []
        d = x.get("depth")
        if d is not None:
            cls = "good" if (x.get("star") or "").startswith("★") else "mid" if x.get("star") else "bad"
            out.append(f'<i class="c {cls}">{"얕은 이탈 " if cls == "bad" else "이탈 "}{d:.1%}</i>')
        if d is not None and x.get("stop_pct") is not None:
            out.append(f'<i class="c">손절 −{x["stop_pct"]:.1%}</i>')
        if x.get("t2"):
            out.append('<i class="c t2">T²</i>')
        if x.get("pbr_low") and x.get("depth") is not None:
            out.append('<i class="c good">PBR 5년 하단</i>')
        vm = x.get("vmult")
        if vm is not None and x.get("depth") is not None:                  # 9.215 · 9.216: 이탈 구간 거래량이 클수록 R 높음(두 기간 유의), 표시만
            cls = "good" if vm >= DUMP_HIGH else "bad" if vm < DUMP_DRY else ""
            out.append(f'<i class="c {cls}">{"거래량 없는 이탈" if vm < DUMP_DRY else "투매"} {vm:.1f}배</i>')
        if x.get("kind") == "breakout" and x.get("rs") is not None:
            out.append(f'<i class="c good">RS {x["rs"] * 100:.0f}</i>')
        if x.get("kind") == "breakout" and x.get("width", 0) > WIDE_BOX:
            out.append('<i class="c good">넓은 박스</i>')
        if x.get("kind") == "breakout" and x.get("cup"):
            out.append('<i class="c mid">컵앤핸들 · 약함</i>')
        if x.get("kind") == "breakout" and x.get("earn"):
            out.append('<i class="c mid">실적 공시 직후 · 약함</i>')
        g = x.get("growth") or {}
        if g.get("c_rev") == 1:
            out.append(f'<i class="c good">매출 +{g["rev_g"]:.0%}</i>')
        if g.get("a_ni") == 1:
            out.append(f'<i class="c good">이익 +{g["a_g"]:.0%}</i>')
        if x.get("kind") == "breakout" and x.get("margin", 0) > HOT_MARGIN:   # 9.67 약함: 과열 돌파는 손절 멀어 R 낮음
            out.append(f'<i class="c mid">과열 +{x["margin"]:.1%}</i>')
        if x.get("kind") == "breakout" and x.get("co"):                  # 9.137 약함: 섹터와 같이 뚫은 돌파가 단독 돌파보다 R 높음(두 기간 같은 방향)
            out.append(f'<i class="c mid">섹터 동반 돌파 · 약함</i><i class="c">{html.escape(x["sector"])}</i>')
        if x.get("kind") == "breakout" and x.get("limit_up"):            # 9.134: 차이 없음(아님) → 빼지 않고 경고만
            tail = f'손절 −{x["stop_pct"]:.0%}' if x.get("stop_pct") is not None else "시가 갭 주의"   # 내일 매수는 갭으로 손절 거리가 커짐(스피어 +22% 갭 → −24%)
            out.append(f'<i class="c bad">상한가 돌파 · {tail}</i>')
        return "".join(out)

    def row(x):
        if x.get("win") is None:
            win = '<div class="w"></div>'
        else:
            ev = f'<span>{x["R"]:+.2f}R · ×{x["pf"]:.1f}</span>' if x.get("R") is not None and x.get("pf") else ""   # 기대값 · 수익 배수
            base = f'<span>평소 {x["ctrl_win"]:.0%}</span>' if x.get("ctrl_win") is not None else ""
            win = f'<div class="w"><b>{x["win"]:.0%}</b>{ev}{base}</div>'
        return (f'<li><span class="st">{x.get("star") or ""}</span><div class="m"><div class="n"><b>{html.escape(x["name"])}</b>'
                f'{chips(x)}</div><div class="i">{html.escape(x.get("info", ""))}</div></div>{win}</li>')

    def block(ls):
        items = "".join(row(x) for x in ls["items"]) or '<li class="none">해당 없음</li>'
        out = f' · 얕은 이탈 {ls["shallow_out"]}개 제외' if ls.get("shallow_out") else ""
        out += f' · RS 70 미만 {ls["weak_rs_out"]}개 제외' if ls.get("weak_rs_out") else ""
        return (f'<div class="scr"><div class="scr-h">{html.escape(ls["label"])} <span>{ls["n"]}개 중 {len(ls["items"])}{out}</span></div>'
                f'<ul>{items}</ul></div>')

    legend = (f'<details class="scr-n"><summary>표시 읽는 법</summary>'
              f'<p>전략: {html.escape(r["strategy"])} — {html.escape(r["why"])}. 검증용 {r.get("n_universe", "")}종목(센서 · 코스피 1–400 · 코스닥 1–200 · 관심), 거래소 조치 중 '
              f'{len(r.get("skipped", []))}종목 제외. 규칙 충족 목록이며 추천이 아닙니다.</p>'
              f'<p>오른쪽 = 승률(큰 숫자) · 기대값 R · ×수익 배수 · 평소 승률. 승률은 T² 동반·장세·이탈 깊이·복귀 캔들·이탈일 프로그램 매도 로지스틱 모형'
              f'(비용 뺀 수익 > 0, 9.45·9.48·9.79), R과 수익 배수(이긴 거래 R 합 ÷ 진 거래 R 합, 1보다 크면 남는 규칙)는 같은 T²·장세 사건 묶음, '
              f'평소 = 같은 T²·장세에서 무작위로 샀을 때. 목록 안 순서: 가짜 이탈 = 손절 거리(지금 가격 → 손절선) 짧은 순 — 대량 복귀일처럼 후보가 칸보다 많을 때 '
              f'손절 거리 짧은 순으로 산 계좌가 무작위 순서보다 연수익÷낙폭이 높았다(0.74 vs 0.50 · 1.92 vs 1.21, 9.218), 돌파 = 승률 높은 순.</p>'
              f'<p>★ 이탈 6% 이상 · ☆ 3.5–6% · 3.5% 미만 얕은 이탈은 승률이 평소와 거의 같아 목록에서 뺌(9.43) · 뒤에 붙은 ☆ = 이탈일 PBR이 자기 5년 중 하위 10%(같은 깊이에서도 R +0.3, 두 기간 플러스 — 9.121 최근경향) · T² = 이탈일 다변량 관리한계 초과'
              f'(검증된 셋업). 복귀 캔들 종가 위치는 승률 모형 안에 반영(9.48).</p>'
              f'<p>투매 n배 = 이탈일 ~ 복귀일 중 가장 큰 일거래량 ÷ 이탈 전 20거래일 평균. 이 배수가 클수록 가짜 이탈의 R이 높았다(순위 상관 +0.13 / +0.16, 두 기간 모두 유의, 9.215 · 9.216). '
              f'2.12배 이상(앞 기간 상위 1/3) 초록, 1배 미만 = 거래량 없이 깨진 이탈(승률 27–29%로 가장 나쁨) 빨강. 문턱 하나로 끊으면 판정을 넘지 못해(약함) 매수 규칙에는 넣지 않고 표시만 한다. 돌파에는 거래량을 쓰지 않는다(9.77 · 9.114 · 9.217).</p>'
              f'<p>기간 · 갭 규칙: 돌파는 30일선 이탈 또는 120거래일(보유 중앙 4일 · 90%가 31일 안에 끝나 120일에 닿는 건 0.05%) · 가짜 이탈은 박스 상단 또는 20거래일. 아침 시가가 이미 손절선 아래면 기다리지 않고 시가에 판다 — 승률 · R도 그렇게 계산했다(돌파 손절의 6% · 가짜 이탈 손절의 11%가 갭, 평균 추가 손실 −0.38R · −0.24R, 나쁜 10%는 −0.85R · −0.52R, 9.132).</p>'
              f'<p>RS = 3·6·9·12개월 가중 수익률의 후보 종목 안 백분위. 돌파는 RS 70 이상만 표시(9.62), 승률·R도 그 묶음 기준. 과열 = 돌파일 종가가 상단 +4% 초과 — R이 낮은 쪽(9.67, 약함). 컵앤핸들 = 선행 상승 25%↑ · 컵 깊이 12–35% · 손잡이 하락 15% 이내 뒤 손잡이 고점 돌파 — 상승장 +0.79R(두 기간), 현행 돌파보다 두 기간 모두 높은 방향(9.115, 약함). 실적 공시 직후 = 영업이익 YoY +20% 이상 또는 흑자 전환한 정기보고서 접수 뒤 5거래일 안 돌파 — +0.43 / +1.43R, 두 기간 같은 방향(9.124, 약함). 섹터 동반 돌파 = 돌파일 ±3거래일 안에 그 종목의 섹터도 30일 박스 첫 돌파 — ETF 기준(그 종목을 2% 이상 담은 국내 섹터 · 테마 ETF 중 총액 최대) 또는 섹터 기준(같은 거래소 업종 종목 같은 비중 지수). 동반 R +0.26 / +0.63 vs 단독 −0.17 / +0.39, 두 기간 같은 방향(9.137, 약함). 상한가 돌파 = 돌파일 +29% 이상 — 기대값 0 근처(R −0.06 / +0.08), 손실 시 평균 −16%. 오늘 돌파면 내일 시가 갭으로 손절 거리가 커질 수 있음, 이미 돌파한 종목은 지금 가격 기준 손절 %(9.134, 나머지와 통계 차이 없어 빼지 않고 표시만). '
              f'매출 = 최근 분기 매출 전년 대비 +25% 이상, 이익 = 최근 4분기 순이익 전년 대비 +20% 이상(DART, 9.78 약함 — 두 기간 모두 R이 높은 쪽). 최근경향 뜻은 맨 아래 "근거와 한계".</p></details>')
    ms = r.get("mass")
    head = ""
    if ms:
        if ms["today"]:
            head = (f'<div class="mass on"><b>대량 복귀일</b>오늘 복귀 {ms["sectors"]}개 섹터 · {ms["n"]}종목 → 가짜 이탈 매수일'
                    f'<span>이런 날 후보 +0.56R · 승률 58% · 연 4회 안팎</span></div>')
        elif ms["recent"]:
            head = (f'<div class="mass on"><b>{ms["recent"][-1][5:]} 대량 복귀일</b>그날 복귀 종목만 아직 유효하면 매수 가능'
                    f'<span>오늘 복귀 {ms["sectors"]} / {ms["cut"]}개 섹터</span></div>')
        else:
            head = (f'<div class="mass"><b>오늘 신규 매수 없음</b>복귀 {ms["sectors"]} / {ms["cut"]}개 섹터 · 대량 복귀일 아님'
                    f'<span>마지막 대량 복귀일 {ms["last"] or "—"} · 보유 종목은 관심 종목 페이지에서 관리</span></div>')
        out_n = f' (오늘 {ms["ordinary_out"]}개)' if ms["ordinary_out"] else ""
        legend = legend.replace('</details>', f'<p>대량 복귀일 = 30일 박스 하단을 처음 깨고(깊이 3.5%↑) 3일 안에 다시 올라온 종목이 {ms["cut"]}개 섹터 이상에서 같은 날 나온 날. '
                                f'횡보 · 하락장 가짜 이탈의 이익은 이런 날(2016~ 45일, 연 약 4회)에 몰려 있고, 그 밖의 날 복귀는 2021-06 이후 −0.04R · 승률 33% · 중앙 −1.03R이라 목록에서 뺌{out_n}. '
                                f'실패한 대량 복귀일도 있음(2020-03-02 · 2022-10-04 · 2026-07-10, 9.152 · 9.153).</p></details>')
    quiet = ms and not ms["today"] and not ms["recent"]        # 대량 복귀일이 없으면 빈 목록 칸은 숨김
    ob = r.get("observe")
    obs_html = ""
    if ob is not None:
        cards = "".join(f'<div class="ob-card"><div class="n"><span class="st">{x.get("star") or ""}</span><b>{html.escape(x["name"])}</b>{chips(x)}'
                        f'<i class="c mid">{html.escape(x["obs_why"])}</i></div>{x.get("chart", "")}'
                        f'<div class="i">{html.escape(x.get("info", ""))}</div></div>' for x in ob["items"]) or '<div class="i">해당 없음</div>'
        obs_html = (f'<div class="scr obs"><div class="scr-h">평소 날 관찰 · 거래 규칙 아님 <span>{ob["n"]}개 · 박스 응축 뒤 가짜 이탈 · 2027-06 재판정 전까지 관찰만</span></div>'
                    f'<div class="ob-grid">{cards}</div></div>')
        legend = legend.replace('</details>', '<p>평소 날 관찰 = 대량 복귀일이 아닌 날, 30일 박스 폭이 20일 전의 70% 이하로 좁아진 뒤 가짜 이탈 복귀. '
                                '① 응축 · T²: 과거 134건 승률 47 / 49% · R +0.39 / +0.43(앞 / 최근, 9.207 — 같은 사건을 다시 본 결과라 새 사건으로 재판정 전까지 관찰만). '
                                '② 응축 · 저평가 · 투매 2.12배↑: 70건 승률 52 / 59% · R +0.58 / +0.84(결과를 보며 좁힌 칸, 9.215 · 9.216). 평소 날 가짜 이탈 전체는 기대값 ≈ 0. '
                                '그림: 점선 = 20일 전 박스, 채운 칸 = 이탈 직전 박스(좁아짐), ▼이탈 · ▲복귀, 파란 동그라미 = 이탈일 T², 아래 = 거래량과 이탈 전 20일 평균, 진한 막대 = 이탈 ~ 복귀 최대 거래량(투매 배수).</p></details>')
    return (f'{head}<div class="scr-wrap">{"" if quiet else "".join(block(ls) for ls in r["lists"])}{obs_html}{legend}</div>'
            '<style>.scr-wrap{display:grid;grid-template-columns:1fr;gap:8px;margin-bottom:12px}'
            '@media(min-width:900px){.scr-wrap{grid-template-columns:1fr 1fr 1fr}}'
            '.scr{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px 10px}'
            '.scr-h{font-weight:600;font-size:0.85rem;margin-bottom:4px}.scr-h span{color:var(--dim);font-weight:400;font-size:0.72rem}'
            '.scr ul{margin:0;padding:0;list-style:none}'
            '.scr li{display:grid;grid-template-columns:1.1em 1fr auto;gap:6px;align-items:center;padding:5px 0;border-top:1px solid var(--line)}'
            '.scr li:first-child{border-top:none}.scr li.none{display:block;color:var(--dim);font-size:0.8rem}'
            '.scr .st{color:var(--warn);font-size:0.95rem;text-align:center}'
            '.scr .n{display:flex;flex-wrap:wrap;align-items:center;gap:4px;font-size:0.88rem}'
            '.scr .i{font-size:0.7rem;color:var(--faint);margin-top:1px}'
            '.scr .w{text-align:right;line-height:1.1}.scr .w b{display:block;font-size:1.05rem;color:var(--acc)}'
            '.scr .w span{display:block;font-size:0.65rem;color:var(--dim)}'
            '.scr .c{font-style:normal;font-size:0.66rem;padding:0 5px;border-radius:999px;border:1px solid var(--line);color:var(--mut)}'
            '.scr .c.good{color:var(--up);border-color:rgba(52,211,153,.5)}.scr .c.mid{color:var(--warn);border-color:rgba(251,191,36,.5)}'
            '.scr .c.bad{color:var(--dn);border-color:rgba(248,113,113,.5)}.scr .c.t2{color:var(--acc);border-color:rgba(103,232,249,.5)}'
            '.scr-n{grid-column:1/-1;font-size:0.72rem;color:var(--faint)}.scr-n summary{cursor:pointer;color:var(--dim)}'
            '.scr-n p{margin:4px 0;line-height:1.5}'
            '.scr.obs{border-style:dashed;grid-column:1/-1}.ob-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}'
            '.ob-card{border-top:1px solid var(--line);padding-top:6px}.ob-card .n{display:flex;flex-wrap:wrap;align-items:center;gap:4px;font-size:0.88rem}'
            '.ob-card .st{color:var(--warn)}.ob-card .i{font-size:0.7rem;color:var(--faint)}.ob-svg{width:100%;height:auto;display:block;margin:4px 0}'
            '.ob-svg .ob-up{stroke:var(--up);fill:var(--up)}.ob-svg .ob-dn{stroke:var(--dn);fill:var(--dn)}'
            '.ob-svg .ob-box0{fill:none;stroke:var(--dim);stroke-dasharray:3 3}.ob-svg .ob-box{fill:rgba(103,232,249,.10);stroke:rgba(103,232,249,.5)}'
            '.ob-svg .ob-st{stroke:var(--dn);stroke-dasharray:4 3}.ob-svg .ob-tg{stroke:var(--up);stroke-dasharray:4 3}'
            '.ob-svg .ob-t2{fill:none;stroke:var(--acc);stroke-width:1.5}.ob-svg .ob-v{fill:var(--line)}.ob-svg .ob-v.hot{fill:var(--warn)}'
            '.ob-svg .ob-avg{stroke:var(--mut);stroke-dasharray:2 2}.ob-svg text{font-size:9px;fill:var(--dim)}.ob-svg .ob-t.hot{fill:var(--warn);font-weight:700}'
            '.ob-svg .ob-t.t2{fill:var(--acc)}.ob-svg .ob-mk.dn{fill:var(--dn)}.ob-svg .ob-mk.up{fill:var(--up)}.ob-svg .ob-ax{fill:var(--faint)}'
            '.mass{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin-bottom:8px;font-size:0.85rem;color:var(--mut)}'
            '.mass b{display:block;font-size:1.05rem;margin-bottom:2px}.mass.on{border-color:rgba(52,211,153,.6)}.mass.on b{color:var(--up)}'
            '.mass span{display:block;font-size:0.72rem;color:var(--dim);margin-top:2px}</style>')


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    fetch = "--no-fetch" not in sys.argv
    r = scan(fetch)
    out = {k: v for k, v in r.items() if k != "market"}
    if out.get("observe"):                                   # 그림(SVG)은 화면에만
        out["observe"] = {**out["observe"], "items": [{k: v for k, v in x.items() if k != "chart"} for x in out["observe"]["items"]]}
    (results_dir() / "scenario").mkdir(parents=True, exist_ok=True)
    (results_dir() / "scenario" / "screen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    codes = list(dict.fromkeys(x["code"] for ls in r["lists"] for x in ls["items"]))
    for ls in r["lists"]:
        print(ls["label"], ls["n"], [x["name"] for x in ls["items"]])
    if not codes:
        print("오늘 규칙 충족 종목 없음")
    print(rr.build(codes, fetch=fetch, holdings={}, out_name="screen.html", title=f"오늘의 후보 — {r['strategy']}",
                   lead=lead_html(r), summary_name="screen_summary.json", theme="golden"))   # 디자인 시범(2026-10-09)
    return 0


if __name__ == "__main__":
    sys.exit(main())
