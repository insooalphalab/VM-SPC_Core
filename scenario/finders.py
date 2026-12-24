"""규칙(finder) — 돌파 · 가짜 이탈 · 리테스트와 순위에 쓰는 값(승률 · 깊이 · PBR · 프로그램). 오늘의 후보(screen)와 보유 페이지(risk_*)가 같이 쓴다.

장세별 전략표는 PLAYBOOK — 전략을 추가 · 교체할 때는 finder 함수 하나와 PLAYBOOK 한 줄만 고친다."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from box_rules import BOX, EXIT_MA
from v2_compression import compression_frame, current_state
from v2_config import results_dir

LIMIT_UP = 0.29     # 돌파일 상승률 ≥ 29% = 상한가 돌파 — 경고 칩만(9.134 아님 · 사용자 결정: 기대값 ≈ 0, 손실 시 −16%)
WIDE_BOX = 0.204     # 30일 박스 폭(H ÷ L − 1) 상승장 돌파 상위 1/3 경계 — 최근경향(9.85)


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


def not_compressed(bars) -> bool:
    cs = current_state(compression_frame(bars))
    return not (cs and cs["compressed"])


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
