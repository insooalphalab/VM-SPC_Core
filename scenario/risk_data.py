"""보유 · 관심 페이지의 자료 읽기 — 대상 종목, 일봉, 박스 상태, 관리선, 재무 · 공시, 수급, 리포트 · 뉴스."""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from box_rules import BOX, FAIL_RECOVER, MAX_HOLD, RETEST_WITHIN, t2_flags
from v2_config import KST, Params, data_dir, load_baskets, results_dir
from v2_cusum import cusum
from v2_datastore import load_bars
from v2_signals import kalman_features

_ROOT = Path(__file__).resolve().parent.parent
TARGETS = _ROOT / "scenario_targets.json"
TARGETS_EXAMPLE = _ROOT / "scenario_targets.example.json"
OWN_BASKET = "_scenario"          # 바스켓에 없는 종목의 일봉: data/_scenario/{code}.csv
OWN_HISTORY_DAYS = 1825
ACTIVE = ("진입 신호", "진행 중")   # 규칙 충족 상태(화면 배지는 "규칙 충족")
BAND = 2.0                 # 관리선 = 칼만 1스텝 예측 ± 2σ
EVENT_NAMES = {"buyback": "자기주식 취득", "rights": "유상증자", "cb": "전환사채 발행"}
Q_DUE = {1: ("0515", 0), 2: ("0814", 0), 3: ("1114", 0), 4: ("0331", 1)}   # 분기 → 정기보고서 법정 기한(월일, 연도+)


# ── 데이터 ─────────────────────────────────────────────
def target_codes() -> list[str]:
    """scenario_targets.json 의 stocks — 문자열("005930") 또는 {"code": ..., "memo": ...} 둘 다 받는다."""
    path = TARGETS if TARGETS.exists() else TARGETS_EXAMPLE
    items = json.loads(path.read_text(encoding="utf-8")).get("stocks", [])
    codes = [str(x["code"] if isinstance(x, dict) else x).strip().zfill(6) for x in items]
    return list(dict.fromkeys(c for c in codes if c.isdigit()))


def target_holdings() -> dict[str, dict]:
    """보유 종목 {코드: {"buy_date": 매수일 또는 None}} — scenario_targets.json 에 "hold": true(예전 avg_price 형식도 보유로 인식).
    평단은 판단에 쓰지 않는다(사용자 결정, 9.86): 일반 보유 = 장세 × 추세 강도, 매수일이 있으면 그날 셋업 규칙을 추적."""
    path = TARGETS if TARGETS.exists() else TARGETS_EXAMPLE
    out = {}
    for x in json.loads(path.read_text(encoding="utf-8")).get("stocks", []):
        if isinstance(x, dict) and (x.get("hold") or x.get("avg_price")):
            bd = x.get("buy_date")
            out[str(x["code"]).strip().zfill(6)] = {"buy_date": pd.Timestamp(bd) if bd else None}
    return out


def apply_basis(pl: list[dict], close: float, hold: dict | None) -> None:
    """계산 기준 가격을 붙인다 — 규칙 충족(진입 신호·진행 중) 시나리오는 보유 중이면 평균 단가, 미보유면 현재가(지금 들어간다면).
    대기 시나리오는 보유 여부와 상관없이 조건 충족 시 예상 진입가(아직 오지 않은 가상의 진입이라 보유 가격과 무관).
    규칙상 진입가는 rule_entry 로 따로 남긴다."""
    for p in pl:
        p["rule_entry"] = p["entry"]
        if hold and hold.get("avg_price") and p["status"] in ACTIVE:
            p["ref"], p["mode"] = hold["avg_price"], "hold"
        elif p["status"] in ACTIVE:
            p["ref"], p["mode"] = close, "now"
        else:
            p["ref"], p["mode"] = p["entry"], "plan"


def load_stock(code: str, caller=None) -> tuple[str, pd.DataFrame]:
    """바스켓 센서면 그 일봉을 쓰고, 아니면 data/_scenario/ 에 받아 둔 일봉(증분 갱신)을 쓴다."""
    for b in load_baskets():
        for s in b["sensors"]:
            if s["code"] == code:
                bars = load_bars(b["name"], code)
                if bars is not None:
                    return s["name"], bars
    names = _own_names()
    if caller is not None:
        from kis_client import fetch_stock_name
        from v2_data_collector import update_bars
        update_bars(caller, OWN_BASKET, code, OWN_HISTORY_DAYS)
        if code not in names:
            names[code] = fetch_stock_name(caller, code)
            (_own_dir() / "names.json").write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    bars = load_bars(OWN_BASKET, code)
    if bars is None:
        raise KeyError(f"{code}: 일봉 없음 — API 호출을 허용해 다시 실행하세요")
    now = datetime.now(KST)
    if bars.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 40):
        bars = bars.iloc[:-1]            # 장중에 받은 오늘 봉은 미완성 — 어제 종가 기준으로 맞춘다
    return names.get(code, code), bars


def _own_dir():
    from v2_config import data_dir
    d = data_dir() / OWN_BASKET
    d.mkdir(parents=True, exist_ok=True)
    return d


def _own_names() -> dict:
    p = _own_dir() / "names.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def in_baskets(code: str) -> bool:
    return any(s["code"] == code for b in load_baskets() for s in b["sensors"])


def box_levels(bars: pd.DataFrame, end: int) -> tuple[float, float, float]:
    """end 포함 직전 BOX 거래일의 고가·저가·중간선."""
    w = bars.iloc[end - BOX + 1:end + 1]
    h, l = float(w["high"].max()), float(w["low"].min())
    return h, l, (h + l) / 2


def active_state(bars: pd.DataFrame) -> dict:
    """오늘 기준으로 진행 중인 시나리오(검증과 같은 규칙). 없으면 kind=None."""
    o, h = bars["open"].to_numpy(float), bars["high"].to_numpy(float)
    c, l = bars["close"].to_numpy(float), bars["low"].to_numpy(float)
    n = len(c)
    H = bars["high"].rolling(BOX).max().shift(1).to_numpy()
    L = bars["low"].rolling(BOX).min().shift(1).to_numpy()
    t2 = t2_flags(bars)
    # 가짜 이탈: 최근 FAIL_RECOVER일 안에 L 아래 마감
    for b in range(n - 1, n - 1 - FAIL_RECOVER - 1, -1):
        if c[b] < L[b]:
            rec = next((k for k in range(b + 1, n) if c[k] > L[b]), None)
            stop = float(l[b:(rec if rec is not None else n - 1) + 1].min())
            base = {"kind": "failure", "b_date": bars.index[b], "H": H[b], "L": L[b], "M": (H[b] + L[b]) / 2, "stop": stop,
                    "t2": bool(t2[b])}            # 이탈일 T² 초과 = 검증된 셋업 조건(9.27)
            if rec == n - 1:
                return {**base, "entry": c[-1], "status": "진입 신호",
                        "detail": "오늘 종가로 하단 위 복귀 완료 → 내일 시가 매수"}
            if rec is not None and rec + 1 < n:
                live = _open_trade(o, h, l, c, rec + 1, stop, H[b])
                if live:
                    return {**base, "entry": o[rec + 1], "fixed_entry": True, "status": "진행 중",
                            "detail": f"{bars.index[rec]:%m/%d} 복귀 완료 · {bars.index[rec + 1]:%m/%d} 시가가 규칙상 매수가 · {live}"}
            if rec is None and n - 1 - b < FAIL_RECOVER:
                return {**base, "status": "복귀 대기",
                        "detail": f"{bars.index[b]:%m/%d} 하단 이탈 · {FAIL_RECOVER - (n - 1 - b)}일 안에 {L[b]:,.0f} 위로 마감하면 다음 날 시가 매수"}
            break
    # 돌파 리테스트: 최근 RETEST_WITHIN일 안에 H 위 마감
    for b in range(n - 1, n - 1 - RETEST_WITHIN - 1, -1):
        if b < 0 or np.isnan(H[b]) or c[b] <= H[b]:
            continue
        hb, lb = H[b], L[b]
        mb = (hb + lb) / 2
        base = {"kind": "retest", "b_date": bars.index[b], "H": hb, "L": lb, "M": mb, "stop": mb}
        for k in range(b + 1, n):
            if c[k] < mb:
                return {"kind": None}
            if l[k] <= hb:
                if k == n - 1:
                    return {**base, "entry": c[-1], "status": "진입 신호",
                            "detail": "되밀림 후 중간선 위 마감 완료 → 내일 시가 매수"}
                live = _open_trade(o, h, l, c, k + 1, mb, hb + (hb - lb))
                if not live:
                    return {"kind": None}
                return {**base, "entry": o[k + 1], "fixed_entry": True, "status": "진행 중",
                        "detail": f"{bars.index[k]:%m/%d} 리테스트 확인 · {bars.index[k + 1]:%m/%d} 시가가 규칙상 매수가 · {live}"}
        if n - 1 - b < RETEST_WITHIN:
            return {**base, "status": "리테스트 대기",
                    "detail": f"{bars.index[b]:%m/%d} 상단 돌파 완료 · {RETEST_WITHIN - (n - 1 - b)}일 안에 {hb:,.0f}까지 되밀리고 종가가 {mb:,.0f} 위면 다음 날 시가 매수"}
        break
    return {"kind": None}


def _open_trade(o, h, l, c, e: int, stop: float, tgt: float) -> str | None:
    """e일 시가 진입 거래가 오늘까지 손절·목표·기간 만료 없이 살아 있으면 설명 문자열, 끝났으면 None."""
    n = len(c)
    if e + MAX_HOLD - 1 < n - 1:
        return None
    for j in range(e, n):
        if (j > e and (o[j] <= stop or o[j] >= tgt)) or l[j] <= stop or h[j] >= tgt:
            return None
    return f"{n - e}/{MAX_HOLD}일째"


def atr_pct(bars: pd.DataFrame, n: int = 20) -> float:
    h, l, c = bars["high"], bars["low"], bars["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1] / c.iloc[-1])


def control(bars: pd.DataFrame) -> dict:
    """칼만 중심선·관리선(1스텝 예측 ± 2σ, 로그가격) + CUSUM 상태. 모두 그날까지의 데이터만 사용."""
    p = Params()
    f = kalman_features(bars, p)
    pred = np.log(f["close"]) - f["innov"]
    cu = cusum(f["innov"], f["sigma"], p.cusum_k, p.cusum_h)
    lvl, slope, sig = f["level"].iloc[-1], f["slope"].iloc[-1], f["sigma"].iloc[-1]
    nxt = lvl + slope
    if cu.alarm_up.iloc[-1]:
        cstate = ("up", "상방 추세 변화 감지 중")
    elif cu.alarm_down.iloc[-1]:
        cstate = ("down", "하방 추세 변화 감지 중")
    else:
        cstate = ("none", "추세 변화 감지 없음")
    return {"center": np.exp(f["level"]), "ucl": np.exp(pred + BAND * f["sigma"]), "lcl": np.exp(pred - BAND * f["sigma"]),
            "z": f["band_z"], "z_today": float(f["band_z"].iloc[-1]), "sigma": float(sig),
            "next_lo": float(np.exp(nxt - BAND * sig)), "next_hi": float(np.exp(nxt + BAND * sig)),
            "next_center": float(np.exp(nxt)), "cusum": cstate,
            "c_pos": float(cu.c_pos.iloc[-1]), "c_neg": float(cu.c_neg.iloc[-1]), "h": p.cusum_h}


def company(code: str, bars: pd.DataFrame) -> dict:
    """DART 기준 종목 PER·PBR(5년 중 위치), 최근 180일 자본 정책 공시, 다음 정기보고서 기한 — 사실 정보만."""
    from client import dart_dir
    from valuation import _asof, pct_rank, stock_fundamentals
    out = {"per": None, "pbr": None, "per_pct": None, "pbr_pct": None, "events": [], "next_report": None}
    d = dart_dir()
    try:
        fin = pd.read_csv(d / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
        shares = pd.read_csv(d / "shares.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
        mine = fin[fin["stock_code"] == code]
        f = stock_fundamentals(mine).get(code, {}) if not mine.empty else {}
        if code in shares.index and "ni" in f and "eq" in f:
            mcap = bars["close"] * shares[code]
            ni, eq = _asof(f["ni"], "ttm", bars.index), _asof(f["eq"], "equity", bars.index)
            per = (mcap / ni).where(ni > 0)
            pbr = mcap / eq
            if pd.notna(ni.iloc[-1]):
                out["per"] = None if ni.iloc[-1] <= 0 else float(per.iloc[-1])
                out["per_pct"] = pct_rank(per) if out["per"] else None
                out["loss"] = bool(ni.iloc[-1] <= 0)
            if pd.notna(pbr.iloc[-1]):
                out["pbr"], out["pbr_pct"] = float(pbr.iloc[-1]), pct_rank(pbr)
            p5, b5 = per.iloc[-1250:].dropna(), pbr.iloc[-1250:].dropna()       # 참고 자료용 5년 범위
            out["per_rng"] = (float(p5.min()), float(p5.max())) if len(p5) else None
            out["pbr_rng"] = (float(b5.min()), float(b5.max())) if len(b5) else None
        last = fin[(fin["stock_code"] == code) & (fin["account"] == "op")].sort_values(["year", "q"]).tail(1)
        if not last.empty:
            y, q = int(last["year"].iloc[0]), int(last["q"].iloc[0])
            ny, nq = (y + 1, 1) if q == 4 else (y, q + 1)
            md, plus = Q_DUE[nq]
            out["next_report"] = (f"{ny}년 {nq}분기" if nq < 4 else f"{ny}년 사업보고서",
                                  pd.Timestamp(f"{ny + plus}{md}"))
        ev = pd.read_csv(d / "events.csv", dtype={"stock_code": str, "rcept_dt": str})
        ev = ev[(ev["stock_code"] == code) & (pd.to_datetime(ev["rcept_dt"]) >= bars.index[-1] - pd.Timedelta(days=180))]
        out["events"] = [(pd.Timestamp(x), EVENT_NAMES.get(t, t)) for x, t in
                         sorted(zip(ev["rcept_dt"], ev["type"]), reverse=True)[:3]]
    except FileNotFoundError:
        pass
    return out


def flow_states(code: str, index: pd.DatetimeIndex) -> list[tuple[str, str, str]]:
    """외국인·프로그램 순매수의 CUSUM 경보 상태(9.21과 같은 설정: 60일 정규화, k 0.5, h 4.5).
    이후 가격과는 관계없음(9.21 재판정 · 9.268 · 9.272) — 근거에 넣지 않고 상태 칸에 흐름 상황만 표시. (이름, 상태 문구, 색 클래스) 목록."""
    from collect_investor_detail import load_detail
    from collect_program import load_program
    from flow_alarm import flow_cusum
    src = {}
    d = load_detail(code)
    if d is not None and "외국인" in d.columns:
        src["외국인"] = d["외국인"]
    pr = load_program(code)
    if pr is not None and not pr.empty:
        src["프로그램"] = pr["prog_net"]
    out = []
    for name, x in src.items():
        x = x.loc[:index[-1]].dropna()
        if len(x) < 120:
            continue
        cu = flow_cusum(x)
        for flag, word, cls in ((cu.alarm_up, "꾸준한 순매수 경보 중", "c-up"), (cu.alarm_down, "꾸준한 순매도 경보 중", "c-dn")):
            if flag.iloc[-1]:
                off = flag[~flag]
                since = flag.index[flag.index > off.index[-1]][0] if not off.empty else flag.index[0]
                out.append((name, f"{word} ({since:%m/%d}~)", cls))
                break
        else:
            out.append((name, "평소", "sub"))
    return out


def refresh_flows(caller, code: str) -> None:
    """목록 종목의 수급·프로그램·신용잔고 일별 데이터를 증분 갱신(몇 콜)."""
    import collect_credit as cc
    import collect_investor_detail as cid
    import collect_program as cp
    for mod in (cid, cp, cc):
        try:
            mod.update(caller, code)
        except Exception as e:  # 수급 갱신 실패로 페이지 생성을 막지 않는다
            print(f"{code} 수급 갱신 실패: {e}", file=sys.stderr)
STOCK_REPORT_DAYS = 60     # 종목 하나는 리포트가 드물어 섹터(20거래일)보다 길게


def stock_reports(code: str, close: float) -> str | None:
    """증권사 리포트 한 줄(텔레그램 리포트 요약, 검증이력 9.25 데이터) — 천천히 바뀌는 배경 정보라 기업 정보 카드에."""
    from sector import load_reports
    rep = load_reports()
    if rep.empty:
        return None
    updated = rep["date"].max()
    g = rep[(rep["code"] == code) & (rep["date"] >= updated - pd.Timedelta(days=STOCK_REPORT_DAYS))].sort_values("date")
    if g.empty:
        return f"{STOCK_REPORT_DAYS}일 리포트 없음 · {updated:%m/%d}"
    cnt = g["dir"].value_counts()
    parts = [f"{STOCK_REPORT_DAYS}일 {len(g)}건(↑{cnt.get('up', 0)} ↓{cnt.get('down', 0)})"]
    tp = g.dropna(subset=["tp"]).groupby("broker").tail(1)["tp"]          # 증권사별 가장 최근 목표가
    if len(tp):
        avg = float(tp.mean())
        parts.append(f"목표가 평균 {avg:,.0f}({avg / close - 1:+.0%}, {len(tp)}곳)")
    last = g.iloc[-1]
    word = {"up": "상향", "down": "하향", "flat": "유지", "new": "신규"}.get(last["dir"], "")
    parts.append(f"최근 {last['broker']} {word}".strip())
    return " · ".join(parts) + f" · {updated:%m/%d}"


NEWS_DAYS = 30


def stock_news(code: str, name: str = "") -> str | None:
    """뉴스·리포트 요약 채널에서 이 종목이 연결된 글(reports/news.py) — 개수 + 가장 최근 제목(원문 링크). 방향 판정 없음."""
    p = data_dir() / "_reports" / "news.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"code": str}, parse_dates=["date"])
    if d.empty:
        return None
    updated = d["date"].max()
    g = d[(d["code"] == code) & (d["date"] >= updated - pd.Timedelta(days=NEWS_DAYS))].sort_values(["date", "msg_id"])
    if g.empty:
        return f'{NEWS_DAYS}일 없음 <span class="sub">· {updated:%m/%d}</span>'
    own = g[g["title"].str.contains(name[:2], regex=False)] if name else g     # 제목에 종목명이 나온 글 우선
    last = (own if len(own) else g).iloc[-1]
    t = last["title"] if len(last["title"]) <= 42 else last["title"][:41] + "…"
    ch = last["channel"] if "channel" in last and isinstance(last["channel"], str) else "aicorporateanalysisdeepdive"
    link = f'https://t.me/{ch}/{int(last["msg_id"])}'
    return (f'{NEWS_DAYS}일 {len(g)}건 · {last["date"]:%m/%d} <a href="{link}" target="_blank">{html.escape(t)}</a>'
            f' <span class="sub">· {updated:%m/%d}</span>')


def pooled_outcomes() -> dict:
    """전 종목 합산 결과 분포(참고) — results/box_scenario_events.csv."""
    p = results_dir() / "box_scenario_events.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    out = {}
    for pat, g in d.groupby("pattern"):
        v = g["how"].value_counts(normalize=True)
        out[pat] = {"target": float(v.get("target", 0)), "stop": float(v.get("stop", 0)),
                    "timeout": float(v.get("timeout", 0)), "days": float(g["days"].median()), "n": int(len(g))}
    return out


def plans(bars: pd.DataFrame, st: dict) -> list[dict]:
    """시나리오 두 개의 진입·손절·목표. 진행 중 시나리오는 그때 고정된 박스, 아니면 오늘 박스 기준 '예상'."""
    n = len(bars)
    H, L, M = box_levels(bars, n - 1)
    atr = atr_pct(bars) * bars["close"].iloc[-1]
    out = []
    if st.get("kind") == "failure":
        out.append({"kind": "failure", "entry": st.get("entry", st["L"]), "stop": st["stop"], "target": st["H"],
                    "fixed": st.get("fixed_entry", False), "t2": st.get("t2"), **_st(st)})
    else:
        out.append({"kind": "failure", "entry": L, "stop": L - atr, "target": H, "fixed": False,
                    "status": "대기", "detail": f"① {L:,.0f} 아래로 마감 ② {FAIL_RECOVER}일 안에 {L:,.0f} 위로 다시 마감 ③ 다음 날 시가 매수 (손절 = 이탈 중 최저가)"})
    if st.get("kind") == "retest":
        out.append({"kind": "retest", "entry": st.get("entry", st["H"]), "stop": st["M"], "target": st["H"] + (st["H"] - st["L"]),
                    "fixed": st.get("fixed_entry", False), **_st(st)})
    else:
        out.append({"kind": "retest", "entry": H, "stop": M, "target": H + (H - L), "fixed": False,
                    "status": "대기", "detail": f"① {H:,.0f} 위로 마감 ② {RETEST_WITHIN}일 안에 {H:,.0f}까지 되밀려도 종가가 {M:,.0f} 위 ③ 다음 날 시가 매수"})
    return out


def rec_day(bars: pd.DataFrame, st: dict) -> str | None:
    c = bars["close"].to_numpy(float)
    b = int(bars.index.get_loc(st["b_date"]))
    r = next((k for k in range(b + 1, len(c)) if c[k] > st["L"]), None)
    return None if r is None else f"{bars.index[r]:%Y-%m-%d}"


def mass_days() -> set:
    """오늘의 후보(screen.py)가 기록한 대량 복귀일(복귀 섹터 ≥ 20, 9.152)."""
    try:
        return set(json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8")))
    except Exception:
        return set()


def _st(st: dict) -> dict:
    return {"status": st["status"], "detail": st["detail"]}
