"""보유 · 관심 페이지의 판단 — 장세, 추세 강도, 보유 규칙(HOLD_RULE), 셋업 추적, 근거 점수. 검증된 규칙만(docs/검증)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from box_rules import BOX, EXIT_MA, FAIL_RECOVER, MAX_HOLD
from finders import breakout_first, breakout_recent
from risk_data import STOCK_REPORT_DAYS
from v2_compression import compression_frame, current_state
from v2_config import load_baskets, results_dir

EVIDENCE_W = {"검증됨": 3.0, "유망": 2.0, "최근경향": 1.5, "약함": 1.0, "참고": 0.5}   # 검증 등급별 무게(통계 확률이 아니라 등급에 따른 판단값)
SECTOR_NET_CUT = 0.2        # 섹터 애널리스트 순상향 ±20% 이상이면 방향 근거로 봄
PANIC_DROP, PANIC_VOL = -0.05, 3.0   # 9.28 투매 정의
MARKET_TREND_GRADE = "유망"   # 9.37 가설 1 새 표본 재현(차이 +0.44R [+0.06, +0.81])
MARKET_ACTIONS: dict = {}   # build() 가 채움: reports/market_actions.active()
MARKET: dict = {"up": None, "date": None, "state": None}   # build() 가 채움: 코스피(069500) 장세


def market_state(bars: pd.DataFrame) -> dict | None:
    """코스피(069500) 장세 — 9.37 정의: 상승장 = 종가 > 60일선 그리고 60일선 상승, 하락장 = 둘 다 반대, 그 외 횡보·전환.
    며칠째인지와 9.37·9.38 결과에 따른 유리한 시나리오를 함께 돌려준다."""
    c = bars["close"]
    if len(c) < 81:
        return None
    ma60 = c.rolling(60).mean()
    up = (c > ma60) & (ma60 > ma60.shift(20))
    dn = (c < ma60) & (ma60 < ma60.shift(20))
    state = np.where(up, "상승장", np.where(dn, "하락장", "횡보·전환"))
    cur = state[-1]
    days = 1
    while days < len(state) and state[-1 - days] == cur:
        days += 1
    return {"state": str(cur), "days": days, "date": c.index[-1],
            "vs_ma60": float(c.iloc[-1] / ma60.iloc[-1] - 1), "ma60_slope": float(ma60.iloc[-1] / ma60.iloc[-21] - 1),
            **REGIME_GUIDE[str(cur)]}


# 장세별 한 줄 — 9.37·9.38·9.39·9.40 결과(센서·코스피·코스닥 표본 범위). act = 할 것, nums = 근거 숫자
REGIME_GUIDE = {
    "상승장": {"favor": "돌파 매매 ↑ (RS 70↑, 30일선 이탈까지 보유) · 가짜 이탈 쉼",
              "nums": "돌파 승률 20% · +0.35R · ×1.4 | 가짜 이탈 기대 ≈ 0"},
    "횡보·전환": {"favor": "신규 매수는 대량 복귀일만(연 4회 안팎) · 평소엔 보유 관리 · 돌파 추격 ✕",
                "nums": "대량 복귀일 가짜 이탈 +0.56R · 평소 날 −0.04R(9.153) | 돌파 무작위 수준"},
    "하락장": {"favor": "신규 매수는 대량 복귀일만(연 4회 안팎) · 돌파 ✕ · 응축 종목 ✕",
              "nums": "대량 복귀일 가짜 이탈 +0.56R · 평소 날 −0.04R(9.153) | 돌파 −1~2% | 응축 20일 뒤 −2~3%p"},
}


def kospi_uptrend(bars: pd.DataFrame) -> bool | None:
    """9.37 정의: 종가 > 60일선 그리고 60일선이 20일 전보다 높음."""
    c = bars["close"]
    if len(c) < 81:
        return None
    ma60 = c.rolling(60).mean()
    return bool(c.iloc[-1] > ma60.iloc[-1] and ma60.iloc[-1] > ma60.iloc[-21])


def sector_net(code: str) -> tuple[str, float] | None:
    """종목이 속한 테마 대표 섹터의 20거래일 애널리스트 순상향(9.25). 여러 섹터면 리포트가 많은 쪽."""
    from sector import load_summary
    secs = load_summary(MARKET.get("date")).get("sectors", {})      # 오래된 요약이면 빈 값 → 근거로 쓰지 않음
    best = None
    for b in load_baskets():
        if b["name"] in secs and any(x["code"] == code for x in b["sensors"]):
            v = secs[b["name"]]
            if v.get("net") is not None and (best is None or v["n"] > best[2]):
                best = (b["target"]["name"], v["net"], v["n"])
    return (best[0], best[1]) if best else None


def stock_report_tilt(code: str) -> int:
    """종목 리포트 60일 상향 − 하향 (±2건 이상일 때만 방향으로 봄)."""
    try:
        from sector import load_reports
        rep = load_reports()
        g = rep[(rep["code"] == code) & (rep["date"] >= rep["date"].max() - pd.Timedelta(days=STOCK_REPORT_DAYS))]
        d = int((g["dir"] == "up").sum() - (g["dir"] == "down").sum())
        return d if abs(d) >= 2 else 0
    except Exception:
        return 0


def trend_components(bars: pd.DataFrame, code: str | None = None) -> dict:
    """보유 판단 재료(9.81 · 9.86 · 9.87): 추세 강도 4요소 + 5일선 위치 · 볼린저 %b · 폭 · 5일 수익률 · 프로그램 60일(코드 주면)."""
    c, h = bars["close"].to_numpy(float), bars["high"].to_numpy(float)
    if len(c) < 253:
        return {}
    r = lambda k: c[-1] / c[-1 - k] - 1
    m20, sd = c[-20:].mean(), c[-20:].std(ddof=1)
    out = {"ma60": c[-1] / c[-60:].mean() - 1, "ma120": c[-1] / c[-120:].mean() - 1, "hi52": c[-1] / h[-252:].max() - 1,
           "rs": 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252), "ma5": c[-1] / c[-5:].mean() - 1,
           "bbp": (c[-1] - (m20 - 2 * sd)) / (4 * sd) if sd > 0 else np.nan, "bbw": 4 * sd / m20, "r5": r(5)}
    if code:
        try:
            from collect_program import load_program
            pg = load_program(code)
            if pg is not None and len(pg) >= 45:
                t = pg.iloc[-60:]
                out["prog60"] = float(t["prog_net"].sum() / t["value"].sum()) if t["value"].sum() else np.nan
                from collect_investor_detail import load_detail
                iv = load_detail(code)
                if iv is not None and len(iv) >= 15:                  # 9.267 · 9.268: 기관합계 20일 누적 ÷ 거래대금
                    v20 = pg["value"].iloc[-20:].sum()
                    out["inst20"] = float(iv["기관합계"].iloc[-20:].sum() * 1e6 / v20) if v20 else np.nan
        except Exception:
            pass
    return out


def absorption(code: str, bars: pd.DataFrame, last: int = 20) -> tuple | None:
    """9.269 · 9.271: 최근 last거래일(하락장이 이어진 날 안, 최대 20) 안 마지막 이탈일(음봉 · 30일 박스 하단 또는 60일 최저 종가 아래 마감)의 외인 + 기관 수급.
    (날짜, "흡수" | "매도") — 흡수 = 순매수이면서 20일 중 최대, 매도 = 순매도. 그 사이면 None."""
    try:
        from collect_investor_detail import load_detail
        from collect_program import load_program
        iv, pg = load_detail(code), load_program(code)
        if iv is None or pg is None or iv.empty or pg.empty:
            return None
        o, c, l = bars["open"], bars["close"], bars["low"]
        brk = (c < o) & ((c < l.rolling(BOX).min().shift(1)) | (c < c.rolling(60).min().shift(1)))
        F = ((iv["외국인"] + iv["기관합계"]) * 1e6 / pg["value"]).reindex(bars.index)
        if last < 1:
            return None
        days = brk.iloc[-last:][brk.iloc[-last:]].index
        if not len(days):
            return None
        d = days[-1]
        f, fmax = F.get(d), F.loc[:d].iloc[-20:].max()
        if f is None or f != f:
            return None
        return (d, "흡수") if f > 0 and f >= fmax else (d, "매도") if f < 0 else None
    except Exception:
        return None


def trend_pct(bars: pd.DataFrame) -> float | None:
    """오늘의 후보 200종목(전날 저장 분포) 안에서 네 요소 백분위의 평균. 분포 파일이 없으면 None."""
    f = results_dir() / "scenario" / "trend_xs.csv"
    me = trend_components(bars)
    if not f.exists() or not me:
        return None
    xs = pd.read_csv(f, index_col=0)
    return float(np.mean([(xs[k].dropna() < v).mean() for k, v in me.items() if k in xs]))


TREND_TOP = 0.80            # 추세 강도 상위 20%
TREND_STRONG = 0.95         # 상위 5% = (강함) — 상승장만(9.88 · 9.93: 상승장은 계단, 횡보 · 하락장은 아님)

# 장세별 보유 판단(9.81 · 9.85 · 9.86 · 9.88): (기준 요소, 상위 문구, 하위 문구 또는 None, 등급)
HOLD_RULE = {"상승장": ("trend", "보유 유리", "약세", "최근경향"),
             "하락장": ("trend", "하락장 강한 종목", None, "약함"),      # 9.363(2026-12-25 사용자 승인): "이익 실현 고려 · 검증됨"에서 낮춤, PBR 상단이면 내지 않음
             "횡보·전환": ("ma60", "되돌림 주의", None, "최근경향")}
# 겹치지 않는 참고(약함) 요소 — 상위 20%일 때만 태그(9.87). (요소, 태그)
HOLD_WEAK = {"상승장": [("bbw", "변동성 큼 +"), ("r5", "단기 강세 +"), ("inst20", "기관 누적 매수 −")],
             "하락장": [("bbp", "밴드 상단 −"), ("bbw", "변동성 큼 +"), ("prog60", "프로그램 누적 매수 −"), ("inst20", "기관 누적 매수 −")],
             "횡보·전환": [("ma5", "단기 과열 −"), ("inst20", "기관 누적 매수 −")]}
# inst20(9.267 · 9.268): 기관합계 20일 누적 상위 20%는 추세 강도를 맞춰도 세 장세 · 두 기간 모두 이후 덜 오름(약함, 강한 종목에서 −1%p 안팎)


def xs_pct(comp: dict) -> dict:
    """오늘의 후보 200종목(전날 저장) 분포 안 백분위. 추세 강도 = 네 요소 백분위 평균."""
    f = results_dir() / "scenario" / "trend_xs.csv"
    if not f.exists() or not comp:
        return {}
    xs = pd.read_csv(f, index_col=0)
    out = {k: float((xs[k].dropna() < v).mean()) for k, v in comp.items() if k in xs and v == v}
    if all(k in out for k in ("ma60", "ma120", "hi52", "rs")):
        out["trend"] = float(np.mean([out[k] for k in ("ma60", "ma120", "hi52", "rs")]))
    return out


# 가짜 이탈 매수 후 k일째 종가 위치(진입가 대비 R) → 이후 손절로 끝날 비율(9.92, 2016~ 전체 7,675건, 평소 59%). 구간 < −0.5 · −0.5~0 · 0~+0.5 · ≥ +0.5R
FAIL_EARLY = {1: (0.80, 0.59, 0.44, 0.45), 2: (0.81, 0.58, 0.39, 0.36), 3: (0.82, 0.56, 0.39, 0.29)}


def fail_early_line(o, c, e: int, d: int, stop: float) -> str | None:
    """매수 후 1~3일째(3일 넘으면 3일째 값) 종가 위치로 손절 확률 — 판단이 아니라 기대치 안내(9.92: 일찍 정리해도 나아지지 않음)."""
    if d < 1 or o[e] <= stop:
        return None
    k = min(d, 3)
    m = (c[e + k - 1] - o[e]) / (o[e] - stop)
    p = FAIL_EARLY[k][int(np.searchsorted([-0.5, 0, 0.5], m, side="right"))]
    cmp = "평소의 절반" if p <= 0.30 else "평소보다 낮음" if p < 0.54 else "평소보다 높음" if p > 0.64 else "평소 수준"   # 평소 59%
    return f"{k}일째 {m:+.1f}R · 손절 확률 {p:.0%} ({cmp}) · 손절선 지키며 보유"


def _first_exit(idx: pd.DatetimeIndex, e: int, events: list[tuple[str, np.ndarray]], limit: int) -> dict:
    """청산 사건 가운데 가장 먼저 일어난 것 하나 — 규칙상 거래는 거기서 끝난다. 같은 날이면 events 앞쪽(손절)이 먼저.
    limit = 보유 기한(거래일). 돌려주는 값: act(화면 문구) · event · date · ago(그 뒤 지난 거래일, 0 = 오늘)."""
    hits = [(int(np.argmax(m)), k, name) for k, (name, m) in enumerate(events) if m.any()]
    if len(idx) - e > limit:
        hits.append((limit, len(events), f"{limit}일 기한"))
    if not hits:
        return {"act": "보유", "event": None, "date": None, "ago": None}
    i, _, name = min(hits)
    return {"act": f"{name}({idx[e + i]:%m/%d}) → 정리", "event": name, "date": idx[e + i], "ago": len(idx) - 1 - (e + i)}


def setup_track(bars: pd.DataFrame, buy_date) -> dict | None:
    """매수일 차트에서 셋업을 찾아 규칙대로 추적. 돌파(9.68 · 9.72): 신호일 종가 − 1ATR 손절, 종가 < 30일선, 최대 120일.
    가짜 이탈(9.18): 이탈~복귀 최저가 손절, 박스 상단 목표, 20일. 못 찾으면 None(일반 보유)."""
    if buy_date is None:
        return None
    idx = bars.index
    e = int(idx.searchsorted(buy_date))
    if e > len(idx) or e < BOX + 60:                        # e == len: 오늘 매수(아직 매수일 봉 없음)
        return None
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    Hs = bars["high"].rolling(BOX).max().shift(1).to_numpy()
    Ls = bars["low"].rolling(BOX).min().shift(1).to_numpy()
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    ma50 = pd.Series(c).rolling(EXIT_MA).mean().to_numpy()
    n, d = len(c) - 1, len(c) - e
    for t in range(e - 1, e - 4, -1):                       # 매수일 1~3일 전 첫 돌파
        if c[t] > Hs[t] and c[t - 1] <= Hs[t - 1]:
            stop = c[t] - atr[t]
            x = _first_exit(idx, e, [("손절선 닿음", l[e:] <= stop), ("30일선 이탈", c[e:] < ma50[e:])], 120)
            return {"kind": "돌파", "sig": idx[t], "d": d, "limit": 120, "stop": float(stop), "target": None, **x,
                    "line": f"손절 {stop:,.0f} ({stop / c[n] - 1:+.1%}) · 30일선 {ma50[n]:,.0f} ({ma50[n] / c[n] - 1:+.1%}) · D+{d}"}
    for r in range(e - 1, e - 4, -1):                       # 매수일 1~3일 전 복귀
        for b in range(r - 1, r - FAIL_RECOVER - 1, -1):
            if c[b] < Ls[b] and all(c[k] <= Ls[b] for k in range(b, r)) and c[r] > Ls[b]:
                stop, tgt = l[b:r + 1].min(), Hs[b]
                x = _first_exit(idx, e, [("손절선 닿음", l[e:] <= stop), ("목표 도달", h[e:] >= tgt)], MAX_HOLD)
                return {"kind": "가짜 이탈", "sig": idx[r], "d": d, "limit": MAX_HOLD, "stop": float(stop), "target": float(tgt), **x,
                        "line": f"손절 {stop:,.0f} ({stop / c[n] - 1:+.1%}) · 목표 {tgt:,.0f} ({tgt / c[n] - 1:+.1%}) · D+{d}/{MAX_HOLD}",
                        "early": fail_early_line(o, c, e, d, stop) if x["act"] == "보유" else None}
    return None


_FUNDA_CACHE: dict = {}
STRONG_DOWN_TAIL = "이후 20일 시장보다 조금 뒤처지는 경향(참고 · 약함)"   # 9.363: 상장폐지 종목 포함, 대상 평균 대비 −1.06 / −0.50%p
PBR_TOP = 0.80              # 9.129: 횡보 · 하락장 약세 판단 종목이 PBR 5년 상위 20%면 약세 신호 약함


def pbr_band(code: str, bars: pd.DataFrame) -> float | None:
    """오늘 PBR(종가 ÷ 공시일 기준 자본)의 자기 직전 1,250거래일 백분위. 자료 없으면 None."""
    try:
        if "f" not in _FUNDA_CACHE:
            from client import dart_dir
            from valuation import stock_fundamentals
            _FUNDA_CACHE["f"] = stock_fundamentals(pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str}))
        from valuation import _asof
        f = _FUNDA_CACHE["f"].get(code, {})
        if "eq" not in f:
            return None
        eq = _asof(f["eq"], "equity", bars.index)
        ser = (bars["close"] / eq.where(eq > 0)).iloc[-1251:].dropna()
        if len(ser) < 250:
            return None
        return float((ser <= ser.iloc[-1]).mean())
    except Exception:
        return None


def holding_view(code: str, bars: pd.DataFrame, hold: dict) -> tuple[str, list, str, dict]:
    """보유 종목: (머리 문구, 줄 목록, 등급, 자세한 값). 오늘 새로 산다면 기준 — 평단 없음.
    등급은 추세 판단(verdict)의 등급이다 — 머리 문구가 셋업 추적(손절선 닿음 등)이면 그 문구의 등급이 아니다(자세한 값으로 구분)."""
    state = (MARKET.get("state") or {}).get("state")
    pc = xs_pct(trend_components(bars, code))
    lines, grade, verdict = [], "", "판단 없음"
    rule = HOLD_RULE.get(state)
    if rule and rule[0] in pc:
        v = pc[rule[0]]
        if v >= TREND_TOP:
            verdict, grade = rule[1] + (" (강함)" if v >= TREND_STRONG and state == "상승장" else ""), rule[3]   # (강함)은 상승장만(9.93: 횡보 상위 5% 엇갈림)
        elif rule[2] and v <= 1 - TREND_TOP:
            verdict, grade = rule[2], rule[3]
    if verdict.startswith(("되돌림 주의", "하락장 강한 종목")):
        pb = pbr_band(code, bars)
        if pb is not None and pb >= PBR_TOP:
            if state == "하락장":
                verdict, grade = "판단 없음", ""                     # 9.363: PBR 상단은 이후 뒤처지지 않음(+0.16 / +0.60%p)
            else:
                verdict += " · PBR 상단"                             # 9.128 · 9.129: 이 경우 약세 신호가 약함(근거는 접힌 칸)
    label = "60일선 위치" if rule and rule[0] == "ma60" else "추세 강도"
    rank = f"{label} 상위 {max(1, round((1 - pc[rule[0]]) * 100))}%" if rule and rule[0] in pc else "추세 강도 계산 전"
    weak = [tag for k, tag in HOLD_WEAK.get(state, []) if pc.get(k, 0) >= TREND_TOP]
    trk = setup_track(bars, hold.get("buy_date"))
    tail = f" ({grade})" if grade and grade != "최근경향" else ""      # 최근경향은 화면에 안 씀(사용자: 지저분함) — 뜻은 맨 아래 주석
    if trk:
        head = f"보유 · {trk['kind']}({trk['sig']:%m/%d}) → {trk['act']}"
        lines.append(("warn" if trk["act"] != "보유" else "ok", trk["line"]))
        if trk.get("early"):
            lines.append(("info", trk["early"]))
        lines.append(("info", f"{state or '장세'} · {rank} → {verdict}{tail}"))
    else:
        head = f"보유 · {rank} → {verdict}{tail}"
        if hold.get("buy_date") is not None:
            lines.append(("info", f"매수일 {hold['buy_date']:%m/%d}에 셋업 없음 → 일반 보유로 판단"))
    if verdict == "하락장 강한 종목":
        lines.append(("info", f"{verdict} · {STRONG_DOWN_TAIL}"))
    ab = absorption(code, bars, min(20, int((MARKET.get("state") or {}).get("days") or 0))) if state == "하락장" else None
    if ab:                                                       # 9.269 · 9.271: 흡수 − 매도 20일 차이 검증됨(추세 강도와 무관), 단독 매수 신호는 아님
        lines.append(("ok" if ab[1] == "흡수" else "warn",
                      f"{ab[0]:%m/%d} 이탈일 외인·기관 " + ("받아 줌 → 판 경우보다 이후 나음 (검증됨)" if ab[1] == "흡수" else "매도 → 받아 준 경우보다 이후 약함 (검증됨)")))
    if weak:
        lines.append(("info", "참고(약함): " + " · ".join(weak)))
    day = lambda t: f"{t:%Y-%m-%d}"
    detail = {"rank": rank, "trend_verdict": verdict, "trend_grade": grade,
              "track": {"kind": trk["kind"], "sig": day(trk["sig"]), "d": trk["d"], "limit": trk["limit"], "stop": trk["stop"], "target": trk["target"],
                        "act": trk["act"], "event": trk["event"], "event_date": day(trk["date"]) if trk["date"] is not None else None,
                        "event_ago": trk["ago"]} if trk else None,
              "absorb": {"date": day(ab[0]), "side": ab[1], "grade": "검증됨"} if ab else None}
    return head, lines, grade, detail


def evidence(code: str, bars: pd.DataFrame, st: dict, fl: list, active: list) -> tuple[list, list]:
    """찬성·반대 방향 근거 [(문구, 등급)]. 위험(응축·관리선·거래량)은 방향이 아니라 여기 넣지 않는다."""
    pro, con = [], []
    a = active[0] if active else None
    if a and a["kind"] == "failure" and a.get("t2"):
        pro.append(("T² 동반 가짜 이탈", "검증됨"))
    if a and a["kind"] == "retest":                       # 9.38: 코스피 상승 추세에서만 방향 일치(두 코스피 표본 +0.84·+0.86%p)
        if MARKET["up"]:
            pro.append(("돌파 리테스트 · 코스피 상승 추세", "약함"))
        elif MARKET["up"] is False:
            con.append(("코스피 상승 추세 아닌 돌파", "약함"))
    # 복귀 캔들 종가 위치는 근거로 붙이지 않고 오늘의 후보 승률 모형에 넣었다(9.48)
    if a and a["kind"] == "failure" and MARKET_TREND_GRADE and MARKET["up"]:
        con.append(("코스피 상승 추세 중 혼자 이탈", MARKET_TREND_GRADE))
    sn = sector_net(code)
    if sn and abs(sn[1]) >= SECTOR_NET_CUT:
        (pro if sn[1] > 0 else con).append((f"섹터 애널리스트 {sn[1]:+.0%}", "유망"))
    c, v = bars["close"], bars["volume"]
    ex_today = float(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 1 else 0.0
    vr = float(v.iloc[-1] / v.iloc[-21:-1].mean()) if len(v) > 21 else 0.0
    if ex_today <= PANIC_DROP and vr >= PANIC_VOL:
        con.append(("투매 당일", "유망"))
    # 외국인 · 프로그램 CUSUM 경보는 근거에서 뺌(2026-10-09 사용자 결정): 790종목 · 2016 – 재판정 · 장세별(9.268) · 급변 · 가속(9.272) 모두 아님. 상태 칸 표시만 남김
    st_m = MARKET.get("state") or {}
    cs_ = current_state(compression_frame(bars)) if st_m.get("state") == "하락장" else None
    if cs_ and cs_["compressed"]:                          # 9.39: 하락장 응축은 20일 뒤 평소보다 −1.9~−2.9%p (4표본 CI < 0)
        con.append(("하락장 응축", "유망"))
    state = st_m.get("state")
    tp = trend_pct(bars) if state in ("상승장", "하락장") else None
    if tp is not None and tp >= TREND_TOP:
        if state == "하락장":
            pb = pbr_band(code, bars)
            if pb is None or pb < PBR_TOP:
                con.append(("하락장 추세 강도 상위", "약함"))        # 9.363: 검증됨 → 약함, PBR 상단은 뒤처지지 않음
        else:
            pro.append(("상승장 추세 강도 상위", "최근경향"))        # 9.85: +2.4%p, 두 반쪽 모두 플러스
    tilt = stock_report_tilt(code)
    if tilt:
        (pro if tilt > 0 else con).append((f"종목 리포트 {'상향' if tilt > 0 else '하향'} 우세", "참고"))
    return pro, con


def evidence_verdict(pro: list, con: list) -> str:
    """"찬성 우세 · 신뢰 낮음" 같은 한 마디(텔레그램 요약용). 근거가 없으면 "방향 근거 없음"."""
    wp = sum(EVIDENCE_W[g] for _, g in pro)
    wc = sum(EVIDENCE_W[g] for _, g in con)
    if wp + wc == 0:
        return "방향 근거 없음"
    top = max(EVIDENCE_W[g] for _, g in pro + con)
    trust = "신뢰 보통" if top >= 3 else "신뢰 낮음~보통" if top >= 2 else "신뢰 낮음"
    side = "찬성 우세" if wp > wc * 1.5 else "반대 우세" if wc > wp * 1.5 else "팽팽"
    return f"{side} · {trust}"


def breakout_signal(bars: pd.DataFrame, code: str) -> dict | None:
    """상승장 관심 종목 — 오늘의 후보와 같은 돌파 규칙(9.62 · 9.68 · 9.72): RS 70 이상 첫 돌파 → 다음날 시가, 손절 돌파일 종가 − 1ATR, 30일선 청산."""
    x = breakout_first(bars, {}) or breakout_recent(bars, {})
    if not x:
        return None
    rs = xs_pct(trend_components(bars, code)).get("rs")
    return {**x, "rs": rs, "first": bool(breakout_first(bars, {}))}
