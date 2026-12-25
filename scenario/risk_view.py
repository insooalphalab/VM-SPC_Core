"""보유 · 관심 페이지의 칸 그리기(HTML) — 차트, 조건 카드, 판단 근거, 참고 자료, 오늘 할 일."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
from box_rules import BOX, EXIT_MA, FAIL_RECOVER
from risk_data import ACTIVE, BAND, STOCK_REPORT_DAYS, box_levels, company
from risk_judge import (
    EVIDENCE_W,
    HOLD_RULE,
    MARKET,
    MARKET_ACTIONS,
    breakout_signal,
    evidence,
    evidence_verdict,
    holding_view,
    pbr_band,
    trend_components,
    xs_pct,
)
from trend_lines import chart_lines, line_val
from v2_config import results_dir

CHART_DAYS = 90


REF_REPORT_ROWS, REF_EVENT_DAYS = 10, 90


def _eok(v: float) -> str:
    """원 → 억 원(부호 포함)."""
    return "–" if v is None or not np.isfinite(v) else f"{v / 1e8:+,.0f}억"


def reference_html(code: str, bars: pd.DataFrame, close: float) -> str:
    """종목 탭 맨 아래 접힌 "참고 자료(트래커)" — 판단에 쓰지 않는 사실 정보만(9.17 · 9.82 · 9.106: 이후 방향 정보 없음)."""
    parts = []
    # 1 리포트 60일 목록
    try:
        from sector import load_reports
        rep = load_reports()
        g = rep[(rep["code"] == code) & (rep["date"] >= rep["date"].max() - pd.Timedelta(days=STOCK_REPORT_DAYS))]
        g = g.sort_values("date", ascending=False).head(REF_REPORT_ROWS)
        arrow = {"up": "↑", "down": "↓", "flat": "→", "new": "신규"}
        rows = "".join(f'<tr><td>{d:%m/%d}</td><td>{html.escape(str(b))}</td><td>{arrow.get(x, "")}</td>'
                       f'<td>{"" if pd.isna(t) else f"{t:,.0f}"}</td><td>{"" if pd.isna(t) else f"{t / close - 1:+.0%}"}</td></tr>'
                       for d, b, x, t in zip(g["date"], g["broker"], g["dir"], g["tp"]))
        parts.append(f'<h4>리포트 (최근 {STOCK_REPORT_DAYS}일, 최신 {REF_REPORT_ROWS}건)</h4>' +
                     (f'<table><tr><th>날짜</th><th>증권사</th><th></th><th>목표가</th><th>현재가 대비</th></tr>{rows}</table>' if rows else '<p>없음</p>'))
    except Exception:
        pass
    # 2 실적 — 최근 5분기 매출 · 영업이익 YoY · QoQ · 이익률
    try:
        from client import dart_dir
        from fundamentals import quarterly
        fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
        fin = fin[fin["stock_code"] == code]
        if not fin.empty:
            rv = quarterly(fin, "rev").set_index(["year", "q"])["value"]
            op = quarterly(fin, "op").set_index(["year", "q"])["value"]
            keys = list(rv.index)[-5:]

            def yoy(s_, y, q):
                b_ = s_.get((y - 1, q))
                a_ = s_.get((y, q))
                return a_ / b_ - 1 if a_ is not None and b_ is not None and b_ > 0 else None

            prev = lambda y, q: (y - 1, 4) if q == 1 else (y, q - 1)
            fmt = lambda v: "–" if v is None or not np.isfinite(v) else f"{v:+.0%}"
            rows = ""
            for y, q in reversed(keys):
                r_, o_ = rv.get((y, q)), op.get((y, q))
                qq = op.get(prev(y, q))
                qoq = o_ / qq - 1 if o_ is not None and qq is not None and qq > 0 else None
                opm = o_ / r_ if r_ and o_ is not None else None
                rows += (f'<tr><td>{str(y)[2:]}Q{q}</td><td>{(r_ or 0) / 1e8:,.0f}</td><td>{fmt(yoy(rv, y, q))}</td>'
                         f'<td>{(o_ or 0) / 1e8:,.0f}</td><td>{fmt(yoy(op, y, q))}</td><td>{fmt(qoq)}</td>'
                         f'<td>{"–" if opm is None else f"{opm:.1%}"}</td></tr>')
            parts.append('<h4>실적 (억 원, DART)</h4><table><tr><th>분기</th><th>매출</th><th>YoY</th><th>영업이익</th><th>YoY</th>'
                         f'<th>QoQ</th><th>이익률</th></tr>{rows}</table>')
    except Exception:
        pass
    # 3 공시 90일(자본 정책 — 자기주식 · 유상증자 · 전환사채)
    try:
        from client import dart_dir
        ev = pd.read_csv(dart_dir() / "events.csv", dtype={"stock_code": str, "rcept_dt": str})
        ev = ev[(ev["stock_code"] == code) & (pd.to_datetime(ev["rcept_dt"]) >= bars.index[-1] - pd.Timedelta(days=REF_EVENT_DAYS))]
        li = "".join(f'<li>{pd.Timestamp(d):%m/%d} {html.escape(str(n))}</li>'
                     for d, n in sorted(zip(ev["rcept_dt"], ev["report_nm"]), reverse=True))
        parts.append(f'<h4>공시 (최근 {REF_EVENT_DAYS}일, 자본 정책)</h4>' + (f'<ul>{li}</ul>' if li else '<p>없음</p>'))
    except Exception:
        pass
    # 4 수급 — 20 · 60일 누적(억 원)과 거래대금 대비 비중
    try:
        import collect_investor_detail as cid
        import collect_program as cp
        inv, prog = cid.load_detail(code), cp.load_program(code)
        val = (bars["close"] * bars["volume"]).astype(float)
        src = []
        if inv is not None and not inv.empty:
            iv = inv.reindex(bars.index) * 1e6
            src += [("외국인", iv["외국인"]), ("기관(금투 제외)", iv["기관합계"] - iv["금융투자"]), ("연기금", iv["연기금"])]
        if prog is not None and not prog.empty:
            src.append(("프로그램", prog["prog_net"].reindex(bars.index)))
        rows = ""
        for nm, x in src:
            cells = ""
            for n in (20, 60):
                s_, v_ = x.iloc[-n:].sum(min_count=1), val.iloc[-n:].sum()
                share = "" if not v_ or not np.isfinite(s_) else f"{s_ / v_:+.1%}"
                cells += f'<td>{_eok(s_)}</td><td>{share}</td>'
            rows += f'<tr><td>{nm}</td>{cells}</tr>'
        if rows:
            parts.append('<h4>수급 누적 (거래대금 대비)</h4><table><tr><th></th><th>20일</th><th></th><th>60일</th><th></th></tr>'
                         + rows + '</table>')
    except Exception:
        pass
    # 5 밸류 — 지금 · 5년 범위
    try:
        co = company(code, bars)
        vl = []
        if co.get("per") is not None and co.get("per_rng"):
            vl.append(f'PER {co["per"]:.1f}배 · 5년 {co["per_rng"][0]:.1f}~{co["per_rng"][1]:.1f} (위치 {co["per_pct"]:.0%})')
        if co.get("pbr") is not None and co.get("pbr_rng"):
            vl.append(f'PBR {co["pbr"]:.2f}배 · 5년 {co["pbr_rng"][0]:.2f}~{co["pbr_rng"][1]:.2f} (위치 {co["pbr_pct"]:.0%})')
        if vl:
            parts.append('<h4>밸류</h4><p>' + "<br>".join(vl) + '</p>')
    except Exception:
        pass
    if not parts:
        return ""
    return ('<details class="fold"><summary>참고 자료 (트래커) — 판단에 쓰지 않음</summary>' + "".join(parts)
            + '<p class="sub">리포트 · 공시 · 실적 · 수급은 검증에서 이후 방향을 알려 주지 않았다(9.15 · 9.17 · 9.82 · 9.106) — 예외는 보유 판단의 하락장 이탈일 수급(9.269)과 기관 누적 매수(약함). 기업 상태 점검용.</p></details>')


def basis_html(code: str, bars: pd.DataFrame, st: dict, hold: dict | None) -> str:
    """승률 · 판단 산출 근거(접힘). 관심 = 오늘의 후보와 같은 승률 계산을 항목별로, 보유 = 장세별 순위 판단의 재료."""
    state = (MARKET.get("state") or {}).get("state") or "횡보·전환"
    parts = []
    if hold:
        comp = trend_components(bars, code)
        pc = xs_pct(comp)
        rule = HOLD_RULE.get(state)
        names = {"ma60": "60일선 대비", "ma120": "120일선 대비", "hi52": "52주 고가 대비", "rs": "RS(3–12개월 가중 수익률)"}
        rows = "".join(f'<tr><td>{nm}</td><td>{comp[k]:+.1%}</td><td>상위 {max(1, round((1 - pc[k]) * 100))}%</td></tr>'
                       for k, nm in names.items() if k in comp and k in pc)
        if rows:
            parts.append('<h4>추세 강도 재료 (오늘의 후보 모집단 안 순위, 전날 기준)</h4>'
                         f'<table><tr><th>항목</th><th>값</th><th>순위</th></tr>{rows}</table>')
        if "trend" in pc:
            parts.append(f'<p>추세 강도 = 네 항목 백분위 평균 → 상위 {max(1, round((1 - pc["trend"]) * 100))}%. '
                         f'판단 기준({state}): {"60일선 위치" if rule and rule[0] == "ma60" else "추세 강도"} 상위 20% → '
                         f'{(rule[1] if rule else "판단 없음")}{(" · 하위 20% → " + rule[2]) if rule and rule[2] else ""}. 상승장 상위 5%는 (강함).</p>')
        parts.append('<p>근거: 9.81 · 9.363(장세별 추세 강도) · 9.86(횡보 60일선) · 9.93(문턱). 이후 20일 시장 대비 초과수익 기준.</p>')
        if state == "하락장":
            parts.append('<p>이탈일 수급(9.269 · 9.271): 하락장에서 음봉으로 박스 하단 · 60일 최저 종가를 깬 날, 외인 + 기관이 20일 중 최대로 순매수한 종목은 '
                         '같은 날 순매도한 종목보다 이후 20일 시장 대비 +2.2%p(+3.3% vs +1.1%, 두 기간 · 추세 강도 3분위 모두 같은 방향). '
                         '그날 사는 신호는 아니다 — 단독 매매는 손절 폭을 바꿔도 2021 – 2023에 0 근처.</p>')
        parts.append('<p>기관 누적 매수(9.267 · 9.268, 약함): 기관합계 20일 누적 순매수 ÷ 거래대금 상위 20%는 추세 강도를 맞춰도 세 장세 · 두 기간 모두 '
                     '이후 20일 덜 올랐다(−0.4 – −0.8%p, 이미 강한 종목에서 −1%p 안팎).</p>')
        pb = pbr_band(code, bars)
        if pb is not None and state in ("횡보·전환", "하락장"):
            parts.append(f'<h4>PBR 상단 (지금 자기 5년 중 상위 {max(1, round((1 - pb) * 100))}%)</h4>'
                         '<p>PBR(종가 ÷ 공시일 기준 자본)이 자기 5년 중 상위 20%면 횡보장은 판단 뒤에 "PBR 상단"을 붙이고, 하락장은 "하락장 강한 종목" 판단을 내지 않는다(9.363). 횡보 · 하락장의 약세 판단 종목 중 이 경우는 '
                         '이후 20일 시장 대비 +1.0–1.4%p 덜 약했다 — 시장이 이미 비싸게 쳐주는 주도주라 버틴 쪽(9.128).</p>'
                         '<p>밴드 문턱 · 기간 · 강도 문턱을 바꾼 18개 조합 중 하락장 14개 · 횡보 16개에서 성립, 2021 이후 두 반쪽 같은 방향(9.129). '
                         '상승장은 2016–2021에 반대라 쓰지 않음.</p>')
        title = "판단 산출 근거"
    else:
        try:
            import finders as sc
            table = sc.winrate_table()
            fns = (sc.breakout_first, sc.breakout_recent) if state == "상승장" else (sc.failure_entry, sc.failure_recent)
            x = next((y for y in (f(bars, st) for f in fns) if y), None)
        except Exception as e:
            x, table = None, None
            parts.append(f'<p>계산 생략: {html.escape(str(e))}</p>')
        if x is None:
            parts.append(f'<p>오늘 {state} 규칙에 맞는 셋업이 없어 승률을 계산하지 않음.</p>')
        elif x.get("kind") == "breakout":
            c = (table or {}).get("breakout_rs", {}).get(state) or {}
            parts.append('<h4>돌파 승률 = 묶음 통계 (종목별 모형 없음)</h4>'
                         f'<p>{state} · RS 70 이상 30일 박스 첫 돌파 {c.get("n", "–")}건(2016–): 승률 {c.get("win", 0):.1%} · '
                         f'기대값 {c.get("R", 0):+.2f}R · 수익 배수 ×{(c.get("pf") or 0):.2f}. 청산 = 손절 돌파일 종가 − 1ATR · 30일선 · 120일(9.62 · 9.72 · 9.251).</p>')
        else:
            if st.get("b_date") is not None:
                x["prog_z"] = sc.program_z(code, bars, st["b_date"])
            r = sc.rate(x, state, table)
            m = (table or {}).get("model")
            if m:
                cf = m["coef"]
                dep = min(max(x.get("depth") or 0, 0.0), m["depth_cap"])
                cpos = x["cpos"] if x.get("cpos") is not None else m.get("cpos_mean", 0.75)
                pz = x["prog_z"] if x.get("prog_z") is not None else m.get("prog_z_mean", 0.0)
                items = [("상수", "", cf[0]), ("T² 동반", "예" if x.get("t2") else "아니오", cf[1] * float(bool(x.get("t2")))),
                         ("장세 횡보·전환", "예" if state == "횡보·전환" else "아니오", cf[2] * (state == "횡보·전환")),
                         ("장세 하락장", "예" if state == "하락장" else "아니오", cf[3] * (state == "하락장")),
                         (f"이탈 깊이(상한 {m['depth_cap']:.0%})", f"{dep:.1%}", cf[4] * dep)]
                if len(cf) > 5:
                    items.append(("복귀 캔들 종가 위치", f"{cpos:.2f}" + ("" if x.get("cpos") is not None else " (평균값)"), cf[5] * cpos))
                if len(cf) > 6:
                    items.append(("이탈일 프로그램 매도 z", f"{pz:+.2f}" + ("" if x.get("prog_z") is not None else " (평균값)"), cf[6] * pz))
                if len(cf) > 7:
                    items.append(("2021 이후 × 횡보 보정", "예" if state == "횡보·전환" else "아니오", cf[7] * (state == "횡보·전환")))
                z = sum(v for *_, v in items)
                rows = "".join(f'<tr><td>{a}</td><td>{b}</td><td>{v:+.3f}</td></tr>' for a, b, v in items)
                parts.append('<h4>승률 = 로지스틱 모형 (9.45 · 9.48 · 9.79 · 9.85)</h4>'
                             f'<table><tr><th>항목</th><th>값</th><th>계수 × 값</th></tr>{rows}'
                             f'<tr><td><b>합계 z</b></td><td></td><td><b>{z:+.3f}</b></td></tr></table>'
                             f'<p>승률 = 1 ÷ (1 + e<sup>−z</sup>) = <b>{1 / (1 + np.exp(-z)):.1%}</b> · 비용 0.3% 뺀 수익 > 0 기준. '
                             f'뒤 기간(2021-06–) AUC {(m.get("검증_2021_06_이후") or {}).get("AUC", "–")}.</p>')
            if r.get("R") is not None:
                t2txt = "T² 동반" if x.get("t2") else "T² 없음"
                parts.append(f'<h4>기대값 · 수익 배수 = 같은 묶음({t2txt} · {state}) 통계</h4>'
                             f'<p>{r.get("n_hist", 0):,}건: 기대값 {r["R"]:+.2f}R · 수익 배수 ×{(r.get("pf") or 0):.2f} · '
                             f'같은 손절 · 목표로 무작위 날 샀을 때 승률(평소) {(r.get("ctrl_win") or 0):.0%}. 청산 = 손절 이탈 저점 · 목표 박스 상단 · 20일.</p>')
            if x.get("depth") is not None:
                star = "★" if x["depth"] >= sc.FULL_STAR else "☆" if x["depth"] >= sc.HALF_STAR else "없음(얕은 이탈)"
                pb = sc.pbr_low(code, bars, st["b_date"]) if st.get("b_date") is not None else None
                parts.append(f'<p>별: 깊이 {x["depth"]:.1%} → {star}'
                             + (" · 이탈일 PBR 5년 하위 10% → ☆ 추가(9.121)" if pb and state != "상승장" else "") + '.</p>')
        title = "승률 산출 근거"
    return f'<details class="fold"><summary>{title}</summary>{"".join(parts)}</details>'


SUMMARY: list[dict] = []    # build() 동안 종목별 가이드 요약을 모아 results/scenario/summary.json 으로 (텔레그램이 읽음)


def _verified_text() -> dict:
    """가짜 이탈 + T² 검증 수치(9.27) — 결과 파일에서 읽고, 없으면 기록된 값."""
    try:
        a = json.loads((results_dir() / "levels_validation.json").read_text(encoding="utf-8"))["stocks"]["box/failure"]["t2"]["excess"]
        b = json.loads((results_dir() / "levels_validation_oos.json").read_text(encoding="utf-8"))["box/failure"]["t2"]["excess"]
        lo, hi = sorted((a, b))
        return {"text": f"+{lo * 100:.1f}~{hi * 100:.1f}%p"}
    except (FileNotFoundError, KeyError):
        return {"text": "+1.4~2.0%p"}


VERIFIED = _verified_text()


# ── 렌더링 ─────────────────────────────────────────────
def _poly(vals, x, y) -> str:
    return " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals) if pd.notna(v))


def svg_chart(bars: pd.DataFrame, pl: list[dict], ctl: dict, cid: str) -> str:
    d = bars.iloc[-CHART_DAYS:]
    n = len(d)
    W, Hh, padl, padr, padt, padb = 640, 340, 8, 64, 10, 78      # 아래 60px = 거래량
    levels = [p[k] for p in pl for k in ("stop", "target")] or [float(d["close"].iloc[-1])]   # 보유 탭은 시나리오 선 없음
    lo = min(d["low"].min(), min(levels)) * 0.99
    hi = max(d["high"].max(), max(levels)) * 1.01
    y = lambda v: padt + (hi - v) / (hi - lo) * (Hh - padt - padb)
    cw = (W - padl - padr) / n
    x = lambda i: padl + (i + 0.5) * cw
    H, L, M = box_levels(bars, len(bars) - 1)
    parts = [f'<clipPath id="{cid}"><rect x="{padl}" y="{padt}" width="{W - padl - padr}" height="{Hh - padt - padb}"/></clipPath>',
             f'<rect x="{x(n - BOX) - cw / 2:.1f}" y="{y(H):.1f}" width="{BOX * cw:.1f}" height="{y(L) - y(H):.1f}" class="box"/>',
             f'<g clip-path="url(#{cid})">'
             f'<polyline points="{_poly(ctl["ucl"].iloc[-n:], x, y)}" class="cl-b"/>'
             f'<polyline points="{_poly(ctl["lcl"].iloc[-n:], x, y)}" class="cl-b"/>'
             f'<polyline points="{_poly(ctl["center"].iloc[-n:], x, y)}" class="cl-c"/></g>']
    for i, (_, r) in enumerate(d.iterrows()):
        up = r["close"] >= r["open"]
        cls = "up" if up else "dn"
        top, bot = y(max(r["open"], r["close"])), y(min(r["open"], r["close"]))
        parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(r["high"]):.1f}" y2="{y(r["low"]):.1f}" class="{cls}"/>'
                     f'<rect x="{x(i) - cw * 0.35:.1f}" y="{top:.1f}" width="{cw * 0.7:.1f}" height="{max(bot - top, 0.8):.1f}" class="{cls}"/>')
    z = ctl["z"].iloc[-n:].to_numpy()
    for i, (_, r) in enumerate(d.iterrows()):          # 관리선 밖으로 마감한 날
        if pd.notna(z[i]) and abs(z[i]) > BAND:
            yy = y(r["high"]) - 5 if z[i] > 0 else y(r["low"]) + 5
            parts.append(f'<circle cx="{x(i):.1f}" cy="{yy:.1f}" r="2.6" class="brk"/>')
    labels = []
    for v, lab, cls in ((H, "박스 고가", "lv-h"), (M, "중간선", "lv-m"), (L, "박스 저가", "lv-l")):
        parts.append(f'<line x1="{padl}" x2="{W - padr}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{cls}"/>')
        labels.append([y(v), f"{v:,.0f}", "lv-t"])
    for p in pl:                                   # 진행 중·진입 신호 시나리오는 그때 고정된 손절선도 표시
        if p["status"] != "대기":
            parts.append(f'<line x1="{padl}" x2="{W - padr}" y1="{y(p["stop"]):.1f}" y2="{y(p["stop"]):.1f}" class="lv-st"/>')
            labels.append([y(p["stop"]), f'{p["stop"]:,.0f}', "lv-t c-st"])
    if len(pl) > 1:
        tgt = pl[1]["target"]
        parts.append(f'<line x1="{x(n - BOX):.1f}" x2="{W - padr}" y1="{y(tgt):.1f}" y2="{y(tgt):.1f}" class="lv-tg"/>')
        labels.append([y(tgt), f"{tgt:,.0f}", "lv-t"])
    else:                                          # 보유 탭: 시나리오 대신 30일선
        m50 = bars["close"].rolling(EXIT_MA).mean().iloc[-n:].to_numpy()
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(m50) if v == v)
        parts.append(f'<polyline points="{pts}" class="lv-ma50" fill="none"/>')
        labels.append([y(m50[-1]), f"30일선 {m50[-1]:,.0f}", "lv-t"])
    # 참고 선(9.310 · 9.311): 상승 추세선 · 가장 가까운 수평 지지 — 방향 근거는 없어(검증 아님) 판단 문구 없이 선만
    tl = chart_lines(*(bars[k].to_numpy(float) for k in ("high", "low", "close")))
    off = len(bars) - n
    if tl["trend"]:
        a, ya, b, yb, _ = tl["trend"]
        s = max(a, off)
        ys = line_val(a, ya, b, yb, s)
        parts.append(f'<line x1="{x(s - off):.1f}" x2="{x(b - off):.1f}" y1="{y(ys):.1f}" y2="{y(yb):.1f}" class="lv-tr" clip-path="url(#{cid})"/>')
        if lo <= yb <= hi:
            labels.append([y(yb), f"추세 {yb:,.0f}", "lv-t c-tr"])
    S = tl["support"]
    if S and lo <= S <= hi and all(abs(S / v - 1) > 0.015 for v in (H, M, L)):
        parts.append(f'<line x1="{padl}" x2="{W - padr}" y1="{y(S):.1f}" y2="{y(S):.1f}" class="lv-sp"/>')
        labels.append([y(S), f"지지 {S:,.0f}", "lv-t c-tr"])
    labels.sort(key=lambda t: t[0])                 # 가격 라벨이 겹치지 않게 위에서부터 최소 12px 간격
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 12)
    parts += [f'<text x="{W - padr + 4}" y="{ly + 4:.1f}" class="{c}">{t}</text>' for ly, t, c in labels]
    vol = d["volume"].to_numpy(float)
    vtop, vbot = Hh - padb + 12, Hh - 18
    vmax = np.nanmax(vol) if np.nanmax(vol) > 0 else 1
    avg20 = bars["volume"].rolling(20).mean().shift(1).iloc[-n:].to_numpy()
    for i, (_, r) in enumerate(d.iterrows()):
        vh = (vbot - vtop) * vol[i] / vmax
        hot = pd.notna(avg20[i]) and avg20[i] > 0 and vol[i] >= 2 * avg20[i]
        parts.append(f'<rect x="{x(i) - cw * 0.35:.1f}" y="{vbot - vh:.1f}" width="{cw * 0.7:.1f}" height="{vh:.1f}" '
                     f'class="vb {"up" if r["close"] >= r["open"] else "dn"}{" hot" if hot else ""}"/>')
    parts.append(f'<polyline points="{" ".join(f"{x(i):.1f},{vbot - (vbot - vtop) * v / vmax:.1f}" for i, v in enumerate(avg20) if pd.notna(v))}" class="vavg"/>'
                 f'<text x="{W - padr + 4}" y="{vtop + 8:.0f}" class="ax">거래량</text>')
    parts.append(f'<text x="{padl}" y="{Hh - 4}" class="ax">{d.index[0]:%Y-%m-%d}</text>'
                 f'<text x="{W - padr}" y="{Hh - 4}" class="ax" text-anchor="end">{d.index[-1]:%Y-%m-%d}</text>')
    return f'<svg viewBox="0 0 {W} {Hh}" class="chart" role="img" aria-label="최근 {CHART_DAYS}거래일 캔들과 박스">{"".join(parts)}</svg>'


NAMES = {"failure": ("가짜 이탈 후 복귀", "Failure"), "retest": ("돌파 후 리테스트", "Not Failure")}


BASIS_LABEL = {"hold": "보유 평균가", "now": "지금 가격에 산다면", "plan": "예상 매수가 (조건 충족 시)"}
BADGE = {"진입 신호": "매수 신호 · 내일 시가", "진행 중": "매수 구간 유지 중", "복귀 대기": "이탈 중 · 복귀 기다림",
         "리테스트 대기": "돌파 완료 · 되밀림 기다림", "대기": "조건 전"}


def plan_card(code: str, p: dict, pooled: dict, sigma: float, close: float, hold: dict | None) -> str:
    """계산 기준(p["ref"]): 보유 = 평균 단가, 미보유 규칙 충족 = 현재가, 대기 = 예상 진입가. 손절 거리(σ)는 지금 흔들림 기준이라
    대기면 예상 진입가에서, 그 외엔 현재가에서 잰다."""
    title, eng = NAMES[p["kind"]]
    ref, mode = p["ref"], p["mode"]
    active = p["status"] in ACTIVE
    z_from = ref if mode == "plan" else close
    zs = np.log(z_from / p["stop"]) / sigma if sigma > 0 and z_from > 0 and p["stop"] > 0 else np.nan
    risk, reward = (ref - p["stop"]) / ref, (p["target"] - ref) / ref
    rows = [f'<tr><th>{BASIS_LABEL[mode]}</th><td>{ref:,.0f}</td><td class="sub">'
            f'{("현재 " + f"{close / ref - 1:+.1%}") if mode == "hold" else ""}</td></tr>']
    if p["status"] == "진행 중":
        rows.append(f'<tr class="rule"><th>규칙상 매수가</th><td>{p["rule_entry"]:,.0f}</td><td></td></tr>')
    if z_from <= p["stop"]:
        rows.append(f'<tr><th>손절</th><td class="c-dn">{p["stop"]:,.0f}</td><td class="sub">이미 손절선 아래</td></tr>')
    else:
        rows.append(f'<tr><th>손절</th><td class="c-dn">{p["stop"]:,.0f}</td><td class="sub">{-risk:+.1%}</td></tr>')
    rows.append(f'<tr><th>목표</th><td class="c-up">{p["target"]:,.0f}</td><td class="sub">{reward:+.1%}</td></tr>')
    if risk > 0 and reward > 0:
        rows.append(f'<tr><th>손익비</th><td colspan="2">1 : {reward / risk:.1f}</td></tr>')
    if zs == zs and zs > 0:
        rows.append(f'<tr><th>손절 거리</th><td>{zs:.1f}σ</td><td class="sub">{"가까움" if zs < 1 else ""}</td></tr>')
    size = ""                                       # 금액(주수·원) 표시는 하지 않는다 — 비율(%·σ·손익비)만
    po_html = ""
    t2_html = ""
    if p["kind"] == "failure" and p.get("t2") is not None:
        t2_html = (f'<p class="t2 on">&#9733; T² 동반 — 거래당 {VERIFIED["text"]} · 적중 16~18%(가끔 크게)</p>'
                   if p["t2"] else '<p class="t2">T² 없음 — 우위 미확인</p>')
    return f"""<div class="plan{' active' if active else ''}{' verified' if p.get('t2') else ''}">
      <div class="plan-top"><span class="plan-title">{title}</span><span class="plan-eng">{eng}</span>
        {'<span class="badge vf">검증된 셋업</span>' if p.get('t2') else ''}
        <span class="badge{' on' if active else ''}">{html.escape(BADGE.get(p['status'], p['status']))}</span></div>
      <p class="detail">{html.escape(p['detail'])}</p>{t2_html}
      <table class="lv">{''.join(rows)}</table>
      {size}
      {po_html}
    </div>"""
BRIEF_STALE_DAYS = 4        # 시황 한 줄은 장세 기준일보다 이 이상 오래되면 뺌(주말 · 연휴 감안)


def market_html(m: dict | None) -> str:
    if not m:
        return ""
    cls = {"상승장": "up", "하락장": "dn"}.get(m["state"], "side")
    bp = results_dir() / "reports" / "market_brief.json"
    br = json.loads(bp.read_text(encoding="utf-8")) if bp.exists() else {}
    if br.get("date") and (pd.Timestamp(m["date"]) - pd.Timestamp(br["date"][:10])).days > BRIEF_STALE_DAYS:
        br = {}                                             # 갱신이 멈춘 옛 시황을 오늘 것처럼 보이지 않게(2026-12-24)
    brief = (f'<span class="mb">시황 · {br["date"][5:10].replace("-", "/")} {br["kind"]}: '
             f'<a href="{br["link"]}" target="_blank">{html.escape(br["title"])}</a></span>') if br.get("title") else ""
    return (f'<div class="market {cls}"><b>코스피 {m["state"]}</b> <span class="md">{m["days"]}일째</span>'
            f'<span class="mf">{m["favor"]}</span><span class="mx">{m["nums"]}</span>'
            f'{brief}<span class="mn">60일선 대비 {m["vs_ma60"]:+.1%} · 60일선 20일 {m["ma60_slope"]:+.1%} · {m["date"]:%m/%d} 종가</span></div>')


def evidence_html(pro: list, con: list) -> str:
    wp = sum(EVIDENCE_W[g] for _, g in pro)
    wc = sum(EVIDENCE_W[g] for _, g in con)
    if wp + wc == 0:
        return '<li class="g-info"><span class="gi">&#8226;</span>방향 근거 없음</li>'
    top = max(EVIDENCE_W[g] for _, g in pro + con)
    trust = "신뢰 보통" if top >= 3 else "신뢰 낮음~보통" if top >= 2 else "신뢰 낮음"
    side = "찬성 우세" if wp > wc * 1.5 else "반대 우세" if wc > wp * 1.5 else "팽팽"
    fmt = lambda xs: " · ".join(html.escape(t) + ("" if g == "최근경향" else f"<span class='gr'>({g})</span>") for t, g in xs) or "–"
    share = wp / (wp + wc)
    return (f'<li class="ev"><span class="gi c-up">+</span><span>찬성 {wp:g}: {fmt(pro)}</span></li>'
            f'<li class="ev"><span class="gi c-dn">−</span><span>반대 {wc:g}: {fmt(con)}</span></li>'
            f'<li class="ev-bar"><span class="gi"></span><span class="evb"><i class="evp" style="width:{share * 100:.0f}%"></i>'
            f'<i class="evc" style="width:{100 - share * 100:.0f}%"></i></span><span class="evt">{side} · {trust}</span></li>')


GUIDE_REPORT_DAYS = 14      # 정기보고서 법정 기한이 이 안이면 알림
REDUCE_FACTOR = 0.5         # 응축·거래량 급증·관리선 밖 중 하나라도 있으면 수량 절반(겹쳐도 절반). 검증값이 아닌 운영 규칙


def guide(bars: pd.DataFrame, st: dict, pl: list[dict], ctl: dict, cs: dict | None, co: dict,
          fl: list[tuple[str, str, str]], vr: float, hold: dict | None = None, code: str = "") -> str:
    """탭 맨 위 결론 가이드. 모든 문구는 검증 결과에서 정한 고정 규칙으로만 만든다(방향 예측 문구 없음).
    등급: warn(행동을 바꿀 것) / ok(확인됨) / info(참고)."""
    H, L, M = box_levels(bars, len(bars) - 1)
    close = float(bars["close"].iloc[-1])
    active = [x for x in pl if x["status"] in ACTIVE]
    lines = []
    sig = ctl["sigma"]
    zs_now = lambda stop: np.log(close / stop) / sig if sig > 0 and stop > 0 else np.nan
    hold_grade, detail = "", None
    if hold:
        head, hl, hold_grade, detail = holding_view(code, bars, hold)
        lines += hl
    elif active:
        a = active[0]
        title = NAMES[a["kind"]][0]
        head = (f"{title} · {'복귀 완료 → 내일 시가 매수' if a['status'] == '진입 신호' else '이미 매수 구간 → 지금 가격 매수 가능'}"
                if a["kind"] == "failure" else
                f"{title} · {'확인 완료 → 내일 시가 매수' if a['status'] == '진입 신호' else '이미 매수 구간 → 지금 가격 매수 가능'}"
                ) + (" ★ 검증된 셋업" if a.get("t2") else "")
        if a["kind"] == "failure" and not a.get("t2"):
            lines.append(("info", "T² 없음 — 우위 미확인"))
        z = zs_now(a["stop"])
        rr = (a["target"] - close) / (close - a["stop"]) if close > a["stop"] else None
        if close <= a["stop"]:
            lines.append(("warn", f"이미 손절선 {a['stop']:,.0f} 아래 — 새로 사지 않음"))
        else:
            lines.append(("warn" if z < 1 else "ok",
                          f"지금 {close:,.0f} → 손절 {a['stop']:,.0f} ({a['stop'] / close - 1:+.1%}, {z:.1f}σ) · 목표 {a['target']:,.0f} "
                          f"({a['target'] / close - 1:+.1%}) · 1:{rr:.1f}"
                          + ((" · 손절 가까움 → 수량으로 조절" if a.get("t2") else " · 손절 가까움 → 넓히고 수량 줄이기") if z < 1 else "")))
    elif (MARKET.get("state") or {}).get("state") == "상승장" and (bk := breakout_signal(bars, code)) and (bk["rs"] or 0) >= 0.70:
        head = "돌파 · " + ("확인 완료 → 내일 시가 매수" if bk["first"] else "최근 돌파 · 아직 유효 → 지금 가격 매수 가능")
        lines.append(("ok", bk["info"] + f" · RS {bk['rs'] * 100:.0f}"))
        active = [bk]
    else:
        pos = (close - L) / (H - L) if H > L else 0.5
        up_ = (MARKET.get("state") or {}).get("state") == "상승장"
        head = f"아직 매수 신호 없음 · 박스 {L:,.0f}~{H:,.0f} (위치 {pos:.0%})"
        lines.append(("info", f"매수 조건: {H:,.0f} 위 첫 마감 + RS 70 이상(돌파, 상승장)" if up_ else
                              f"매수 조건: {L:,.0f} 아래 마감 후 {FAIL_RECOVER}일 안 복귀 + 그날이 대량 복귀일(가짜 이탈)"))
        if st.get("kind") == "failure" and st.get("status") == "복귀 대기":
            lines.append(("warn" if st.get("t2") else "info",
                          f"{st['b_date']:%m/%d} 하단 이탈 중 · {st['L']:,.0f} 위로 마감한 날이 대량 복귀일이면 다음 날 시가 매수"
                          f"{' · T² 동반 → ★ 검증된 셋업' if st.get('t2') else ' · T² 없음'}"))
    ma = MARKET_ACTIONS.get(code)                          # 거래소 시장조치(darthacking) — 손절·가격 제한이 규칙대로 안 될 수 있음
    if ma:
        lines.append(("warn", f"거래소 조치 · {ma['date'][5:].replace('-', '/')} {ma['action'][:40]}"
                              + (" — 손절이 규칙대로 안 될 수 있음" if ma["level"] == "제외" else "")))
    pro, con = ([], []) if hold else evidence(code, bars, st, fl, active)   # 보유는 장세 × 추세 판단 하나로
    if not hold:
        lines.append(("evidence", (pro, con)))
    if any(t == "투매 당일" for t, _ in con):
        lines.append(("warn", "투매 당일 — 복귀 확인 전 매수 보류"))
    # "수량 절반"(응축·관리선 밖·거래량 2배)은 검증 안 된 운영 규칙이라 뺌(9.77: 거래량은 돌파 성과를 못 가름). 응축은 아래 상태 칸에.
    if abs(ctl["z_today"]) > BAND:
        lines.append(("warn", "관리선 밖 마감 — 공시·뉴스 확인"))
    nr = co.get("next_report")
    if nr:
        dd = (nr[1] - bars.index[-1]).days
        if 0 <= dd <= GUIDE_REPORT_DAYS:
            lines.append(("warn", f"실적 기한 D-{dd} ({nr[1]:%m/%d})"))
    icon = {"warn": "&#9888;", "ok": "&#10003;", "info": "&#8226;"}
    items = []
    for kind, body in lines:
        if kind == "evidence":
            items.append(evidence_html(*body))
            continue
        if kind == "size":
            continue
        else:
            items.append(f'<li class="g-{kind}"><span class="gi">{icon[kind]}</span>{html.escape(body)}</li>')
    meta = {"head": head, "verdict": hold_grade if hold else evidence_verdict(pro, con), "verified": bool(active and active[0].get("t2")),
            "panic": any(t == "투매 당일" for t, _ in con), "active": bool(active), "hold": bool(hold), "detail": detail}
    return (f'<div class="guide{" on" if active or hold else ""}"><div class="g-head">{html.escape(head)}</div>'
            f'<ul>{"".join(items)}</ul></div>'), meta


def hold_summary_html() -> str:
    """맨 위 보유 요약 — 종목당 한 줄(오늘 할 일). 보유 등록이 없으면 비움."""
    rows = [r for r in SUMMARY if r.get("hold")]
    if not rows:
        return ""
    li = "".join(f'<li><b>{html.escape(r["name"])}</b> {html.escape(r["head"].removeprefix("보유 · "))}</li>' for r in rows)
    return f'<div class="holdsum"><div class="hs-h">보유 {len(rows)}</div><ul>{li}</ul></div>'
