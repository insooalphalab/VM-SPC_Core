"""박스권 손절·수량 계산 페이지 — 방향 예측이 아니라 "들어간다면 어디서 끊고 얼마나 살지"를 정하는 도구.

과거 우위는 확인되지 않았다(검증이력 9.18: 돌파 리테스트 종목 +0.73%p·ETF 재현 실패, 가짜 이탈 HOLD, 종목별 차이는 잡음).
그래서 승률·기댓값은 보여 주지 않고, 전 종목 합산 "이 구조로 들어가면 보통 어떻게 끝났나"만 참고로 둔다.

  python scenario/render_risk.py                      → results/scenario/risk_scenarios.html
                                                        (대상 = 루트의 scenario_targets.json, 없으면 예시 파일)
  python scenario/render_risk.py 005930 000660        # 이번만 종목 지정 (--no-fetch: API 호출 없이)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "pair_spc", _ROOT / "scenario", _ROOT / "dart_events",
           _ROOT / "stock_track", _ROOT / "reports"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import html
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from v2_compression import compression_frame, current_state
from v2_config import KST, results_dir

from box_rules import BOX, EXIT_MA, t2_flags
from risk_data import (
    ACTIVE, BAND, active_state, apply_basis, atr_pct, box_levels, company, control, flow_states, in_baskets, load_stock, mass_days, plans,
    pooled_outcomes, rec_day, refresh_flows, stock_news, stock_reports, target_codes, target_holdings,
)
from risk_judge import (  # noqa: F401 — research · reports가 render_risk.이름으로 씀
    HOLD_RULE, MARKET, MARKET_ACTIONS, kospi_uptrend, market_state, trend_components, xs_pct,
)
from risk_page import GOLDEN_THEME, PAGE
from risk_view import SUMMARY, basis_html, guide, hold_summary_html, market_html, plan_card, reference_html, svg_chart

DEFAULT_BUDGET = 500_000


def stock_section(code: str, name: str, bars: pd.DataFrame, pooled: dict, first: bool, hold: dict | None = None) -> str:
    st = active_state(bars)
    if st.get("kind") == "retest":                          # 리테스트는 지금 전략표에 없음 — 관심 종목도 오늘의 후보와 같은 규칙만
        st = {}
    up = (MARKET.get("state") or {}).get("state") == "상승장"
    if st.get("kind") == "failure" and st["status"] in ACTIVE and not hold and rec_day(bars, st) not in mass_days():
        st = {}                                             # 9.152: 대량 복귀일이 아닌 날의 복귀는 기대값 ≈ 0 — 매수 신호로 보이지 않음
    pl = [x for x in plans(bars, st) if x["kind"] == "failure" and not up]
    H, L, M = box_levels(bars, len(bars) - 1)
    close = float(bars["close"].iloc[-1])
    apply_basis(pl, close, hold)
    pos = (close - L) / (H - L) if H > L else 0.5
    cs = current_state(compression_frame(bars))
    ctl = control(bars)
    co = company(code, bars)
    zt = ctl["z_today"]
    z_txt = (f'<span class="c-warn">범위 밖 ({zt:+.1f}σ)</span>' if abs(zt) > BAND else f'범위 안 ({zt:+.1f}σ)')
    v20 = bars["volume"].rolling(20).mean().shift(1).iloc[-1]
    vr = float(bars["volume"].iloc[-1] / v20) if v20 and v20 > 0 else float("nan")
    fl = flow_states(code, bars.index)
    fl_html = " · ".join(f'<span class="{c}">{html.escape(n)} {html.escape(t.replace("꾸준한 ", "").replace(" 경보 중", ""))}</span>' for n, t, c in fl) or '<span class="sub">–</span>'
    t2_today = bool(t2_flags(bars)[-1])
    t2_txt = '<span class="c-warn">초과</span>' if t2_today else '<span class="sub">안</span>'
    ck, ctxt = ctl["cusum"]
    c_txt = f'<span class="{"c-up" if ck == "up" else "c-dn" if ck == "down" else "sub"}">{ctxt.replace(" 감지 중", "").replace("추세 변화 감지 없음", "없음").replace("추세 변화", "변화")}</span>'
    val = []
    if co.get("loss"):
        val.append("PER 적자")
    elif co["per"] is not None:
        val.append(f"PER {co['per']:.1f}" + (f" ({co['per_pct']:.0%})" if co["per_pct"] is not None else ""))
    if co["pbr"] is not None:
        val.append(f"PBR {co['pbr']:.2f}" + (f" ({co['pbr_pct']:.0%})" if co["pbr_pct"] is not None else ""))
    ev_txt = " · ".join(f"{d:%m/%d} {n}" for d, n in co["events"]) or "없음"
    sr = stock_reports(code, close)
    nw = stock_news(code, name)
    nr = co["next_report"]
    nr_txt = f"{nr[0]} ~{nr[1]:%m/%d}" if nr else "–"
    bear = (MARKET.get("state") or {}).get("state") == "하락장"
    comp = (f'<span class="c-warn">&#9889; 응축 {cs["streak"]}일째{" · 하락장 → 아래로 풀리기 쉬움" if bear else ""}</span>'
            if cs and cs["compressed"] else '<span class="sub">응축 아님</span>')
    gd, meta = guide(bars, st, pl, ctl, cs, co, fl, vr, hold, code)
    SUMMARY.append({"code": code, "name": name, "date": f"{bars.index[-1]:%Y-%m-%d}", **meta,
                    "card": {"box": [float(L), float(H)], "pos": float(pos), "next_range": [ctl["next_lo"], ctl["next_hi"]],   # 허브 리포트가 읽는 숫자(화면 값과 같음)
                             "per": co["per"], "loss": bool(co.get("loss")), "pbr": co["pbr"], "pbr_pct": co["pbr_pct"]}})
    if hold:                                               # 보유 = 지금 상태만: 시나리오 카드·선 대신 현재 위치 숫자
        cv = bars["close"].to_numpy(float)
        comp_ = trend_components(bars, code)
        pc = xs_pct(comp_)
        m50 = cv[-EXIT_MA:].mean() if len(cv) >= EXIT_MA else np.nan
        rank_ = lambda k: f"상위 {max(1, round((1 - pc[k]) * 100))}%" if k in pc else "–"
        top_facts = (f'<div><span class="k">30일선</span><span class="v">{m50:,.0f}</span><span class="sub">{close / m50 - 1:+.1%}</span></div>'
                     f'<div><span class="k">60일선 대비</span><span class="v">{comp_.get("ma60", np.nan):+.1%}</span><span class="sub">{rank_("ma60")}</span></div>'
                     f'<div><span class="k">추세 강도</span><span class="v">{rank_("trend")}</span><span class="sub">52주 고가 {comp_.get("hi52", np.nan):+.1%}</span></div>'
                     f'<div><span class="k">5일선 대비</span><span class="v">{comp_.get("ma5", np.nan):+.1%}</span><span class="sub">{rank_("ma5")}</span></div>'
                     f'<div><span class="k">하루 흔들림(ATR)</span><span class="v">{atr_pct(bars):.1%}</span></div>'
                     f'<div><span class="k">변동성</span><span class="v2">{comp}</span></div>')
        pl_chart, plans_html = [], ""
    else:
        top_facts = (f'<div><span class="k">박스 {BOX}일</span><span class="v">{L:,.0f} ~ {H:,.0f}</span><span class="sub">중간 {M:,.0f}</span></div>'
                     f'<div><span class="k">박스 안 위치</span><span class="v">{pos:.0%}</span><div class="bar"><i style="left:{min(max(pos, 0), 1) * 100:.0f}%"></i></div></div>'
                     f'<div><span class="k">하루 흔들림(ATR)</span><span class="v">{atr_pct(bars):.1%}</span></div>'
                     f'<div><span class="k">변동성</span><span class="v2">{comp}</span></div>')
        pl_chart = pl
        plans_html = f'<div class="plans">{"".join(plan_card(code, p, pooled, ctl["sigma"], close, hold) for p in pl)}</div>'

    return f"""<section id="s-{code}" class="stock{' show' if first else ''}">
    {gd}
    <div class="card">
      <div class="head"><div><div class="nm">{html.escape(name)}</div><div class="sub">{code} · {bars.index[-1]:%Y-%m-%d} 종가 기준</div></div>
        <div class="px">{close:,.0f}</div></div>
      <div class="facts">{top_facts}</div>
      {svg_chart(bars, pl_chart, ctl, f"clip{code}")}
      <div class="legend"><span><i class="lg-c"></i>칼만 추세</span><span><i class="lg-b"></i>관리선 ±{BAND:.0f}σ</span>
        <span><i class="lg-d"></i>관리선 밖</span><span><i class="lg-box"></i>박스</span><span><i class="lg-v"></i>거래량 2배↑</span>
        <span><i class="lg-tr"></i>추세선 · 지지(참고)</span></div>
      <div class="facts ctl">
        <div><span class="k">관리선</span><span class="v2">{z_txt}</span></div>
        <div><span class="k">내일 평소 범위</span><span class="v">{ctl['next_lo']:,.0f} ~ {ctl['next_hi']:,.0f}</span></div>
        <div><span class="k">CUSUM</span><span class="v2">{c_txt}</span></div>
        <div><span class="k">T²</span><span class="v2">{t2_txt}</span></div>
        <div class="flow"><span class="k">수급(참고)</span><span class="v2 muted">{fl_html}</span></div>
        <div><span class="k">거래량</span><span class="v">{vr:.1f}배</span></div>
      </div>
    </div>
    {plans_html}
    <div class="card co">
      <div class="co-row"><span class="k">밸류</span><span>{' · '.join(val) or '–'}</span></div>
      {f'<div class="co-row"><span class="k">리포트</span><span>{html.escape(sr)}</span></div>' if sr else ''}
      {f'<div class="co-row"><span class="k">뉴스</span><span>{nw}</span></div>' if nw else ''}
      <div class="co-row"><span class="k">자본 정책 공시(180일)</span><span>{html.escape(ev_txt)}</span></div>
      <div class="co-row"><span class="k">다음 정기보고서</span><span>{html.escape(nr_txt)}</span></div>
    </div>
    {basis_html(code, bars, st, hold)}
    {reference_html(code, bars, close)}
    </section>"""


def build(codes: list[str], fetch: bool = True, holdings: dict | None = None, out_name: str = "risk_scenarios.html",
          title: str = "박스권 매수·손절", lead: str = "", summary_name: str = "summary.json", theme: str = "") -> str:
    SUMMARY.clear()
    pooled = pooled_outcomes()
    holdings = target_holdings() if holdings is None else holdings
    tabs, secs, radios, tab_css = [], [], [], []
    caller = None
    if fetch and any(not in_baskets(c) for c in codes):
        from kis_client import RateLimitedCaller
        caller = RateLimitedCaller()
    if fetch and caller is None:
        from kis_client import RateLimitedCaller
        caller = RateLimitedCaller()
    try:
        import market_actions
        MARKET_ACTIONS.clear()
        MARKET_ACTIONS.update(market_actions.active())
    except Exception as e:
        print(f"시장조치 읽기 실패: {e}", file=sys.stderr)
    try:                                   # 시장 추세(9.37) — 069500 일봉을 data/_scenario 에 증분 저장
        _, kb = load_stock("069500", caller)
        MARKET.update(up=kospi_uptrend(kb), date=kb.index[-1], state=market_state(kb))
    except Exception as e:
        print(f"코스피 추세 계산 실패: {e}", file=sys.stderr)
    codes = [c for c in codes if c in holdings] + [c for c in codes if c not in holdings]   # 보유 먼저
    for i, code in enumerate(codes):
        if fetch:
            refresh_flows(caller, code)
        try:
            name, bars = load_stock(code, caller if not in_baskets(code) else None)
        except Exception as e:  # 잘못된 코드 하나로 페이지 전체를 멈추지 않는다
            print(f"건너뜀 {code}: {e}", file=sys.stderr)
            continue
        hold = holdings.get(code)
        sec = stock_section(code, name, bars, pooled, i == 0, hold)
        active = bool(SUMMARY[-1]["active"]) if SUMMARY else False
        # 탭은 자바스크립트 없이 동작(숨긴 라디오 + CSS) — 텔레그램·휴대폰 HTML 뷰어는 스크립트를 막는 경우가 있다
        radios.append(f'<input type="radio" name="stab" class="tabr" id="t-{code}"{" checked" if not radios else ""}>')
        tabs.append(f'<label for="t-{code}">{html.escape(name)}'
                    f'{" · 보유" if hold else ""}{"<span class=dot></span>" if active and not hold else ""}</label>')
        tab_css.append(f'#t-{code}:checked ~ #s-{code} {{ display:block; }} '
                       f'#t-{code}:checked ~ .tabs label[for="t-{code}"] {{ color:var(--bg); background:var(--acc); border-color:var(--acc); font-weight:700; }}')
        secs.append(sec)
    m = MARKET.get("state")
    (results_dir() / "scenario").mkdir(parents=True, exist_ok=True)
    (results_dir() / "scenario" / "market.json").write_text(json.dumps(
        {**m, "date": f"{m['date']:%Y-%m-%d}"} if m else {}, ensure_ascii=False), encoding="utf-8")
    page = (PAGE.replace("<title>박스권 손절·수량</title>", f"<title>{html.escape(title)}</title>")
            .replace("<h1>박스권 손절·수량</h1>", f"<h1>{html.escape(title)}</h1>")
            .replace("__MARKET__", market_html(m) + lead).replace("__HOLDSUM__", hold_summary_html())
            .replace("__RADIOS__", "".join(radios) + f'<style>{"".join(tab_css)}</style>').replace("__TABS__", "".join(tabs)).replace("__SECTIONS__", "".join(secs))
            .replace("__BUDGET__", f"{DEFAULT_BUDGET:,}").replace("__BOX__", str(BOX))
            .replace("__GENERATED__", datetime.now(KST).strftime("%Y-%m-%d %H:%M")))
    if theme == "golden":
        page = page.replace("</style></head>\n<body>", "</style>" + GOLDEN_THEME + '</head>\n<body>\n  <div class="rb"></div>', 1)
    out = results_dir() / "scenario" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    (out.parent / summary_name).write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    print(build(args or target_codes(), fetch="--no-fetch" not in sys.argv))
