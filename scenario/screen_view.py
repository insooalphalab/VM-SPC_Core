"""오늘의 후보 페이지 머리말(HTML) — 장세 · 전략 · 목록 · 관찰."""
from __future__ import annotations

import html

from finders import WIDE_BOX
from screen_watch import DUMP_DRY, DUMP_HIGH

HOT_MARGIN = 0.04    # 돌파일 종가가 상단 +4% 넘게 마감 = 과열 표시(9.67, 방향만 일치 → 약함 근거로 표시만)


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
