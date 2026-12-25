"""보유 · 관심 · 후보 페이지의 HTML 틀(PAGE)과 디자인(GOLDEN_THEME)."""
from __future__ import annotations


# 2026-10-09 사용자 결정: Golden 트래커 디자인(색 토큰 · 글꼴 · 칩 · 카드)을 입힌 테마 — 오늘의 후보부터 시범, 보고 괜찮으면 다른 페이지로
GOLDEN_THEME = r"""<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@700;900&family=IBM+Plex+Mono:wght@400;600&family=Noto+Sans+KR:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>
  :root { --bg:#0a0e16; --card:#141a26; --line:#252d3d; --tx:#e6edf6; --mut:#9aa7bd; --dim:#7d8aa3; --faint:#5b677d;
          --up:#2ecc71; --dn:#f4556b; --warn:#f0b429; --acc:#22d3c5; --blue:#4a8cff; --pur:#a06bff; }
  body { font-family:'Noto Sans KR',-apple-system,"Malgun Gothic",sans-serif; font-size:14px; line-height:1.55; padding:0 16px 40px; max-width:820px; }
  .rb { height:4px; background:linear-gradient(90deg,#f4556b,#f0b429,#2ecc71,#22d3c5,#4a8cff,#a06bff); margin:0 -16px 18px; }
  h1 { font-family:'Archivo','Noto Sans KR',sans-serif; font-weight:900; font-size:1.6rem; letter-spacing:.3px; margin:6px 0 4px; }
  .intro { font-size:0.78rem; color:var(--mut); border-left:3px solid var(--warn); background:#10151f; padding:6px 10px; border-radius:0 6px 6px 0; }
  .card, .plan, .guide, .market, .holdsum, details.fold, .budget { border-radius:10px; border-color:var(--line); }
  .guide { border-left-width:4px; } .guide.on { border-left-color:var(--warn); }
  .g-head { font-family:'Archivo','Noto Sans KR',sans-serif; font-weight:900; font-size:1.05rem; }
  .market b { font-family:'Archivo','Noto Sans KR',sans-serif; font-weight:900; font-size:1.05rem; }
  .tabs label { background:#0f1420; border-color:var(--line); font-size:0.82rem; padding:5px 11px; }
  .nm { font-family:'Archivo','Noto Sans KR',sans-serif; font-weight:900; color:var(--acc); }
  .px, .v, table.lv td, details.fold td, .size b, .evt, .badge { font-family:'IBM Plex Mono',ui-monospace,monospace; font-variant-numeric:tabular-nums; }
  .px { font-weight:600; }
  .badge { border-radius:999px; background:#0f1420; }
  .badge.on { color:var(--warn); border-color:rgba(240,180,41,.5); background:rgba(240,180,41,.1); }
  .badge.vf { color:var(--up); border-color:rgba(46,204,113,.5); background:rgba(46,204,113,.08); }
  .plan.active { border-color:var(--warn); } .plan.verified { border-color:rgba(46,204,113,.6); }
  .market.up { border-color:rgba(46,204,113,.5); background:linear-gradient(90deg,rgba(46,204,113,.08),var(--card) 40%); }
  .market.dn { border-color:rgba(244,85,107,.5); background:linear-gradient(90deg,rgba(244,85,107,.08),var(--card) 40%); }
  .market.side { border-color:rgba(240,180,41,.5); background:linear-gradient(90deg,rgba(240,180,41,.08),var(--card) 40%); }
  .k { letter-spacing:.2px; text-transform:none; }
</style>"""


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>박스권 손절·수량</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --tx:#e2e8f0; --mut:#94a3b8; --dim:#64748b; --faint:#475569;
          --up:#34d399; --dn:#f87171; --warn:#fbbf24; --acc:#67e8f9; }
  * { box-sizing:border-box; }
  body { background:var(--bg); color:var(--tx); margin:0; padding:16px; max-width:760px; margin:0 auto;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Malgun Gothic",sans-serif; }
  h1 { font-size:1.1rem; margin:0 0 4px; color:#fff; }
  .intro { font-size:0.8rem; color:var(--mut); line-height:1.55; margin:0 0 12px; }
  .budget { display:flex; align-items:center; gap:8px; flex-wrap:wrap; background:var(--card); border:1px solid var(--line);
            border-radius:12px; padding:10px 12px; margin-bottom:12px; font-size:0.85rem; }
  .budget input { width:130px; background:var(--bg); color:var(--tx); border:1px solid var(--line); border-radius:6px;
                  padding:6px 8px; font-size:0.95rem; text-align:right; }
  .tabs { display:flex; gap:6px; overflow-x:auto; margin-bottom:12px; }
  .lv-ma50 { stroke:var(--acc); stroke-width:1.4; stroke-dasharray:4 3; }
  .lv-tr { stroke:#c4b5fd; stroke-width:1.3; opacity:.8; }
  .lv-sp { stroke:#c4b5fd; stroke-width:1; stroke-dasharray:2 3; opacity:.7; }
  .legend .lg-tr { border-top:2px solid #c4b5fd; }
  .holdsum { border:1px solid var(--line); background:var(--card); border-radius:12px; padding:10px 12px; margin-bottom:8px; font-size:0.85rem; }
  .holdsum .hs-h { color:var(--dim); font-size:0.75rem; margin-bottom:4px; }
  .holdsum ul { margin:0; padding-left:16px; } .holdsum li { margin:2px 0; } .holdsum b { margin-right:6px; }
  .market { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 10px; border-radius:12px; padding:10px 12px;
            margin-bottom:8px; font-size:0.85rem; border:1px solid var(--line); background:var(--card); }
  .market b { font-size:0.95rem; } .market.up b { color:var(--up); } .market.dn b { color:var(--dn); } .market.side b { color:var(--warn); }
  .market.up { border-color:rgba(52,211,153,.45); } .market.dn { border-color:rgba(248,113,113,.45); } .market.side { border-color:rgba(251,191,36,.45); }
  .market .md { color:var(--dim); font-size:0.75rem; } .market .mf { color:var(--tx); }
  .market .mx { flex-basis:100%; color:var(--mut); font-size:0.75rem; }
  .market .mb { flex-basis:100%; color:var(--mut); font-size:0.75rem; } .market .mb a { color:inherit; border-bottom:1px dotted var(--dim); text-decoration:none; }
  .market .mn { flex-basis:100%; color:var(--faint); font-size:0.7rem; }
  .tabr { position:absolute; opacity:0; pointer-events:none; }
  .tabs label { flex:0 0 auto; background:var(--card); color:var(--mut); border:1px solid var(--line); border-radius:999px;
                 padding:6px 12px; font-size:0.85rem; cursor:pointer; }
  .tabs label .dot { display:inline-block; width:6px; height:6px; border-radius:50%; background:var(--warn); margin-left:5px; vertical-align:middle; }
  .stock { display:none; }
  .card, .plan { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:12px; }
  .head { display:flex; justify-content:space-between; align-items:flex-start; }
  .nm { font-weight:700; color:var(--acc); font-size:1.05rem; } .px { font-size:1.2rem; font-weight:700; }
  .sub { color:var(--dim); font-size:0.75rem; }
  .facts { display:grid; grid-template-columns:1fr 1fr; gap:10px 14px; margin:12px 0; }
  .facts > div { display:flex; flex-direction:column; gap:2px; }
  .k { font-size:0.68rem; color:var(--dim); } .v { font-weight:600; } .v2 { font-size:0.8rem; }
  .bar { position:relative; height:6px; background:linear-gradient(90deg,rgba(248,113,113,.35),rgba(148,163,184,.25),rgba(52,211,153,.35));
         border-radius:3px; margin-top:4px; }
  .bar i { position:absolute; top:-3px; width:3px; height:12px; background:#fff; border-radius:2px; transform:translateX(-50%); }
  .chart { width:100%; height:auto; display:block; margin-top:4px; }
  .chart .box { fill:rgba(251,191,36,0.07); stroke:rgba(251,191,36,0.3); }
  .chart .up { stroke:var(--up); fill:var(--up); } .chart .dn { stroke:var(--dn); fill:var(--dn); }
  .chart .lv-h, .chart .lv-l { stroke:#cbd5e1; stroke-width:1; opacity:.6; }
  .chart .lv-m { stroke:#cbd5e1; stroke-dasharray:4 4; opacity:.5; }
  .chart .lv-tg { stroke:var(--up); stroke-dasharray:2 4; opacity:.6; }
  .chart .lv-st { stroke:var(--dn); stroke-dasharray:2 4; opacity:.7; } .chart .c-st { fill:var(--dn); }
  .chart .cl-c { fill:none; stroke:var(--acc); stroke-width:1.3; opacity:.8; }
  .chart .cl-b { fill:none; stroke:var(--acc); stroke-width:1; stroke-dasharray:3 3; opacity:.45; }
  .chart .brk { fill:var(--warn); }
  .legend { display:flex; flex-wrap:wrap; gap:4px 12px; font-size:0.68rem; color:var(--dim); margin-top:6px; }
  .legend i { display:inline-block; width:14px; height:0; vertical-align:middle; margin-right:4px; border-top:2px solid var(--acc); }
  .legend .lg-b { border-top:1px dashed var(--acc); }
  .legend .lg-d { width:6px; height:6px; border:0; border-radius:50%; background:var(--warn); }
  .chart .vb { opacity:.35; } .chart .vb.hot { opacity:.9; }
  .chart .vavg { fill:none; stroke:var(--mut); stroke-width:1; opacity:.6; }
  .legend .lg-v { height:8px; width:6px; border:0; background:var(--mut); opacity:.9; }
  .legend .lg-box { height:8px; border:1px solid rgba(251,191,36,.4); background:rgba(251,191,36,.08); }
  .facts.ctl { grid-template-columns:1fr 1fr; margin-bottom:0; }
  .guide { background:var(--card); border:1px solid var(--line); border-left:4px solid var(--dim); border-radius:12px;
           padding:12px 14px; margin-bottom:12px; }
  .guide.on { border-left-color:var(--warn); }
  .g-head { font-weight:700; font-size:1rem; color:#fff; margin-bottom:6px; }
  .guide ul { list-style:none; margin:0; padding:0; }
  .guide li { font-size:0.85rem; line-height:1.5; margin:4px 0; display:flex; gap:6px; }
  .guide .gi { flex:0 0 14px; text-align:center; }
  .guide .g-warn { color:var(--warn); } .guide .g-ok { color:var(--up); }
  .guide li.ev { color:var(--tx); } .guide .gr { color:var(--dim); font-size:0.72rem; margin-left:2px; }
  .guide li.ev-bar { align-items:center; } .evb { display:flex; width:120px; height:6px; border-radius:3px; overflow:hidden; background:var(--line); }
  .evb .evp { background:var(--up); } .evb .evc { background:var(--dn); } .evt { color:var(--mut); font-size:0.78rem; }
  .guide .g-info { color:var(--mut); } .guide .g-size { color:var(--tx); } .guide .g-why { color:var(--dim); font-size:0.78rem; }
  .flow .muted { opacity:.75; font-size:0.78rem; line-height:1.5; }
  .co .co-row { display:flex; flex-direction:column; gap:2px; margin-top:8px; font-size:0.85rem; }
  .co .co-row a { color:inherit; border-bottom:1px dotted #64748b; text-decoration:none; }
  details.fold { margin-top:8px; border:1px solid var(--line); border-radius:12px; background:var(--card); padding:8px 12px; font-size:0.8rem; color:var(--mut); }
  details.fold > summary { color:var(--mut); cursor:pointer; font-weight:600; }
  details.fold h4 { margin:12px 0 4px; font-size:0.8rem; color:var(--mut); font-weight:600; }
  details.fold table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  details.fold th, details.fold td { padding:2px 4px; text-align:right; border-bottom:1px solid var(--line); }
  details.fold th:first-child, details.fold td:first-child { text-align:left; }
  details.fold ul { margin:0; padding-left:16px; } details.fold p { margin:6px 0; line-height:1.6; }
  .chart .lv-t { fill:var(--mut); font-size:11px; } .chart .ax { fill:var(--faint); font-size:10px; }
  .chart .lv-t.c-tr { fill:#c4b5fd; }
  .plans { display:grid; grid-template-columns:1fr; gap:0 12px; }
  @media (min-width:640px) { .plans { grid-template-columns:1fr 1fr; } .facts { grid-template-columns:1fr 1fr 1fr 1fr; } }
  .plan.active { border-color:var(--warn); }
  .plan-top { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
  .plan-title { font-weight:700; } .plan-eng { font-size:0.72rem; color:var(--dim); }
  .badge { margin-left:auto; font-size:0.7rem; color:var(--dim); border:1px solid var(--line); border-radius:999px; padding:1px 8px; }
  .badge.on { color:var(--warn); border-color:rgba(251,191,36,.5); background:rgba(251,191,36,.1); }
  .detail { font-size:0.78rem; color:var(--mut); line-height:1.5; margin:8px 0; }
  table.lv { width:100%; border-collapse:collapse; font-size:0.88rem; }
  table.lv th { text-align:left; font-weight:400; color:var(--dim); font-size:0.75rem; padding:3px 0; width:30%; }
  table.lv td { padding:3px 0; font-weight:600; } table.lv td.sub { font-weight:400; text-align:right; }
  .c-up { color:var(--up); } .c-dn { color:var(--dn); } .c-warn { color:var(--warn); }
  .size { margin-top:10px; padding-top:10px; border-top:1px dashed var(--line); font-size:0.85rem; }
  .size-row { margin:2px 0; } .size b { color:#fff; }
  table.lv tr.rule th, table.lv tr.rule td { color:var(--faint); font-weight:400; font-size:0.75rem; }
  .size-hold { margin-top:10px; padding-top:10px; border-top:1px dashed var(--line); font-size:0.85rem; }
  .plan.verified { border-color:rgba(52,211,153,.6); }
  .badge.vf { color:var(--up); border-color:rgba(52,211,153,.5); background:rgba(52,211,153,.08); }
  .t2 { font-size:0.76rem; color:var(--dim); margin:0 0 8px; line-height:1.5; } .t2.on { color:var(--up); }
  .pooled { margin-top:10px; font-size:0.7rem; color:var(--faint); line-height:1.5; }
  details { font-size:0.75rem; color:var(--faint); margin-top:8px; } details summary { cursor:pointer; color:var(--dim); }
  details p { line-height:1.6; margin:6px 0; }
</style></head>
<body>
  <h1>박스권 손절·수량</h1>
  <p class="intro">보유 = 오늘 새로 산다면(평단 무관) · 관심 = 매수 규칙 기준(지금 가격 / 조건 충족 시 예상 매수가).</p>
  __MARKET__
  __HOLDSUM__
  __RADIOS__<div class="tabs">__TABS__</div>
  __SECTIONS__
  <details class="fold"><summary>근거와 한계</summary>
    <p>기간 · 갭 규칙: 돌파는 30일선 이탈 또는 120거래일(보유 중앙 4일 · 90%가 31일 안에 끝나 120일에 닿는 건 0.05%) · 가짜 이탈은 박스 상단 또는 20거래일. 아침 시가가 이미 손절선 아래면 기다리지 않고 시가에 판다 — 승률 · R도 그렇게 계산했다(돌파 손절의 6% · 가짜 이탈 손절의 11%가 갭, 평균 추가 손실 −0.38R · −0.24R, 나쁜 10%는 −0.85R · −0.52R, 9.132).</p>
    <p>박스 = 최근 __BOX__거래일 고가·저가, 중간선 = 그 가운데. 진입은 조건이 나온 다음 날 시가, 같은 날 손절·목표를 둘 다 닿으면
      손절로 보고, 20거래일 안에 둘 다 안 닿으면 그날 종가로 끝낸다고 가정했습니다.</p>
    <p><b>가짜 이탈 후 복귀는 이탈일에 T²가 관리한계를 넘었을 때만 검증된 셋업입니다</b>(검증이력 9.27): 센서 종목 2016~2026
      거래당 +1.97%p, 사전 등록한 표본 밖(바스켓 밖 코스피 시총 상위 200종목) +1.40%p [+0.05, +2.82]로 재현, 11년 중 8년 플러스.
      T² 없는 가짜 이탈은 우위가 없고, ETF에서는 재현되지 않았습니다. 돌파 리테스트는 센서 종목에서만 기준을 넘었고 ETF·표본 밖
      200종목에서 재현되지 않아 추세장 의존 + 선택 편향으로 봅니다(9.18·9.27). 종목마다 잘 맞는다는 차이는 잡음 수준이었습니다. 손익비는 기댓값을 만들지 못합니다 — 목표를 멀리 둘수록
      목표 도달 확률이 그만큼 낮아집니다.</p>
    <p>관리선 = 칼만 필터 추세의 하루 앞 예측 ± 2σ(그날까지의 데이터만 사용). 관리선 밖으로 마감한 날은 "평소와 다른 상태"라는
      뜻이지 되돌아온다는 신호가 아닙니다 — 과거에 하방 이탈 뒤 반등은 시장 전체 반등이었고, 상방 이탈은 오히려 이어졌습니다
      (검증이력 9.14). CUSUM은 추세 변화를 감지할 뿐 이후 방향을 맞히지 못했습니다. 손절 거리(σ)는 손절선이 하루 평소 흔들림
      안쪽인지 보는 용도입니다. 기업 정보의 공시(자사주·유상증자·CB)도 이후 초과수익과의 관계가 확인되지 않은 사실 정보입니다(9.17).
      거래량도 참고용입니다 — 거래량 실린 돌파·조용한 이탈·위쪽 매물대 모두 기준을 넘지 못했습니다(9.19).</p>
    <p>찬성·반대 무게는 통계로 계산한 확률이 아니라 검증 등급에 따라 정한 값입니다: 검증됨(표본 밖 재현) 3 · 유망(두 표본 일관이나
      간발 미달) 2 · 최근경향 1.5 · 약함(판정 미달, 방향만 일관) 1 · 참고(검증 안 됨·재현 실패) 0.5. 신뢰 문구는 가장 강한 근거의 등급으로 정합니다.
      응축·관리선·거래량은 방향이 아니라 수량 조절 항목이라 여기 넣지 않습니다 — 예외: 코스피 하락장의 응축은 20일 뒤 같은 장세 평소보다 −1.9~−2.9%p로 4개 표본 모두 확실해(9.39) 반대 근거(유망)로 넣습니다. 상승장 응축은 방향이 없었습니다.</p>
    <p>관심 종목의 매수 규칙은 오늘의 후보와 같습니다: 상승장 = RS 70 이상 첫 돌파(다음날 시가, 손절 돌파일 종가 − 1ATR, 30일선 청산), 횡보·하락장 = 대량 복귀일(같은 날 복귀가 20개 섹터 이상)에 복귀한 가짜 이탈만(9.152).
      탭의 노란 점 = 오늘 매수 신호 있음.</p>
    <p>수급 흐름은 외국인·프로그램 순매수가 평소와 다르게 꾸준히 쌓이는지(CUSUM 경보)만 보여 줍니다. 하루치 수급은 가격과 같은 날에만
      붙어 있고 다음 날부터는 앞서지 않았습니다(9.15). 꾸준한 순매수·순매도 경보는 790종목 · 2016년부터로 늘려 다시 보니 외국인 · 기관
      세부 주체 · 장세별 모두 이후 20일과 관계가 없었습니다(9.21 · 9.22 재판정 · 9.268).</p>
    <p>보유 판단에 쓰는 수급은 둘: 하락장 이탈일에 외인 · 기관이 받아 줬는지(받아 줌 = 판 경우보다 이후 나음, 검증됨 · 9.269 · 9.271)와
      기관 20일 누적 매수 상위(이후 덜 오름, 참고(약함) · 9.267 · 9.268).</p>
    <p>보유 판단(평단 무관): 상승장 = 추세 강도 상위 20% 보유 유리 · 하위 20% 약세(최근경향) / 횡보·전환 = 60일선 위치 상위 20% 되돌림 주의(최근경향) /
      하락장 = 추세 강도 상위 20% → 하락장 강한 종목, 이후 20일 시장보다 조금 뒤처지는 경향(참고 · 약함, 9.363). 단 PBR이 자기 5년 중 상위 20%면 내지 않음. 상승장 상위 5%는 (강함)(횡보 · 하락장은 상위 5%가 더 강하지 않아 표시 안 함, 9.93). 참고(약함)는 겹치지 않는 요소만(9.81 · 9.85~9.88).
      추세 강도 = 60·120일선 위치 · 52주 고가 대비 · RS의 백분위 평균, 기준은 오늘의 후보 200종목. 매수일을 적은 보유는 그날 셋업 규칙(돌파: 30일선 · 120일 /
      가짜 이탈: 목표 · 20일)을 함께 추적. 가짜 이탈 보유는 매수 후 1~3일째 종가가 진입가 대비 몇 R인지로 손절로 끝날 확률을 표시
      (평소 = 가짜 이탈 전체의 손절 비율 59%. 3일째 −0.5R 아래 82% · +0.5R 이상 29%, 두 기간 같은 계단 — 9.92). 확률이 높아도 남은 기대값은 0 이상이라 일찍 정리하지 않고 손절선만 지킴.</p>
    <p>최근경향 = 2016~2021엔 없거나 반대였지만 최근 5년을 반으로 나눠도 두 쪽 모두 같은 방향인 결과(9.85). 시장이 바뀌면 사라질 수 있어 매년 다시 판정.</p>
    <p>생성 __GENERATED__</p>
  </details>
</body></html>
"""
