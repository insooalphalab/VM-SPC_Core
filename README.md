# VM-SPC Core

국내 섹터 ETF 39개와 구성종목을 매일 장 마감 후 분석하는 **의사결정 보조 도구**입니다. 반도체 공정의 가상계측(VM)과
SPC(칼만 · CUSUM · Hotelling T²) 기법을 주가에 적용합니다. 평일 16:30에 자동으로 돌고, 결과를 텔레그램과 구글 드라이브로 받습니다.
자동 주문은 없고, 진입 여부는 사람이 판단합니다.

## 이 도구가 알려주는 것

2016년부터의 데이터로, 기준을 먼저 적고(사전 등록) 두 기간(2016–2021-05 / 2021-06 이후)과 코스피 장세 3분할(60일선 기준 상승장 · 횡보·전환 · 하락장)로
판정한 결과입니다. 숫자는 비용 0.3%를 뺀 값이고, R = 손절 거리 1개 단위 손익, 배수 = 수익 배수(이긴 거래 R 합 ÷ 진 거래 R 합).
결론 요약은 `VM_SPC_Core_검증이력.md`, 실험별 기록은 주제별 `docs/검증/`(돌파 · 가짜 이탈 · 보유 판단 · 장세 · 수급 등), 한 줄 목록과 재판정 일정은 `docs/검증/목록.csv`.

| 등급 | 내용 | 숫자 | 화면 |
|---|---|---|---|
| **검증됨** | 상승장 · RS 70 이상 30일 박스 첫 돌파 → 다음날 시가, 손절 돌파일 종가 − 1ATR, 30일선 이탈까지 보유 (9.62 · 9.72 · 9.251) | 승률 19.6% · +0.35R · ×1.41 | 오늘의 후보 돌파 목록 |
| | 대량 복귀일(그날 가짜 이탈 복귀 섹터 ≥ 20, 연 4회 안팎)의 가짜 이탈(박스 하단 이탈 후 3일 안 복귀) (9.152 · 9.153) | 2021-06 이후 승률 58% · +0.56R · ×2.68 (그 밖의 날 −0.04R) | 오늘의 후보 가짜 이탈 목록 |
| | 대량 복귀일 후보가 칸보다 많을 때 손절 거리 짧은 순 매수 (9.164 · 9.218) | 무작위 순서 상위 5% 초과 | 가짜 이탈 목록 순서 |
| | 하락장에서 추세 강도 상위 20% 보유 종목은 이후 시장보다 약함 → 이익 실현 고려 (9.81) | 이후 20일 시장 대비 −1.3%p에서 −3.1%p | 보유 탭 |
| | 하락장 이탈일(음봉 · 박스 하단 또는 60일 최저 종가 아래) 외인 + 기관 20일 최대 순매수 종목은 같은 날 순매도 종목보다 이후 나음 — 상대 정보, 단독 매수 신호 아님 (9.269 · 9.271) | 20일 시장 대비 +3.3% vs +1.1% | 보유 탭 이탈일 줄 |
| | 응축(변동성 · 고저폭 하위 20%) 뒤 20일 안 변동성 1.5배 이상 확대 (9.14) | ETF 27% vs 평소 14% | 인덱스 ⚡ 배지 |
| | ETF 괴리율 되돌림 (9.5 · 9.9) | +6.7%p | 인덱스 예측 카드 |
| **최근경향** (2021-06 이후 두 반쪽 같은 방향, 2027-06 재판정 · 화면에는 등급 글자 없음) | 상승장 추세 강도 상위 20% = 보유 유리, 횡보장 60일선 위치 상위 20% = 되돌림 주의 (9.81 · 9.86) | +2.4%p / −1.3%p (20일) | 보유 탭 |
| | 약세 판단 종목이 PBR 5년 상위 20%면 약세 신호 약함 (9.128 · 9.129) | +1.0–1.4%p (20일) | 보유 판단 뒤 "PBR 상단" |
| | 이탈일 PBR 5년 하위 10% 가짜 이탈 (9.121) | 승률 53% · ×2.31 | 별 뒤 ☆ |
| **관찰** (거래 규칙 아님) | 평소 날 응축(박스 폭이 20일 전의 70% 이하) 가짜 이탈 + T² (9.207, 2027-06 재판정) · 응축 + 저평가 + 투매 2.12배 이상 (9.215 · 9.216) | 134건 승률 47 / 49% · +0.39 / +0.43R · ×1.72 / 1.89 | 오늘의 후보 관찰 카드(차트) · 텔레그램 👀 |
| **승률 모형** | 가짜 이탈: T² · 장세 · 이탈 깊이 · 복귀 캔들 종가 위치 · 이탈일 프로그램 매도 z (9.45 · 9.48 · 9.79) | 2021-06 이후 AUC 0.61 | 후보 승률, ★ 깊이 6% 이상 · ☆ 3.5–6% |
| **기대치 안내** | 가짜 이탈 매수 후 1–3일째 종가 위치별 손절로 끝날 확률 (9.92) | 3일째 −0.5R 아래 82% · +0.5R 이상 29% (평소 59%) | 셋업 보유 탭 |
| **약함** (방향 일관, 기준 미달) | 돌파: 컵앤핸들 (9.115) · 실적 공시 0–5일 안 (9.124) · 섹터 동반 돌파 (9.137) · 과열(상단 +4% 초과) R 낮음 (9.67) / 가짜 이탈: 투매 배수 (9.215 · 9.216) / 보유 참고 태그 (9.87) · 기관 20일 누적 매수 상위 = 이후 덜 오름 (9.267 · 9.268) | 투매: 순위 상관 +0.13 / +0.16 · 기관: 추세 맞춘 뒤 −0.4 – −0.8%p | 칩 · 참고 태그 |
| **경고** (아님, 사용자 결정) | 상한가(+29% 이상) 돌파 (9.134) | 손실 시 평균 −16% | 경고 칩 |
| **상태 정보** | 바스켓 · 종목 PER/PBR 5년 위치, 칼만 관리선 평소 범위 | | 인덱스, 리스크 페이지 |

**방향 정보 없음** (기준 미달 또는 기간마다 엇갈림 — 화면에 넣지 않음)

| 영역 | 확인한 것 (절) |
|---|---|
| 돌파 변형 | 돌파의 힘 · 거래량 · 베이스 길이 · 이평선 동시 돌파 · RS 가속 · 진입 방아쇠 · 익절 · 나눠 사기 · 확인 후 매수 (9.52–9.77), 거래량 가뭄 · 매물대 (9.101 · 9.108 · 9.109), 바람개비 · 상장 이후 고점 · 오닐 기저 8종 · 기저 크기 · 흔들기 · 오버행 · 잠정실적 (9.110–9.126), 보유 상한 · 장세 전환 시 청산 당기기 · 손절 13% 제외 (9.133 · 9.140 · 9.145), 응축 위쪽 탈출 (9.212 · 9.213 · 9.217) |
| 가짜 이탈 변형 | 3일 기다려 · 하루 늦게 · 복귀일 종가 · 10일 짧은 호흡 (9.94–9.107), 정교화 룰 · 손잡이 2차 진입 · 자사주 · 손절/익절 39조합 · 체류 일수 (9.119–9.141), 이탈 직후 매수 · 알림 창 매수 (9.162 · 9.171), 5일선 기울기 · 급락일 손절 보류 · 바닥 다지기 · 칼만 관리선 · 차트 모양 이웃 (9.195–9.199), 응축 뒤 중앙 · 10분할 · 20/80/0 진입 (9.200–9.205, 승률과 손익비만 맞바꿈), 대량 복귀일 T² 선별 · 투매 순서 (9.209 · 9.218) |
| 평소 횡보 · 하락장 | 횡보장 돌파 · 지수 20일선 · 전환일 매수 · 박스 하단 지지 · 과매도 · 공포 지수 (9.89–9.91 · 9.103), PEAD · 신용 급감 · 내부자 매수 · 볼린저 · 배당 · 변동성 (9.154–9.160), 이평 수렴 · 정배열 · 섹터+RS · 저변동성 (9.172–9.175), 60일선 이격 · 기울기 · 배열 · 조건검색식 · 그물망 (9.184–9.192) |
| 보유 · 청산 | 60일선 위치 분할 익절 · 청산 24개 (9.182 · 9.183), +15% · +25% 나눠 익절 (9.276, R을 깎음), 박스 상단 돌파 뒤 팔기 — 되돌림 · 50/20일선 이격 · 이격 시간 · 섹터 · PBR (9.219–9.225, 파는 쪽이 이긴 칸 없음) |
| 섹터 · 장세 기준 | 업종 · 종목 장세 기준 (9.253 · 9.254, 코스피 기준이 가장 나음), 테마 열기 식음 체크리스트 (9.255), 섹터 묶음 매수 (9.138), 섹터 선택 + RS (9.174), 약세 업종 로테이션 (9.226, 오히려 손해), 업종 순환 (9.227, 없음 — 3–12개월 추세 지속), 횡보장 섹터 효과 (9.229, 지금 표본으로 잴 수 없음) |
| 수급 · 외부 자료 | 투자자별 · 기관 세부 · 쌍끌이 · CUSUM 경보 (9.15 · 9.21–9.23, 790종목 · 2016– 재판정 · 장세별 9.268), 장기 누적 (9.82), 외인 · 기관 연속 매수 · 연기금 (9.246 · 9.249), 공매도 · 대차 (9.247), 시장 외국인 급전환 (9.248), 매집 · 분산 (9.99 · 9.269), 투매를 개인이 받은 날 (9.273), 기울기 급변 · 가속 (9.272), 시총 대비 대량 누적 (9.274, 많이 산 쪽이 판 쪽보다 약함), 돌파일 프로그램 순매도 (9.100), DART 공시 (9.17), 유동성 (9.98), 종목 리포트 상향 (9.106), 목표가 갭 (9.194), 리포트 발굴 조합 · 탈락 트리거 (9.275, 오히려 약함) |
| 거래량 이론 | 돌파일 거래량 (9.58 · 9.77 · 9.114), 바닥권 투매 거래량 단독 매수 (9.230), 천장권 거래량 폭발 (9.231, 횡보 1.5배 급등 칸만 경고 후보), 눌림 거래량 급감 (9.232), 이평선 대량 이탈 vs 거래량 없는 이탈 (9.233) |
| 모양 · 상대강도 · 유동성 | 추세 매끄러움 (9.234, 낙폭만 얕음), Amihud 비유동성 (9.235, 생존 편향 의심으로 보류), 지수 급락일에 버틴 종목 (9.236, 오히려 약함) |
| 달력 · 공시 · 재무 | 1월 효과 · 배당락 회복 · 만기일 (9.239–9.241), 자사주 소각 · CB/BW 청구 시작일 (9.242 · 9.243), F-Score · 발생액 (9.244 · 9.245, 생존 편향으로 판정 보류) |
| 패턴 · 지표 | 교과서 패턴 4종 (9.29 · 9.30), 반전 5종 · 천정 5종 (9.122 · 9.177), 1:2:6 단계 매수 (9.139), RSI (9.193), 다중 MACD 단일 종목 타이밍 (9.96 · 9.97), 장세 GMM (9.84) |

추세 추종형(돌파)은 코스피 상승장에서만, 되돌림형(가짜 이탈)은 대량 복귀일에만 됩니다. 평소 횡보 · 하락장에서 기대값이 확실히 0보다 큰 규칙은
아직 없어 그때는 현금(신규 매수 없음)이 기본입니다. 그래서 두 페이지 맨 위에 **지금 장세와 그 장세에 맞는 전략**을 한 줄로 보여 줍니다.
검증 틀은 알려진 5일 단기 되돌림(순위 상관 −0.024)을 잡아내는 것으로 확인했습니다(9.28) — 위의 "없음"들은 틀이 둔해서가 아니라 실제로 없는 것입니다.
단, 횡보장 섹터 효과처럼 표본이 작아 잴 수 없는 것은 "없음"이 아니라 "판단 불가"로 두고 새 기간이 쌓이면 재판정합니다(9.229).

## 화면

- **`results/index.html`**: 전체 ETF 카드(모바일 대응, 외부 CDN 없음). ETF 자체 예측과 적중률(평소 비율 병기), 구성종목 중 최고 신호,
  응축 배지, 바스켓 PER/PBR, 리스크 페이지 링크, 맨 아래 섹터 리포트 흐름 한 줄. 카드를 누르면 바스켓별 `dashboard_v2.html`.
- **`results/scenario/risk_scenarios.html`**: **보유 · 관심 종목**. 맨 위 장세 한 줄 · 시황 한 줄 · 보유 요약(종목당 오늘 할 일).
  - **보유**(평단 무관): 장세별 순위 판단(위 표), "(강함)"은 상승장 상위 5%만(9.93), 약세 판단이라도 PBR 5년 상위 20%면 "PBR 상단",
    하락장에서 최근 이탈일이 있으면 그날 외인 · 기관이 받아 줬는지 / 팔았는지 한 줄(9.269). 매수일을 적으면 그 셋업 규칙(돌파: 손절 · 30일선 · 120일 /
    가짜 이탈: 손절 · 박스 상단 · 20일)을 추적하고, 가짜 이탈은 1–3일째 손절 확률을 표시. 탭 위쪽은 현재 상태 숫자(30 · 60일선, 추세 순위, 52주 고가, 5일선)와 30일선 차트.
  - **관심**: 오늘의 후보와 같은 매수 규칙(상승장 RS 70 돌파 / 횡보 · 하락장 대량 복귀일 가짜 이탈), 근거 점수(검증됨 3 · 유망 2 · 최근경향 1.5 · 약함 1 · 참고 0.5), 탭 노란 점 = 오늘 매수 신호.
  - **참고 자료(트래커)**: 탭 맨 아래 접힌 칸 — 리포트 60일 목록, 최근 5분기 실적(YoY · QoQ · 이익률), 90일 자본 정책 공시, 수급 20 · 60일 누적, PER/PBR 5년 범위. 판단에 쓰지 않음.
- **`results/scenario/screen.html`**: **오늘의 후보** — 코스피 시총 상위 200에서 지금 장세 전략표(`scenario/screen.py` PLAYBOOK)에 맞는 종목.
  상승장 = RS 70 돌파, 하락장 = 대량 복귀일 가짜 이탈(응축 종목 제외), 횡보·전환 = 대량 복귀일 가짜 이탈(관찰). 시점별 목록(오늘 종가로 완료 → 내일 시가 /
  최근 5일 안 완료 · 아직 유효 / 조건 전) 안에서 가짜 이탈은 손절 거리 짧은 순, 돌파는 승률 높은 순. 오른쪽 숫자 = 승률 · 기대값 R · ×수익 배수 · 평소 승률.
  칩 = 손절 −x% · 투매 n배 · 섹터 동반 돌파 · 실적 · 컵앤핸들 · 과열 · 상한가. 평소 날에는 아래 **관찰 카드**(응축 · T² / 응축 · 저평가 · 투매)를 이유가 보이는 차트와 함께 표시.
  얕은 이탈(3.5% 미만) · 거래소 조치 종목은 뺌. 탭은 자바스크립트 없이 동작. 디자인 시범 테마(색 토큰 · Archivo / Noto Sans KR / IBM Plex Mono 글꼴)는 이 페이지에만 적용.
- 리서치 채널 원문(날짜별 Markdown)은 2026-10-10부터 VM-Hub `5_news` 폴더의 `results\research_md`에 쌓인다.
- 관심 종목 찬성 · 반대 근거에 외국인 · 프로그램 CUSUM 경보는 넣지 않음(9.21 재판정 · 9.268 · 9.272) — 상태 칸 표시만.

## 빠른 시작

```powershell
pip install -r requirements.txt                                    # Python 3.11+
copy .streamlit\secrets.example.toml .streamlit\secrets.toml       # KIS 앱키 · DART 키 · 텔레그램 입력
copy basket_watchlist.example.json basket_watchlist.json           # 종목 · 테마 · 타겟 ETF
copy scenario_targets.example.json scenario_targets.json           # 보유 · 관심 종목
python vm_predict/v2_run.py                                        # 수집 → 연산 → 대시보드
python vm_spc/pipeline.py                                          # 챔피언-챌린저 + index.html
```

`basket_watchlist.json`은 종목마다 `theme` 태그를 달고 `themes`에 테마별 타겟 ETF를 지정하면 바스켓이 자동으로 만들어집니다.
`scenario_targets.json`은 `{"stocks": [{"code": "005930", "hold": true}, {"code": "039490", "hold": true, "buy_date": "2026-10-02"}, {"code": "222800"}]}` 형식입니다.
`hold` = 보유, `buy_date` = 셋업으로 산 날(그 셋업 규칙을 추적), 둘 다 없으면 관심 종목. 평단은 쓰지 않습니다.
두 파일과 `.streamlit/secrets.toml`은 깃허브에 올리지 않고(`.gitignore`), 앞의 두 파일은 매일 구글 드라이브에 백업됩니다.

## 매일 자동 실행

작업 스케줄러 "VM-SPC Core 일일 업데이트"가 평일 16:30에 `scripts/run_daily_pipeline_hidden.vbs` → `run_daily_pipeline.ps1`을
실행합니다(PC가 꺼져 있었으면 켜질 때 따라잡음). 약 15분, 로그는 `logs/pipeline_*.log`에 30일 보관.

1. `vm_predict/v2_run.py`: 일봉 증분 수집 → 연산 → 대시보드
2. `pair_spc/run_pair_spc.py`: 대표종목 공적분 SPC
3. `dart_events/collect.py --recent`: DART 최근 2년 재무 · 공시 + PER/PBR
4. (텔레그램 수집은 2026-10-10부터 VM-Hub 5_news가 한다. 여기서는 그 표를 읽어 `reports/render.py` 섹터 리포트 흐름 · `reports/market_brief.py` 시황 한 줄만 만들며, VM-Hub 16:00이 실행)
5. `vm_spc/pipeline.py`: 챔피언-챌린저 → `index.html`
6. `stock_track/collect_program.py --screen` → `scenario/sector_map.py --bars`(섹터 ETF 일봉) → `scenario/screen.py`: 오늘의 후보(대량 복귀일 기록)
   → `scenario/render_risk.py`: 보유 · 관심 페이지(목록 종목 수급 · 신용 증분 포함, 대량 복귀일 기록을 읽음)
7. `results/` → `G:\내 드라이브\VM-SPC_Core` 미러링, `basket_watchlist.json` · `scenario_targets.json` 백업
8. `vm_spc/notify_telegram.py`: ① ETF 요약 + `index.html` ② 보유 · 관심 요약 + `risk_scenarios.html` ③ 오늘의 후보 + `screen.html`
   (③에 평소 날 관찰 한 줄 👀, 실패 시 5 · 15초 뒤 재시도, 같은 거래일은 생략, 앞 단계 실패 시 경고)
9. 금요일만(급하지 않은 수집): 검증용 791종목 프로그램매매 · 신용잔고 · DART 분기 재무, 센서 191종목 투자자별 수급, 코스피 시장 투자자별 수급, 종목 → 섹터 매핑(ETF 구성종목)

주의:
- 스케줄러는 PowerShell을 VBScript로 창 없이 띄웁니다. `powershell -WindowStyle Hidden`은 창이 보이고, 클릭하면 프로세스가 멈춥니다.
- `run_daily_pipeline.ps1`은 **UTF-8 BOM 포함**으로 저장해야 합니다. 없으면 PowerShell 5.1이 한글 경로를 깨뜨립니다.
- 텔레그램 확인만: `python vm_spc/notify_telegram.py --dry-run`, 강제 재전송: `--force`, 빠진 묶음만: `--only etf|stock|screen`.

## 도구별 실행

| 도구 | 명령 | 비고 |
|---|---|---|
| 예측모델 (VM-SPC) | `python vm_predict/v2_run.py [--basket 이름] [--no-fetch]` | 매일 |
| 챔피언-챌린저 | `python vm_spc/pipeline.py [--basket 이름]` | 매일, 9.10 |
| PAIR-SPC | `python pair_spc/run_pair_spc.py` | 매일 |
| DART | `python dart_events/collect.py --recent` · `--validation` · `valuation.py` · `growth.py` · `collect_extra.py --retire --cbdetail --fullfs`(검증용, 수동) | 9.17 · 9.78 · 9.242–9.245 |
| 보유 · 관심 페이지 | `python scenario/render_risk.py [종목코드 ...] [--no-fetch]` | 매일 |
| 오늘의 후보 | `python scenario/screen.py [--no-fetch]` | 매일, 전략표 = `PLAYBOOK` |
| 섹터 리포트 흐름 · 시황 한 줄 | `python reports/render.py` · `reports/market_brief.py` | VM-Hub 16:00이 실행. 원문 수집은 `..\VM-Hub\5_news\reports` |
| 후보 승률표 | `python research/build_winrate_table.py` | 몇 달에 한 번(약 15분), 승률 · R · 수익 배수 |
| 수급 · 프로그램 · 신용 · 공매도 | `python stock_track/collect_investor_detail.py` · `collect_program.py` · `collect_credit.py` [`--validation` · `--screen`] · `collect_market_investor.py` · `collect_short.py`(공매도 · 대차, 2016–, `--update` = 이어 붙이기) | 검증용 791종목만(전 종목은 하지 않음). 투자자 일별도 `--validation --since=20160101`로 2016–까지 |
| 실전 기록 (9.355) | `python research/track_stock_combo.py --date <월말>` · 인자 없이 = 결과 채우기 | 허브 hub_month가 실행, 리포트 반영 없음. 종목 합성 피하기 · 9.325 합집합 · 9.332 칸 → `results/track_stock_combo.json` |
| ETF 순위 / 종목 추적 | `python etf_rank/run.py` · `python stock_track/run.py` | 수동, 화면 제외(9.12 · 9.7) |
| 바스켓 후보 스캔 | `python core/v2_etf_scanner.py [--limit 60]` | 결과는 검토 후 직접 옮김 |

검증 스크립트는 `research/`에 모았습니다(재현용, 결과는 `results/*.json`). 절 ↔ 스크립트 대응은 `docs/검증/목록.csv`의 스크립트 열.

| 주제 (기록 파일) | 대표 스크립트 (`python research/…`) | 절 |
|---|---|---|
| ETF 예측 · 도구 (01) | `forward_horizons.py` · `fetch_long_history.py` · `validate_dart_events.py` | 9.1–9.24 |
| 패턴 · 레벨 · 지표 (02) | `validate_box.py` · `validate_levels.py` · `validate_patterns.py` · `validate_base_patterns.py` · `validate_ichimoku.py` · `validate_fib_doe.py` · `validate_elliott_doe.py` · `validate_mfi.py` | 9.18–9.30 · 9.110–9.193 일부 · 9.230 · 9.232 · 9.311–9.317 · 9.346 · 9.347 |
| 가짜 이탈 (03) | `validate_stops.py` · `validate_fail_*.py` · `validate_recover_sector.py`(대량 복귀일) · `robust_eval.py`(주 몰림 보정) · `validate_entry_order.py` · `validate_squeeze_t2_pbr.py` · `validate_fail_volume_doe.py` | 9.31–9.51 · 9.92–9.107 · 9.119–9.218 일부 |
| 돌파 (04) | `validate_breakout_edge.py` · `validate_trend_principles.py` · `validate_breakout_exits.py` · `validate_spring_breakout.py` · `validate_position_sizing.py` · `validate_squeeze_escape.py` | 9.52–9.78 · 9.111–9.146 · 9.212–9.217 일부 |
| 장세 · 섹터 (05) | `validate_regime.py` · `validate_regime_gmm.py` · `reclassify_recent.py` · `validate_sector_power.py` · `validate_hub_themes2.py` · `validate_hub_quarter.py` · `validate_cross_section2.py` · `validate_credit_adr_trend.py` · `validate_risk_flow.py` | 9.36–9.40 · 9.84–9.91 · 9.135–9.142 · 9.226–9.229 · 9.277–9.310 · 9.343–9.349 · 9.353 |
| 보유 판단 (06) | `validate_holding_regime.py` · `validate_hold_valuation.py` · `validate_exit_rules.py` · `validate_box_top_hold.py` · `validate_box_top_ma20gap.py` · `validate_gap_time.py` | 9.80–9.97 · 9.128–9.130 · 9.181–9.183 · 9.219–9.225 · 9.231 · 9.233 · 9.234–9.237 |
| 수급 · 외부 자료 (07) | `validate_flow_cusum.py` · `validate_stock_reports.py` · `validate_flow_scan*.py` · `validate_avoid_flags.py` · `validate_wide_cross.py` · `validate_macro_flow.py` · `validate_foreign_view.py` · `validate_spot_futures.py` · `validate_checklist_combo.py` · `validate_stock_combo.py` · `validate_foreign_hold_bond.py` | 9.15 · 9.21–9.26 · 9.82 · 9.98–9.106 · 9.194 · 9.242–9.245 · 9.318–9.340 · 9.342 · 9.345 · 9.350–9.352 · 9.354–9.356 |
| 평소 횡보 · 하락장 대안 (08) | `validate_new_swing.py` · `validate_gap_strategy.py` · `validate_mesh_breakout_doe.py` · `validate_kosdaq_surge.py` | 9.154–9.160 · 9.184–9.192 · 9.239–9.241 |

## 폴더

```
core/         공용 인프라: KIS 인증 · 클라이언트, 설정(Params), 칼만 · CUSUM · T² · 신호 계산, ETF 스캐너
vm_predict/   예측모델: 수집 → 연산 → 대시보드, 괴리율 · 응축 · 신뢰도
vm_spc/       챔피언-챌린저(Walk-Forward + 게이트), index.html, 텔레그램
pair_spc/     대표종목 실증 + 공적분 SPC
dart_events/  DART 재무 · 공시 수집, PER/PBR 상태, 실적 성장
scenario/     보유 · 관심 페이지(render_risk + 자료 risk_data · 판단 risk_judge · 칸 risk_view · 틀 risk_page), 오늘의 후보(screen + 규칙 finders · 관찰 screen_watch · 머리말 screen_view),
              박스 규칙 · T² 판정(box_rules.py — 검증과 화면이 같이 씀), 종목 → 섹터 매핑(sector_map.py)
stock_track/  수급 · 프로그램 · 신용 · 시장 투자자별 수집, 검증용 종목 목록(universe_all.py)
etf_rank/     섹터 ETF 순위(수동, 화면 제외)
reports/      텔레그램 표 읽기(parse · sector) · 섹터 리포트 흐름 · 시황 한 줄 · 거래소 조치(원문 수집은 VM-Hub 5_news)
research/     검증 스크립트(재현용)
docs/검증/    실험 기록(주제별 파일 8개, 번호 9.x 유지) + 목록.csv(한 줄 목록 · 재판정 일정)
scripts/      매일 자동 실행(VBS + PowerShell)
data/ results/ state/ logs/   자동 생성물(.gitignore)
```

모든 스크립트는 프로젝트 루트에서 `python <폴더>/<파일>.py`로 실행합니다.

## 설계상 확정된 판단

- **모든 계산은 인과적**입니다(그날까지의 데이터만 사용). 임계값은 `core/v2_config.Params`에 모여 있습니다.
- **검증은 사전 등록 → 두 기간 · 장세 3분할 → 블록 부트스트랩**으로 하고, 상위 1% · 상위 1주를 뺀 값도 봅니다(9.161). 결과를 보고 기준을 바꾸지 않습니다.
- **검증 기간은 2016년 이후로 고정**합니다. 시장 구조가 다른 과거로 표본을 늘리지 않고, 표본이 모자라면 "판단 불가"로 두고 새 기간에 같은 정의로 재판정합니다.
  확률은 항상 평소 비율과, 규칙 성과는 승률 · R · 수익 배수를 함께 보여 줍니다.
- **"최근경향" 등급**: 2016–2021엔 없거나 반대였지만 2021-06 이후 두 반쪽 모두 같은 방향인 결과. 시장이 바뀌면 사라질 수 있어 매년 다시 판정합니다.
- **`breadth_threshold`는 0.345로 고정**합니다(데이터가 바뀔 때마다 재지정하지 않음).
- **T² 입력은 3개 신호**(가격밴드 · 거래량 · 매물대)입니다.
- **한계**: 구성종목 과거 이력(point-in-time)이 없어 현재 구성으로 근사합니다(생존 편향).

장 마감 후 계산한 참고 정보이며 투자 권유가 아닙니다.
