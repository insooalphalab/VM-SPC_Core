"""대시보드의 챔피언-챌린저 탭 · 머리 요약(HTML). v2_render_dashboard.render가 부른다."""
from __future__ import annotations

import html


_CHAMP_LABEL = {"BASELINE": "Baseline (Ridge Logistic)", "CHALLENGER": "Challenger (LightGBM)",
                "REJECTED": "최종 기각 — Legacy 룰만 운영"}
_PLAIN_CHAMP_LABEL = {"BASELINE": "지금 기준: 단순 모델", "CHALLENGER": "지금 기준: 복잡한 모델"}
_CHAMP_BANNER_CLS = {"REJECTED": "border-amber-500/50 bg-amber-500/10 text-amber-300",
                     "BASELINE": "border-cyan-500/50 bg-cyan-500/10 text-cyan-300",
                     "CHALLENGER": "border-purple-500/50 bg-purple-500/10 text-purple-300"}


def _pct(v, digits: int = 1) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def _label_mode_desc(cfg: dict) -> str:
    """라벨링 모드 설명 한 줄 — vm_spc/labeling.py 의 absolute/relative 옵션에 대응."""
    if cfg.get("label_mode") == "relative" and cfg.get("relative_rank"):
        r = cfg["relative_rank"]
        return (f"상대순위: 그날 바스켓 내 상위 {r['top_frac']:.0%}=아웃퍼폼(1) / 하위 {r['bot_frac']:.0%}=언더퍼폼(0), "
                f"중간은 학습&middot;검증에서 제외(유효종목 {r['min_active']}개 미만인 날도 제외)")
    dz = cfg.get("deadzone") or [0, 0]
    return f"데드존: {dz[0]:+.1%} &lt; R(t+1) &lt; {dz[1]:+.1%} 은 학습&middot;검증에서 제외"


def _gate_chip(ok: bool | None, text: str) -> str:
    if ok is None:
        cls, mark = "border-slate-600 bg-slate-700/30 text-slate-500", "·"
    elif ok:
        cls, mark = "border-emerald-500/50 bg-emerald-500/10 text-emerald-300", "&#10003;"
    else:
        cls, mark = "border-red-500/50 bg-red-500/10 text-red-300", "&#10007;"
    return f'<div class="rounded-lg border {cls} px-3 py-2 text-xs"><span class="font-bold mr-1">{mark}</span>{text}</div>'


def _champ_plain_compare(c: dict) -> str:
    """전문용어 없이 한 문장으로 — "누가 몇 번 중 몇 번 맞았는지"만 말한다. 표 전체(지표 이름들)는
    이 문장 아래 접힌 상세에 그대로 남긴다."""
    m = c["metrics"]
    parts = []
    for key, label in (("baseline", "단순 모델"), ("challenger", "복잡한 모델")):
        hcp, n = m[key]["high_conf_precision"], m[key]["n_s_core"]
        parts.append(f"{label}은 강한 신호를 낸 적이 없습니다" if (hcp is None or not n)
                     else f"{label}은 강한 신호 {n}번 중 {hcp:.0%} 맞았습니다")
    return " · ".join(parts) + "."



def _champ_top_signal(c: dict) -> tuple[dict, float, bool] | None:
    """오늘 산출된 예측 중 가장 확신이 강한 것(|P-0.5| 최대) 하나 — 헤더 미리보기용. 챔피언이
    있으면(p_champion) 검증된 값을, 없으면(REJECTED) Baseline 원값을 미검증 참고치로 대신
    쓴다(빈칸보다 낫다는 2026-09-27 사용자 피드백) — 반환: (종목, 확률, validated)."""
    best, best_gap = None, -1.0
    for s in c["scenario"]:
        p = s.get("p_champion")
        if p is None:
            continue
        gap = abs(p - 0.5)
        if gap > best_gap:
            best, best_gap = s, gap
    if best is not None:
        return best, best["p_champion"], True
    for s in c["scenario"]:
        p = s.get("p_baseline")
        if p is None:
            continue
        gap = abs(p - 0.5)
        if gap > best_gap:
            best, best_gap = s, gap
    return (best, best["p_baseline"], False) if best is not None else None


def _champ_direction_table(c: dict) -> str:
    """메인 콘텐츠 — 종목별 '내일 방향 + 확률'. 이 파이프라인이 애초에 예측하는 건 이것 하나뿐이고
    (변동폭은 모델링 대상이 아님), 어느 모델이 더 정확한지는 참고 정보로 아래에 따로 둔다.

    챔피언이 없어도(REJECTED) 빈칸으로 감추지 않는다 — Baseline·Challenger 는 게이트를 못
    넘었을 뿐 확률 자체는 계산돼 있으므로, Baseline 원값을 미검증 참고치로 흐리게 보여준다
    (빈칸보다 낫다는 2026-09-27 사용자 피드백). 검증된 값과는 색·문구로 명확히 구분한다."""
    validated = c["decision"]["champion"] != "REJECTED"
    prob_key = "p_champion" if validated else "p_baseline"
    is_relative = c["config"].get("label_mode") == "relative"
    caption = ("그날 바스켓 평균 대비 상대적으로 강할지&middot;약할지를 확률로 나타냅니다 "
              "(개별 종목의 절대적인 등락을 보장하는 건 아닙니다)." if is_relative else
              "익일 종가가 전일 대비 오를지&middot;내릴지를 확률로 나타냅니다.")
    if not validated:
        caption += (" <b class='text-amber-300'>지금은 게이트를 통과한 모델이 없어 확정된 예측이 아닙니다</b>"
                    " — 아래는 Baseline(단순 모델)의 미검증 참고치입니다.")
    scored = sorted(((abs(s[prob_key] - 0.5), s) for s in c["scenario"] if s.get(prob_key) is not None),
                    key=lambda t: -t[0])
    if not scored:
        return """<p class="text-sm text-slate-300">오늘 산출된 예측이 없습니다.</p>"""
    rows = []
    for _, s in scored:
        p = s[prob_key]
        up = p >= 0.5
        conf = p if up else (1 - p)
        if validated:
            arrow, label, color = ("&#9650;", "상승 우세", "text-emerald-400") if up else ("&#9660;", "하락 우세", "text-red-400")
        else:
            arrow, label, color = ("&#9650;", "상승", "text-slate-400") if up else ("&#9660;", "하락", "text-slate-400")
        rows.append(f"""<tr class="border-b border-slate-700/50">
          <td class="py-1.5 pr-2">{s['name']}<span class="text-slate-500 text-xs">({s['code']})</span></td>
          <td class="py-1.5 px-2 text-right">{s['close']:,.0f}</td>
          <td class="py-1.5 px-2 text-center {color} font-semibold">{arrow} {label}</td>
          <td class="py-1.5 px-2 text-right {color} font-bold">{conf:.0%}</td>
        </tr>""")
    return f"""
      <p class="text-xs text-slate-400 mb-2">{caption}</p>
      <div class="overflow-x-auto">
      <table class="w-full text-sm text-slate-300">
        <thead><tr class="text-xs text-slate-500 border-b border-slate-600">
          <th class="text-left py-1.5">종목</th><th class="text-right px-2">종가</th>
          <th class="text-center px-2">방향</th><th class="text-right px-2">확률</th>
        </tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
      </div>"""


def _champ_benchmark_table(c: dict) -> str:
    m, cfg = c["metrics"], c["config"]
    champ = c["decision"]["champion"]
    cols = [("legacy", f"Legacy Rule<br><span class='text-slate-500 font-normal'>VM Score&ge;{cfg['legacy_threshold']}</span>"),
            ("baseline", "Baseline<br><span class='text-slate-500 font-normal'>Ridge Logistic</span>"),
            ("challenger", "Challenger<br><span class='text-slate-500 font-normal'>LightGBM</span>")]

    def ci(x):
        lo, hi = x.get("ci_lower"), x.get("ci_upper")
        return "—" if lo is None else f"{_pct(lo)} ~ {_pct(hi)}"

    def num(v, fmt="{:.3f}"):
        return "—" if v is None else fmt.format(v)

    def spy(v):
        return "—" if v is None else f"{v:.0f}회"

    outcome_desc = (f"+{cfg['deadzone'][1]:.1%} 이상 오른 비율" if cfg.get("deadzone")
                    else f"그날 바스켓 내 상위 {cfg['relative_rank']['top_frac']:.0%}(아웃퍼폼)에 실제로 들었던 비율")
    rows = [
        ("High-Conf Precision (S_core)", lambda x: f"<span class='text-base font-bold'>{_pct(x['high_conf_precision'])}</span>", True,
         f"채택 기준 지표(주 지표). P&ge;{cfg['tier2']:.2f} 인 날 중 실제 {outcome_desc}"),
        ("95% CI (날짜 클러스터 부트스트랩)", ci, False, f"B={cfg['n_boot']}, 같은 날 관측치는 통째로 리샘플 — Gate 2 판정용"),
        ("|S_core| (Tier 2 신호 수)", lambda x: f"{x['n_s_core']:,}", False, ""),
        ("S_core 신호 빈도 (연환산, 전 종목 합)", lambda x: spy(x["signals_per_year"]), False, ""),
        ("Precision (S_base)", lambda x: _pct(x["precision"]), False, f"P&gt;{cfg['tier1']:.2f} (Tier 1) 기준, 참고"),
        ("|S_base| (Tier 1 신호 수)", lambda x: f"{x['n_s_base']:,}", False, ""),
        ("F1-Score", lambda x: num(x["f1"]), False, "참고"),
        ("Brier Score", lambda x: num(x["brier"]), False, "0.25 이하 권장, 참고 (Legacy 는 이진판정이라 해당 없음)"),
    ]
    head = "".join(
        f"<th class='text-right py-2 px-2 {'text-amber-300' if (k.upper() == champ) else ''}'>{label}"
        f"{' &#9733;' if k.upper() == champ else ''}</th>" for k, label in cols)
    body = []
    for label, fn, primary, tip in rows:
        cls = "bg-cyan-500/5" if primary else ""
        tip_html = f" <span class='hint text-slate-500' title=\"{tip}\">&#9432;</span>" if tip else ""
        cells = "".join(f"<td class='text-right py-1.5 px-2'>{fn(m[k])}</td>" for k, _ in cols)
        body.append(f"<tr class='border-b border-slate-700/50 {cls}'><td class='py-1.5 pr-2 text-slate-400'>{label}{tip_html}</td>{cells}</tr>")
    return f"""
      <div class="overflow-x-auto">
      <table class="w-full text-sm text-slate-300 min-w-[480px]">
        <thead><tr class="text-xs text-slate-300 border-b border-slate-600"><th class="text-left py-2">지표</th>{head}</tr></thead>
        <tbody>{''.join(body)}</tbody>
      </table>
      </div>
      <p class="text-[11px] text-slate-500 mt-2">다중비교 방지: 채택 판정은 High-Conf Precision 하나로만 하고, 나머지는 참고 지표입니다.
        기저율(상승 비율) {_pct(m['baseline']['base_rate'])}.</p>"""


def _champ_scenario_table(c: dict) -> str:
    champ = c["decision"]["champion"]
    active = champ != "REJECTED"
    tier_badge = {
        "S_core": "<span class='rounded px-1.5 py-0.5 bg-emerald-500/20 text-emerald-300 font-semibold'>Tier 2 핵심</span>",
        "S_base": "<span class='rounded px-1.5 py-0.5 bg-cyan-500/15 text-cyan-300'>Tier 1 방향</span>",
        "none": "<span class='text-slate-500'>신호 없음</span>",
        None: "<span class='text-slate-600'>비활성</span>",
    }
    is_relative = c["config"].get("label_mode") == "relative"
    rows = []
    for s in c["scenario"]:
        legacy = ("<span class='text-emerald-300'>발동</span>" if s["legacy_signal"] else "<span class='text-slate-500'>—</span>")
        vm = "—" if s["vm_score"] is None else f"{s['vm_score']:.3f}"
        pb = "—" if s["p_baseline"] is None else f"{s['p_baseline']:.3f}"
        pc = "—" if s["p_challenger"] is None else f"{s['p_challenger']:.3f}"
        line_up = "—" if s["line_up"] is None else f"{s['line_up']:,.0f}"
        line_down = "—" if s["line_down"] is None else f"{s['line_down']:,.0f}"
        strong = "font-semibold text-slate-100"
        pb_cls = strong if champ == "BASELINE" else "text-slate-500"
        pc_cls = strong if champ == "CHALLENGER" else "text-slate-500"
        rows.append(f"""<tr class="border-b border-slate-700/50">
          <td class="py-1.5 pr-2">{s['name']}<span class="text-slate-500 text-xs">({s['code']})</span></td>
          <td class="py-1.5 px-2 text-right">{s['close']:,.0f}</td>
          <td class="py-1.5 px-2 text-right text-emerald-300/80">{line_up}</td>
          <td class="py-1.5 px-2 text-right text-red-300/80">{line_down}</td>
          <td class="py-1.5 px-2 text-right">{vm}</td>
          <td class="py-1.5 px-2 text-center">{legacy}</td>
          <td class="py-1.5 px-2 text-right {pb_cls}">{pb}</td>
          <td class="py-1.5 px-2 text-right {pc_cls}">{pc}</td>
          <td class="py-1.5 pl-2 text-xs">{tier_badge.get(s['tier'], '')}</td>
        </tr>""")
    note = ("챔피언 모델의 P(상승)로 Tier 를 매깁니다 — 굵은 열이 챔피언입니다(어디까지나 약한 방향성 참고 신호입니다)." if active else
            "게이트 판정이 <span class='text-amber-300'>최종 기각</span>이라 ML 방향성 참고 신호(Tier)는 비활성화했습니다. "
            "Baseline·Challenger 확률은 모니터링용으로만 흐리게 표시하고, 운영 판단은 Legacy 룰 열만 봅니다.")
    line_note = ("상대순위 모드라 고정된 가격 기준선이 없습니다(그날 바스켓 내 상대적 우열로 판정)." if is_relative else
                f"상단/하단 기준선은 종가 &times; (1 &plusmn; 데드존 {c['config']['deadzone'][1]:.1%}) — "
                "익일 종가가 이 선 밖으로 나가야 방향이 맞았다/틀렸다를 판정합니다(사이 구간은 노이즈로 보고 판정하지 않음).")
    return f"""
      <p class="text-xs text-slate-400 mb-2">{note} {line_note}</p>
      <div class="overflow-x-auto">
      <table class="w-full text-sm text-slate-300 min-w-[720px]">
        <thead><tr class="text-xs text-slate-500 border-b border-slate-600">
          <th class="text-left py-1.5">종목</th><th class="text-right px-2">종가</th>
          <th class="text-right px-2">상승 기준선</th><th class="text-right px-2">하락 기준선</th>
          <th class="text-right px-2">VM Score</th><th class="text-center px-2">Legacy</th>
          <th class="text-right px-2">P (Baseline)</th><th class="text-right px-2">P (Challenger)</th>
          <th class="text-left pl-2">시그널 계층</th>
        </tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
      </div>"""


def _champ_summary_html(payload: dict) -> str:
    """헤더에 고정으로 뜨는 요약 — 탭을 안 옮겨도 오늘 가장 강한 방향 예측이 뭔지 바로 보인다.
    "어느 모델이 더 정확한가"는 이 파이프라인이 예측하는 대상이 아니라 참고 정보라서, 작게
    아래에 둔다. 근거 상세(Gate 판정·변수기여도·시나리오)는 '챔피언-챌린저' 탭에 그대로 있다."""
    c = payload.get("vm_spc")
    if not c:
        return ""
    d, m = c["decision"], c["metrics"]
    champ = d["champion"]
    active_key = {"BASELINE": "baseline", "CHALLENGER": "challenger"}.get(champ)  # REJECTED 는 셋 다 미강조

    res = _champ_top_signal(c)
    if res is not None:
        top, p, validated = res
        up = p >= 0.5
        conf = p if up else (1 - p)
        if validated:
            arrow, label, color = ("&#9650;", "상승 우세", "text-emerald-400") if up else ("&#9660;", "하락 우세", "text-red-400")
            headline_label = "오늘의 가장 강한 신호"
            note = ""
        else:
            arrow, label, color = ("&#9650;", "상승", "text-slate-400") if up else ("&#9660;", "하락", "text-slate-400")
            headline_label = "오늘의 신호"
            note = " <span class='text-amber-300 font-normal text-sm'>(게이트 미달·참고용)</span>"
        headline = (f"<span class='{color}'>{arrow} {top['name']} {label}</span> "
                    f"<span class='text-slate-400 font-normal text-base'>&middot; 확률 {conf:.0%}</span>{note}")
    else:
        headline_label, headline = "오늘의 신호", "아직 믿을 만한 방향 예측 없음"

    def tile(key: str, label: str, sub: str) -> str:
        hcp = m[key]["high_conf_precision"]
        val = _pct(hcp) if hcp is not None else "—"
        n = m[key]["n_s_core"]
        active = key == active_key
        ring = " ring-1 ring-offset-1 ring-offset-slate-800 ring-cyan-400" if active else ""
        star = " &#9733;" if active else ""
        return f"""<div class="rounded border border-slate-600/50 bg-slate-700/20 px-2 py-1 text-center{ring}">
          <div class="text-sm font-bold text-slate-100">{val}{star}</div>
          <div class="text-[10px] text-slate-400">{label}<span class="text-slate-500"> &middot; {sub}</span></div>
        </div>"""

    tiles = (tile("legacy", "기존 규칙", "Legacy") + tile("baseline", "단순 모델", "Ridge")
            + tile("challenger", "복잡한 모델", "LightGBM"))

    block = f"""
    <div class="rounded-lg border {_CHAMP_BANNER_CLS[champ]} p-3 mt-3">
      <div class="text-xs text-slate-400">{headline_label}</div>
      <div class="text-xl font-bold mt-0.5">{headline}</div>

      <div class="mt-3 pt-3 border-t border-slate-700/60 flex flex-col md:flex-row md:items-center gap-2 justify-between">
        <div class="text-xs text-slate-400">
          참고 &middot; 예측 신뢰도: <span class="text-slate-200">{html.escape(d.get('plain_reason', ''))}</span>
        </div>
        <div class="grid grid-cols-3 gap-1.5">{tiles}</div>
      </div>
      <details class="mt-1 text-[11px] text-slate-500">
        <summary class="cursor-pointer hover:text-slate-400">전문용어로 자세히 보기</summary>
        <p class="mt-1 pl-2">{html.escape(d['reason'])}</p>
      </details>
      <button onclick="document.getElementById('tab-btn-champ')?.click()"
              class="text-[11px] text-cyan-400 hover:text-cyan-300 mt-1 underline underline-offset-2 bg-transparent border-0 p-0 cursor-pointer">
        전체 종목 방향 예측 보기 &rarr;
      </button>
    </div>"""
    if champ != "REJECTED":
        return block
    # 검증을 통과한 모델이 없으면 첫 화면을 차지하지 않게 한 줄로 접는다(2026-09-28 화면 정리 — 대칭 라벨 수정 후
    # 31개 중 29개가 REJECTED 라, 큰 "오늘의 신호" 배너가 대부분 의미 없는 값을 가장 먼저 보여주고 있었다).
    return f"""
    <details class="mt-3 text-xs text-slate-500">
      <summary class="cursor-pointer hover:text-slate-400">구성종목 방향 신호 — 검증을 통과한 모델 없음 (참고치 펼치기)</summary>
      {block}
    </details>"""


def _champ_tab_content_html(payload: dict) -> str:
    c = payload.get("vm_spc")
    if not c:
        return ""
    d, cfg, smp, m = c["decision"], c["config"], c["sample"], c["metrics"]
    champ = d["champion"]
    banner_cls = _CHAMP_BANNER_CLS[champ]

    g1b, g1c = d["gate1"]["baseline"], d["gate1"]["challenger"]
    g2 = d.get("gate2")
    thr = f"{cfg['gate1'] * 100:.0f}%"
    gate2_text = (f"Gate 2 — Challenger&minus;Baseline {g2['margin'] * 100:+.1f}%p (기준 +{cfg['gate2_margin'] * 100:.0f}%p), "
                  f"CI 하한 {_pct(g2['ci_lower'])} {'&gt;' if g2['ci_ok'] else '&le;'} Baseline {_pct(m['baseline']['high_conf_precision'])}"
                  if g2 else "Gate 2 — 둘 다 Gate 1 을 통과해야 진행 (이번엔 해당 없음)")

    min_n = cfg.get('gate1_min_n_core', 30)
    def gate1_text(label: str, g1: dict) -> str:
        hcp = _pct(g1["high_conf_precision"])
        ci = _pct(g1["ci_lower"])
        n_cls = "" if g1.get("n_ok", True) else " text-red-300"
        ref = _pct(g1.get("ci_ref", cfg.get("gate1_ci_lower_min", 0.5)))
        return (f"Gate 1 · {label} {hcp}(기준 &ge;{thr}) · CI 하한 {ci}(기준 &gt; 평소 {ref}) "
                f"· <span class='{n_cls}'>n={g1['n_s_core']}(기준 &ge;{min_n})</span>")

    branch_desc = f"""
      <details class="mt-3 text-xs text-slate-400">
        <summary class="text-cyan-400 cursor-pointer">판정 근거를 전문용어로 자세히 보기</summary>
        <div class="mt-2 grid grid-cols-1 md:grid-cols-3 gap-2">
          {_gate_chip(g1b["passed"], gate1_text("Baseline", g1b))}
          {_gate_chip(g1c["passed"], gate1_text("Challenger", g1c))}
          {_gate_chip(g2['passed'] if g2 else None, gate2_text)}
        </div>
        <p class="mt-3 pl-1 text-slate-500">기준(Gate 1) 은 점추정만 보지 않습니다 — 표본이 작으면 우연히 높게 나온 값도
          점추정 기준은 넘을 수 있어서, 통계적 신뢰구간(CI) 하한이 평소 비율(이 기간 라벨이 1이었던 비율, 최소 50%)보다
          확실히 높고 표본도 충분해야만 통과로 칩니다.</p>
        <ol class="list-decimal pl-8 mt-1 space-y-0.5 text-slate-500">
          <li>단순·복잡한 모델 둘 다 기준 미달 &rarr; <b>최종 기각</b>, 참고 신호도 비활성화, 기존 규칙만 운영</li>
          <li>단순 모델만 기준 통과 &rarr; <b>단순 모델 채택</b>(참고용 신호) — 복잡한 모델만 통과한 예외 시 복잡한 모델 단독 채택</li>
          <li>둘 다 통과 &rarr; 복잡한 모델이 +3.0%p 이상 뚜렷하게 나을 때만 복잡한 모델, 아니면 더 단순한 쪽(오컴의 면도날)
            — 어느 쪽이든 확실한 신호가 아니라 참고용</li>
        </ol>
      </details>"""

    limits = "".join(f"<li>{html.escape(x)}</li>" for x in c.get("limitations", []))
    tickers = ", ".join(t["name"] for t in c["universe"]["tickers"])
    settings = f"""
      <details class="text-xs text-slate-400">
        <summary class="text-cyan-400 cursor-pointer">검증 방식을 전문용어로 자세히 보기</summary>
        <div class="mt-2 pl-4 space-y-1">
          <div>Walk-Forward: 학습 {cfg['train_days']}일 &rarr; Purge {cfg['purge_days']}일 + Embargo {cfg['embargo_days']}일 &rarr;
            검증 {cfg['test_days']}일, {cfg['test_days']}일씩 슬라이딩 &middot; {len(c['folds'])} folds</div>
          <div>{_label_mode_desc(cfg)} ({smp['n_excluded']:,}건 제외, 레이블 {smp['n_labeled']:,}건)</div>
          <div>LightGBM: max_depth={cfg['lgbm']['max_depth']}, num_leaves={cfg['lgbm']['num_leaves']},
            min_data_in_leaf={cfg['lgbm']['min_data_in_leaf']} &middot; Ridge: L2 로지스틱, 표준화 &middot; 두 모델 모두 종목 ID 더미를 통제변수로 포함</div>
          <div>풀링 패널 유니버스 ({len(c['universe']['tickers'])}종목): {html.escape(tickers)}</div>
          <ul class="list-disc pl-5 text-amber-300/80 mt-1">{limits}</ul>
        </div>
      </details>"""

    tw = c["contributions"]["train_window"]
    return f"""
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <section class="card p-4 lg:col-span-2">
        <h2 class="text-sm font-semibold text-slate-300 mb-1">내일 방향 예측 &mdash; {c['as_of_feature_date']} 장마감 기준</h2>
        {_champ_direction_table(c)}
        <details class="mt-3 text-xs text-slate-400">
          <summary class="text-cyan-400 cursor-pointer">확률·기준값을 전문용어로 자세히 보기</summary>
          <div class="mt-2">{_champ_scenario_table(c)}</div>
        </details>
      </section>

      <section class="card p-4 lg:col-span-2">
        <h2 class="text-sm font-semibold text-slate-300 mb-2">참고 &mdash; 이 예측, 얼마나 믿을 만한가
          <span class="text-slate-500 font-normal">({smp['oos_start']}~{smp['oos_end']} 검증 기준)</span></h2>
        <div class="rounded-lg border {banner_cls} p-3">
          <div class="text-lg font-bold">{_PLAIN_CHAMP_LABEL.get(champ, '아직 믿을 만한 신호 없음')}</div>
          <div class="text-xs text-slate-300 mt-0.5">{html.escape(d.get('plain_reason', ''))}</div>
        </div>
        <p class="text-sm text-slate-300 mt-3">{_champ_plain_compare(c)}</p>
        <details class="mt-2 text-xs text-slate-400">
          <summary class="text-cyan-400 cursor-pointer">숫자로 자세히 보기</summary>
          <div class="mt-2">{_champ_benchmark_table(c)}</div>
        </details>
        {branch_desc}
      </section>

      <section class="card p-4">
        <h2 class="text-sm font-semibold text-slate-300 mb-3">검증 구간별 적중률</h2>
        <div style="height:300px;"><canvas id="champ-chart-folds"></canvas></div>
        <p class="text-xs text-slate-400 mt-2 italic">&rarr; 빈 칸은 그 구간에서 강한 신호가 한 번도 안 나온 경우입니다.
          구간마다 표본이 작아 흔들림이 크므로, 최종 판정은 전체 기간을 합친 값으로 합니다.</p>
      </section>

      <section class="card p-4">
        <h2 class="text-sm font-semibold text-slate-300 mb-3">무엇을 근거로 판단했나
          <span class="text-slate-500 font-normal">(최근 학습창 {tw[0]}~{tw[1]})</span></h2>
        <div class="text-xs text-slate-400 mb-1">단순 모델이 중요하게 본 요인</div>
        <div style="height:140px;"><canvas id="champ-chart-ridge"></canvas></div>
        <div class="text-xs text-slate-400 mt-3 mb-1">복잡한 모델이 중요하게 본 요인</div>
        <div style="height:150px;"><canvas id="champ-chart-lgbm"></canvas></div>
      </section>

      <section class="card p-4 lg:col-span-2">
        {settings}
        <p class="text-[11px] text-slate-500 mt-2">자동 주문은 하지 않습니다 — 장 마감 후 한 번 계산해 익일 시나리오를 만들고, 진입 여부는 사람이 판단합니다.</p>
      </section>
    </div>"""
