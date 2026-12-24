"""오늘의 후보 — 평소 날 관찰 목록(복귀 뒤 거래량 · 박스 조임)과 대량 복귀일 기록(mass_days.json, 9.152)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from box_rules import BOX, t2_flags
from finders import FULL_STAR, RECENT, pbr_low
from risk_data import _open_trade
from v2_config import results_dir

MASS_SECTORS = 20    # 대량 복귀일 = 그날 가짜 이탈 복귀가 나온 섹터 ≥ 20(9.152 검증됨, 복귀일 종가 기준 집계 9.153). 그 밖의 날은 −0.04R이라 매수 없음
MIN_DEPTH, MAX_STAY, RECOVER_DAYS = 0.035, 3, 5   # 9.152 사건 정의와 같게: 첫 이탈 · 깊이 3.5%↑ · 이탈 후 3일 안 복귀
DUMP_BASE = 20       # 투매 배수 = 이탈 ~ 복귀 최대 일거래량 ÷ 이탈 전 20거래일 평균(9.216: 응축 평균 대비가 가장 안정, 순위 상관 +0.13 / +0.16)
DUMP_HIGH, DUMP_DRY = 2.12, 1.0   # 2.12배 = 9.216 앞 기간 상위 1/3 경계 · 1배 미만 = 거래량 없는 이탈(9.215 승률 27–29%, 가장 나쁨)
SQ_SHRINK, SQ_LAG = 0.7, 20       # 박스 응축 = 이탈일 30일 박스 폭 ≤ 20거래일 전 폭의 70%(9.200 B) — 9.39의 변동성 응축과 다른 정의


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
    active_state 는 가장 최근 이탈일을 잡아 검증 사건(첫 이탈일)과 어긋날 수 있어 따로 판정한다."""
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
        if r < n - 1 and (not stop < o[r + 1] < tgt or _open_trade(o, h, l, c, r + 1, stop, tgt) is None):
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
