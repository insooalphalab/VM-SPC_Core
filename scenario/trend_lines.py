"""지지선 · 추세선 정의 — 검증(research/validate_trendlines.py, 9.310 · 9.311)과 차트 참고 선(render_risk.py)이 같이 쓴다.

스윙 = 앞뒤 k일 중 극값, k일 뒤에야 확정. 어느 날 t의 선은 t까지 확정된 스윙만으로 긋는다(사후에 고른 선 금지).
"""
from __future__ import annotations

import numpy as np


def pivots(x: np.ndarray, k: int, hi: bool) -> np.ndarray:
    """앞뒤 k일 중 극값(왼쪽은 엄격). 확정일 = i + k."""
    out = []
    for i in range(k, len(x) - k):
        w = x[i - k:i + k + 1]
        if hi and x[i] >= w.max() and x[i] > x[i - k:i].max():
            out.append(i)
        if not hi and x[i] <= w.min() and x[i] < x[i - k:i].min():
            out.append(i)
    return np.array(out, dtype=int)


def line_val(p1, y1, p2, y2, x):
    return y1 + (y2 - y1) * (x - p1) / (p2 - p1)


def two_point(piv: np.ndarray, y: np.ndarray, k: int, t: int, rising: bool):
    """t까지 확정된 마지막 두 스윙(간격 ≥ 10일, 앞 점이 t − 120일 안). rising = 뒤 점이 더 높아야 함."""
    j = np.searchsorted(piv, t - k, side="right")
    if j < 2:
        return None
    p1, p2 = piv[j - 2], piv[j - 1]
    if p2 - p1 < 10 or p1 < t - 120:
        return None
    if (y[p2] > y[p1]) != rising or y[p2] == y[p1]:
        return None
    return p1, y[p1], p2, y[p2]


def long_line(pl: np.ndarray, l: np.ndarray, t: int, k: int = 10):
    """장기 상승 추세선 — t까지 확정된 마지막 스윙 저점 셋이 차례로 높아지고 첫 – 마지막 60 – 250일, 가운데가 선 −1% 위."""
    j = np.searchsorted(pl, t - k, side="right")
    if j < 3:
        return None
    q1, q2, q3 = pl[j - 3], pl[j - 2], pl[j - 1]
    if not (l[q1] < l[q2] < l[q3]) or not (60 <= q3 - q1 <= 250):
        return None
    if l[q2] < line_val(q1, l[q1], q3, l[q3], q2) * 0.99:
        return None
    return q1, l[q1], q3, l[q3]


def supports(pl: np.ndarray, l: np.ndarray, t: int, k: int = 5) -> list[float]:
    """최근 250일 확정 스윙 저점 중 ±1.5% 안에 둘 이상 모인 가격대(평균), 오름차순."""
    j = np.searchsorted(pl, t - k, side="right")
    ps = [l[i] for i in pl[:j] if i >= t - 250]
    lv = set()
    for p in ps:
        mem = [q for q in ps if abs(q / p - 1) <= 0.015]
        if len(mem) >= 2:
            lv.add(round(float(np.mean(mem)), 6))
    return sorted(lv)


def unbroken(c: np.ndarray, line, a: int, b: int, tol: float) -> bool:
    """a – b(포함) 종가가 모두 선 × tol 이상."""
    if b < a:
        return True
    xs = np.arange(a, b + 1)
    return bool((c[a:b + 1] >= line_val(*line, xs) * tol).all())


def chart_lines(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> dict:
    """마지막 날 기준 참고 선 — 차트 표시용.

    trend: 장기 상승 추세선(살아 있으면) 또는 단기 상승 추세선(두 점) — (시작 인덱스, 시작값, 끝 인덱스, 끝값, 종류)
    broke: 그 선을 오늘 처음 깼는가(종가 기준)
    support: 오늘 종가 아래 가장 가까운 수평 지지(없으면 None)
    """
    t = len(c) - 1
    out = {"trend": None, "broke": False, "support": None}
    pl10, pl5 = pivots(l, 10, False), pivots(l, 5, False)
    ln = long_line(pl10, l, t)
    kind, tol = "장기", 0.99
    if ln is None or not unbroken(c, ln, ln[2], t - 1, tol):
        ln, kind, tol = two_point(pl5, l, 5, t, True), "단기", 1.0
        if ln is not None and not unbroken(c, ln, ln[2], t - 1, tol):
            ln = None
    if ln is not None:
        out["trend"] = (int(ln[0]), float(ln[1]), t, float(line_val(*ln, t)), kind)
        out["broke"] = bool(c[t] < line_val(*ln, t) * tol)
    lv = [s for s in supports(pl5, l, t) if s < c[t]]
    if lv:
        out["support"] = lv[-1]
    return out
