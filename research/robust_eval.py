"""평가·백테스트 공통 — 한 주에 몰린 사건(시장 동시 반등·급락)의 왜곡을 걷어낸 R.

  drop_top_weeks   진입 주별 R 합이 가장 큰 k개 주를 뺀 사건 (결과를 보고 고르므로 "스트레스 테스트"일 뿐, 판정 기준이 아니라 하한선)
  week_equal_mean  주별 평균 R을 다시 평균 — 같은 주 사건은 한 표로 센다 (결과와 무관하게 정해지는 값)
  robust_stats     위 둘과 플러스 주 비율을 한 번에
  guard            원래 판정이 통과해도 상위 1주를 빼면 R ≤ 0 이면 "단일 주 의존"으로 내린다
"""
from __future__ import annotations

import pandas as pd

DATE, COL = "entry_date", "R"
MIN_WEEKS = 8


def week_key(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.to_period("W-FRI")


def weekly(x: pd.DataFrame, date_col: str = DATE, col: str = COL) -> pd.DataFrame:
    return x.groupby(week_key(x[date_col]))[col].agg(["size", "sum", "mean"])


def drop_top_weeks(x: pd.DataFrame, k: int, date_col: str = DATE, col: str = COL) -> pd.DataFrame:
    if k <= 0 or x.empty:
        return x
    w = weekly(x, date_col, col)
    if len(w) < k + MIN_WEEKS:
        return x.iloc[0:0]
    top = set(w["sum"].nlargest(k).index)
    return x[~week_key(x[date_col]).isin(top)]


def week_equal_mean(x: pd.DataFrame, date_col: str = DATE, col: str = COL) -> float | None:
    if x.empty:
        return None
    return float(weekly(x, date_col, col)["mean"].mean())


def robust_stats(x: pd.DataFrame, ks=(1, 3), date_col: str = DATE, col: str = COL) -> dict:
    if x.empty:
        return {}
    w = weekly(x, date_col, col)
    out = {"R": round(float(x[col].mean()), 2), "주 수": int(len(w)), "플러스 주": round(float((w["sum"] > 0).mean()), 2),
           "주 균등 R": round(week_equal_mean(x, date_col, col), 2)}
    for k in ks:
        t = drop_top_weeks(x, k, date_col, col)
        out[f"상위{k}주 뺀 R"] = round(float(t[col].mean()), 2) if len(t) else None
    return out


def guard(verdict: str, recent: pd.DataFrame, date_col: str = DATE, col: str = COL) -> tuple[str, float | None]:
    """통과(검증됨·약함)한 판정이 상위 1주를 빼도 R > 0 인지. 아니면 '아님(단일 주 의존)'."""
    if verdict not in ("검증됨", "약함"):
        return verdict, None
    t = drop_top_weeks(recent, 1, date_col, col)
    r1 = round(float(t[col].mean()), 2) if len(t) else None
    if r1 is None or r1 <= 0:
        return "아님(단일 주 의존)", r1
    return verdict, r1
