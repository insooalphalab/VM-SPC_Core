"""9.333 허브 매크로 체크리스트 — 체크 방향 · 순위 창 · 문턱 · 묶음 방식 고르기(앞에서 고르고 최근에서 확인)
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_macro_checklist.py   → results/macro_checklist.json · macro_checklist_combos.csv · macro_checklist_dir.csv

허브 VM-Hub/4_macro/checklist.py 를 import해 체크 정의 · 값 함수를 그대로 쓴다(허브 파일은 읽기만).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
_sys.path.insert(0, str(HUB))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import checklist as ck
import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
OBS = {"d": 252, "w": 52, "m": 12, "q": 4}
STALE = {k: v[1] for k, v in ck.FREQ.items()}
OAS = {"HY 추가이자(OAS)", "BB", "B", "CCC 이하"}
HIS, MIDS, WINS = (0.70, 0.75, 0.80, 0.85, 0.90), (0.50, 0.55, 0.60, 0.65), (1, 3, 5)


def checks() -> list:
    out = []
    for cards, aux in ((ck.CARDS, False), (ck.AUX, True)):
        for no, title, _, cs in cards:
            for label, fn, fq, d, unit in cs:
                out.append({"card": no, "card_title": title, "label": label, "fn": fn, "fq": fq, "d": d, "aux": aux})
    return out


def series(df, c) -> pd.Series:
    s = c["fn"](df).dropna()
    if s.empty:
        return s
    s.index = pd.to_datetime(s.index)
    s = s[~s.index.duplicated()].sort_index()
    if c["fq"] in ("m", "q"):
        s.index = s.index + pd.DateOffset(months=1)
    return s


def positions(s: pd.Series, fq: str, months: pd.DatetimeIndex, years: int, raw: bool, d: int) -> pd.Series:
    """월말마다 순위(raw = 원 순위 — 값이 클수록 1, 아니면 부담 방향 순위). 오래됨 · 창 절반 미만이면 NaN."""
    n = OBS[fq] * years
    vals, idx = s.to_numpy(float), s.index
    out = np.full(len(months), np.nan)
    for i, t in enumerate(months):
        j = idx.searchsorted(t, side="right")
        if j == 0 or (t - idx[j - 1]).days > STALE[fq]:
            continue
        w = vals[max(0, j - n):j]
        if len(w) < n * 0.5:
            continue
        v = w[-1]
        out[i] = (w <= v).mean() if (raw or d > 0) else (w >= v).mean()
    return pd.Series(out, index=months)


def fwd(k: pd.Series, months, H) -> pd.Series:
    c = k.to_numpy(float)
    pos = k.index.searchsorted(months, side="right") - 1
    r = np.full(len(months), np.nan)
    ok = (pos >= 0) & (pos + H < len(c))
    r[ok] = (c[pos[ok] + H] / c[pos[ok]] - 1) * 100
    return pd.Series(r, index=months)


def mdd(k: pd.Series, months, H) -> pd.Series:
    c = k.to_numpy(float)
    pos = k.index.searchsorted(months, side="right") - 1
    r = np.full(len(months), np.nan)
    for i, p in enumerate(pos):
        if p >= 0 and p + H < len(c):
            r[i] = (c[p + 1:p + H + 1].min() / c[p] - 1) * 100
    return pd.Series(r, index=months)


def tert_diff(b: pd.Series, y: pd.Series, sel) -> float:
    z = pd.DataFrame({"b": b, "y": y})[sel].dropna()
    if len(z) < 12:
        return np.nan
    lo, hi = z.b.quantile(1 / 3), z.b.quantile(2 / 3)
    return float(z[z.b >= hi].y.mean() - z[z.b <= lo].y.mean())


def spear(b, y, sel) -> float:
    z = pd.DataFrame({"b": b, "y": y})[sel].dropna()
    return float(z.b.rank().corr(z.y.rank())) if len(z) > 10 else np.nan


def burden(P: dict, cs: list, win: int, hi: float, mid: float, agg: str, with_oas: bool) -> pd.Series:
    cols = [i for i, c in enumerate(cs) if not c["aux"] and c["d"] != 0 and (with_oas or c["label"] not in OAS)]
    M = pd.DataFrame({i: P[(i, win)] for i in cols})
    if agg == "A":
        sc = (M >= hi) * 2 + ((M >= mid) & (M < hi)) * 1
        sc = sc.where(M.notna())
        return sc.sum(1, min_count=1) / (2 * M.notna().sum(1)) * 100
    return (M >= hi).where(M.notna()).mean(1) * 100


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    me = pd.Series(k.index, index=k.index)
    months = pd.DatetimeIndex(me.groupby(k.index.to_period("M")).max().to_numpy())
    months = months[months >= START]
    y60, y20, dd60 = fwd(k, months, 60), fwd(k, months, 20), mdd(k, months, 60)
    months = months[y60.notna().to_numpy()]
    y60, y20, dd60 = y60[months], y20[months], dd60[months]
    pre, rec = months < m.SPLIT, months >= m.SPLIT
    cs = checks()
    S = {i: series(df, c) for i, c in enumerate(cs)}
    # ① 방향
    dirrows = []
    for i, c in enumerate(cs):
        if S[i].empty:
            dirrows.append({"카드": c["card"], "체크": c["label"], "부담 방향": c["d"], "분류": "값 없음"})
            continue
        r = positions(S[i], c["fq"], months, 3, True, c["d"])
        z = pd.DataFrame({"r": r, "y": y60}).dropna()
        row = {"카드": c["card"], "체크": c["label"], "주기": c["fq"], "부담 방향": c["d"], "보조": c["aux"], "달 수": len(z),
               "첫 달": str(z.index.min().date()) if len(z) else None,
               "스피어만 60일 앞/최근": [round(spear(r, y60, pre), 3), round(spear(r, y60, rec), 3)],
               "스피어만 20일 앞/최근": [round(spear(r, y20, pre), 3), round(spear(r, y20, rec), 3)]}
        if len(z) < 24:
            dirrows.append({**row, "분류": "표본 부족", "p": None})
            continue
        lo, hi_ = z.r.quantile(1 / 3), z.r.quantile(2 / 3)
        A = pd.DataFrame({"code": "K", "entry_date": z.index[z.r <= lo], "R": z.y[z.r <= lo].to_numpy()})   # 원 순위 낮은 달
        B = pd.DataFrame({"code": "K", "entry_date": z.index[z.r >= hi_], "R": z.y[z.r >= hi_].to_numpy()})  # 원 순위 높은 달
        ok = min((A.entry_date >= m.SPLIT).sum(), (B.entry_date >= m.SPLIT).sum()) >= 8
        if not ok:
            dirrows.append({**row, "분류": "표본 부족(최근)", "p": None})
            continue
        j_low_better, j_high_better = judge_diff(A, B, rng), judge_diff(B, A, rng)
        good = {"검증됨", "최근경향", "약함"}
        row.update({"낮은 달 − 높은 달 60일 앞/최근": [round(j_low_better["앞"], 3), round(j_low_better["최근"], 3)],
                    "판정(높을수록 약함)": j_low_better["판정"], "판정(높을수록 강함)": j_high_better["판정"], "p": diff_p(A, B, rng)})
        if c["d"] == 0:
            row["분류"] = "높을수록 약함 쪽" if j_low_better["판정"] in good else ("높을수록 강함 쪽" if j_high_better["판정"] in good else "무관")
        else:
            exp, opp = (j_low_better, j_high_better) if c["d"] > 0 else (j_high_better, j_low_better)
            row["분류"] = "일치" if exp["판정"] in good else ("반대" if opp["판정"] in good else "무관")
        dirrows.append(row)
    for r_, q in zip([r for r in dirrows if "p" in r], bh([r.get("p") for r in dirrows if "p" in r])):
        r_["q"] = q
    print("direction done", flush=True)
    # ② · ③ 조합
    P = {(i, w): positions(S[i], c["fq"], months, w, False, c["d"]) if not S[i].empty else pd.Series(np.nan, index=months)
         for i, c in enumerate(cs) for w in WINS}
    combos = []
    for w in WINS:
        for hi in HIS:
            for mid in MIDS:
                combos.append((w, hi, mid, "A"))
            combos.append((w, hi, None, "B"))
    rows = []
    for w, hi, mid, agg in combos:
        b = burden(P, cs, w, hi, mid if mid is not None else hi, agg, False)
        bo = burden(P, cs, w, hi, mid if mid is not None else hi, agg, True)
        rows.append({"창(년)": w, "높음": hi, "높은 편": mid, "묶음": agg,
                     "목표 앞(60일 상위 − 하위 1/3)": tert_diff(b, y60, pre), "목표 최근": tert_diff(b, y60, rec),
                     "20일 앞/최근": [tert_diff(b, y20, pre), tert_diff(b, y20, rec)], "60일 낙폭 차이 앞/최근": [tert_diff(b, dd60, pre), tert_diff(b, dd60, rec)],
                     "스피어만 60일 앞/최근": [spear(b, y60, pre), spear(b, y60, rec)],
                     "OAS 포함 목표 최근": tert_diff(bo, y60, rec), "OAS 포함 스피어만 최근": spear(bo, y60, rec)})
    C = pd.DataFrame(rows)
    best = C.sort_values("목표 앞(60일 상위 − 하위 1/3)").iloc[0]
    w0, h0, m0, a0 = int(best["창(년)"]), float(best["높음"]), best["높은 편"], best["묶음"]
    same = C[(C["창(년)"] == w0) & (C["묶음"] == a0)]
    hi_i = HIS.index(h0)
    if a0 == "A":
        mi_i = MIDS.index(m0)
        nb = same[same.apply(lambda r: abs(HIS.index(r["높음"]) - hi_i) + abs(MIDS.index(r["높은 편"]) - mi_i) == 1, axis=1)]
    else:
        nb = same[same["높음"].apply(lambda h: abs(HIS.index(h) - hi_i) == 1)]
    chance = {"75조합 앞 목표 중앙 · 최저 · 최고": [round(float(C["목표 앞(60일 상위 − 하위 1/3)"].median()), 3), round(float(C["목표 앞(60일 상위 − 하위 1/3)"].min()), 3),
                                               round(float(C["목표 앞(60일 상위 − 하위 1/3)"].max()), 3)],
              "75조합 최근 목표 중앙 · 최저 · 최고": [round(float(C["목표 최근"].median()), 3), round(float(C["목표 최근"].min()), 3), round(float(C["목표 최근"].max()), 3)],
              "앞 · 최근 목표 순위 상관(75조합)": round(float(C["목표 앞(60일 상위 − 하위 1/3)"].rank().corr(C["목표 최근"].rank())), 3),
              "고른 조합의 최근 목표 순위(작을수록 좋음, 75 중)": int(C["목표 최근"].rank().loc[best.name])}

    def confirm(w, hi, mid, agg):
        b = burden(P, cs, w, hi, mid if mid is not None else hi, agg, False)
        z = pd.DataFrame({"b": b, "y": y60})[rec].dropna()
        lo, hq = z.b.quantile(1 / 3), z.b.quantile(2 / 3)
        A = pd.DataFrame({"code": "K", "entry_date": z.index[z.b <= lo], "R": z.y[z.b <= lo].to_numpy()})
        B = pd.DataFrame({"code": "K", "entry_date": z.index[z.b >= hq], "R": z.y[z.b >= hq].to_numpy()})
        j = judge_diff(A, B, rng)
        return {"최근 하위 1/3 달 − 상위 1/3 달 60일": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]],
                "상위1% 뺀 최근": j["상위1% 뺀 최근"], "판정": j["판정"], "p": diff_p(A, B, rng), "달 수 하위 · 상위": [len(A), len(B)]}, b

    conf, bsel = confirm(w0, h0, m0, a0)
    conf_now, bnow = confirm(3, 0.80, 0.60, "A")
    # 창별 비교(문턱 지금 값)
    winrows = []
    for w in WINS:
        for oas in (False, True):
            b = burden(P, cs, w, 0.80, 0.60, "A", oas)
            winrows.append({"창(년)": w, "OAS 포함": oas, "목표 앞": round(tert_diff(b, y60, pre), 3), "목표 최근": round(tert_diff(b, y60, rec), 3),
                            "스피어만 앞/최근": [round(spear(b, y60, pre), 3), round(spear(b, y60, rec), 3)],
                            "부담률 최근 평균": round(float(b[rec].mean()), 1)})
    # 카드별(고른 설정, 허브 카드 등급 기준)
    cardrows = []
    for no, title, _, cs_ in ck.CARDS:
        ids = [i for i, c in enumerate(cs) if c["card"] == no and not c["aux"] and c["d"] != 0]
        M = pd.DataFrame({i: P[(i, w0)] for i in ids})
        sc = ((M >= h0) * 2 + ((M >= (m0 if m0 is not None else h0)) & (M < h0)) * 1).where(M.notna())
        mean = sc.mean(1)
        g = pd.Series(np.where(mean >= 1.34, "R", np.where(mean >= 0.67, "A", "G")), index=months).where(mean.notna())
        r_ = {"카드": no, "제목": title}
        for lab, sel in (("전체", np.ones(len(months), bool)), ("앞", pre), ("최근", rec)):
            yy = y60[sel]
            gg = g[sel]
            r_[f"{lab} 높음 달 − 낮음 달 60일"] = round(float(yy[gg == "R"].mean() - yy[gg == "G"].mean()), 3) if ((gg == "R").sum() >= 5 and (gg == "G").sum() >= 5) else None
            r_[f"{lab} 높음 · 낮음 달 수"] = [int((gg == "R").sum()), int((gg == "G").sum())]
        cardrows.append(r_)
    out = results_dir()
    C.to_csv(out / "macro_checklist_combos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dirrows).to_csv(out / "macro_checklist_dir.csv", index=False, encoding="utf-8-sig")
    res = {"월말 표본": [int(pre.sum()), int(rec.sum())], "① 방향": dirrows,
           "② 창별 비교(0.8 · 0.6 · 묶음 A)": winrows,
           "③ 고른 조합(앞 목표 최소)": {"창(년)": w0, "높음": h0, "높은 편": m0, "묶음": a0, "앞 목표": round(float(best["목표 앞(60일 상위 − 하위 1/3)"]), 3),
                                    "최근 목표": round(float(best["목표 최근"]), 3), "이웃 조합 앞 목표": [round(float(v), 3) for v in nb["목표 앞(60일 상위 − 하위 1/3)"]],
                                    "이웃 조합 최근 목표": [round(float(v), 3) for v in nb["목표 최근"]], "최근 확인": conf},
           "지금 설정(3년 · 0.8 · 0.6 · A)": {"앞 목표": round(tert_diff(bnow, y60, pre), 3), "최근 목표": round(tert_diff(bnow, y60, rec), 3), "최근 확인": conf_now},
           "우연 기대": chance, "카드별(고른 설정)": cardrows}
    (out / "macro_checklist.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "① 방향"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
