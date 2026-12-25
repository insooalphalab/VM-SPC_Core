"""9.362 허브 3차 탐색의 피하기 셋(바 · 사 · 아)과 하락장 "버틴 종목" 묶음(자) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_hub_avoid3.py P1 in       # 표본 P0 · P1 · P2, in · ex — validate_hub_five.py(9.361)가 만든 패널에 측정만 더한다
  python research/validate_hub_avoid3.py report      # → results/hub_avoid3.json · hub_avoid3_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_delisted as vd
import validate_fail_doe_market as m
import validate_hub_five as f
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh

ARMS = {"바": (-1, "상승장", 60, None), "사": (-1, "하락장", 60, None), "아": (-1, "하락장", 20, None),
        "자20": (-1, "하락장", 20, None), "자60": (-1, "하락장", 60, None)}
SUPP = {"다(9.361)": (-1, "하락장", 20, None)}
RANKS = ("adv", "lowdays", "skew", "r5p", "ind_flow", "night", "surge", "r20p", "dry", "for", "down")
KEYS = ("P0_in", "P1_in", "P1_ex", "P2_in", "P2_ex")


def since_low(low: pd.Series) -> pd.Series:
    """250일 최저가를 찍은 뒤 지난 거래일 수(같은 값이면 가장 최근)."""
    v = low.to_numpy(float)
    out = np.full(len(v), np.nan)
    if len(v) >= 250:
        w = np.lib.stride_tricks.sliding_window_view(v, 250)[:, ::-1]
        ok = np.isfinite(w).sum(1) >= 200
        out[249:][ok] = np.nanargmin(np.where(np.isfinite(w[ok]), w[ok], np.inf), axis=1)
    return pd.Series(out, index=low.index)


def extra(S: vd.Src, code: str, dates: pd.Series, mkt: pd.Series) -> pd.DataFrame:
    dead = code in S.dead
    b = S.bars(60)(LONG_HISTORY, code)
    b = m.clean(b[~b.index.duplicated()])
    x = (b[b.index <= S.last[code]] if dead else b).reindex(vd.CAL)
    r = x.close.ffill().pct_change().where(x.close.notna())
    d = pd.DataFrame({"lowdays": since_low(x.low), "skew": r.rolling(60, min_periods=40).skew(),
                      "surge": x.volume.rolling(20, min_periods=15).mean() / x.volume.rolling(250, min_periods=200).mean(),
                      "down": (r - mkt).where(mkt < 0).rolling(60, min_periods=10).mean()}, index=vd.CAL)
    p = (vd.DEL if dead else vd.DATA) / "_investor_detail" / f"{code}.csv"
    d["for"] = np.nan
    if p.exists() and p.stat().st_size > 50:
        q = pd.read_csv(p, usecols=["date", "외국인"], dtype={"date": str})
        q.index = pd.to_datetime(q.date)
        q = q[~q.index.duplicated()]["외국인"].astype(float).reindex(vd.CAL) * 1e6
        d["for"] = q.rolling(20, min_periods=15).sum() / (x.close * x.volume).where(q.notna()).rolling(20, min_periods=15).sum()
    return d.reindex(pd.DatetimeIndex(dates))


def panel(sample: str, mode: str) -> pd.DataFrame:
    S = vd.Src(sample, mode)
    P = pd.read_pickle(vd.PARTS / f"five_{sample}_{mode}.pkl")
    mkt = load_bars(LONG_HISTORY, "069500").close.reindex(vd.CAL).pct_change()
    parts = []
    for code, g in P.groupby("code"):
        d = extra(S, code, g.date, mkt)
        d.index = g.index
        parts.append(d)
    return P.join(pd.concat(parts))


def signals(P: pd.DataFrame, w: pd.Series) -> tuple[dict, dict, dict]:
    R = {k: f.wrank(P, k, w) for k in RANKS}
    lo, hi = (lambda k: R[k] <= 1 / 3), (lambda k: R[k] > 2 / 3)
    five = {"① 다": hi("night") & lo("ind_flow"), "② 급증 ∧ 개인": hi("surge") & lo("ind_flow"), "③ 20일 ∧ 안 마름": hi("r20p") & hi("dry"),
            "④ 외국인 ∧ 버팀": hi("for") & hi("down"), "⑤ 사": hi("r5p") & hi("skew")}
    cnt = sum(v.astype(int) for v in five.values())
    sig = {"바": hi("adv") & lo("lowdays"), "사": five["⑤ 사"], "아": lo("ind_flow") & hi("skew"), "자20": cnt >= 2, "자60": cnt >= 2, "다(9.361)": five["① 다"]}
    up, dn = P.reg == "상승장", P.reg == "하락장"
    old = {"상승장 약세": (P.trend <= 0.20) & up, "9.360 −50%": (P.far <= -0.5) & up, "9.355 하위 1/5": P.low355, "9.81 강도 상위": (P.trend >= 0.80) & dn,
           "약세(장세 무관)": P.trend <= 0.20, "9.361 다": five["① 다"] & dn, "9.361 라": (f.wrank(P, "ma120", w) <= 1 / 3) & lo("dry") & up}
    return sig, old, {**five, "개수": cnt}


def known(P: pd.DataFrame, old: dict, rg: str) -> pd.Series:
    """등록한 기존 규칙 — 장세마다 다름."""
    return old["9.355 하위 1/5"] | (old["상승장 약세"] | old["9.360 −50%"] if rg == "상승장" else old["9.81 강도 상위"])


def bundle(P: pd.DataFrame, H: int, five: dict, w: pd.Series) -> dict:
    """자(2개 이상)가 하나씩보다 나은가 — 같은 주끼리 짝지은 차이."""
    base = P.reg == "하락장"
    z = f.gap(P, (five["개수"] >= 2) & base, base, H, w)
    one = pd.DataFrame({k: f.gap(P, v & base, base, H, w) for k, v in five.items() if k != "개수"})
    out = {"자 − 다섯 값 평균": f.J((z - one.mean(axis=1, skipna=False)).dropna(), -1), "자 − ① 단독": f.J((z - one["① 다"]).dropna(), -1)}
    out["하나씩"] = {k: f.J(one[k].dropna(), -1) for k in one}
    n = five["개수"]
    for k, on in {"1개 이상": n >= 1, "딱 1개": n == 1, "딱 2개": n == 2, "3개 이상": n >= 3, "0개": n == 0}.items():
        y = f.gap(P, on & base, base, H, w)
        out[f"개수 {k}"] = {**f.J(y, -1), "비율": round(float(on[base].mean()), 3)}
    return out


def one_arm(P: pd.DataFrame, a: str, spec: tuple, sig: dict, old: dict, w: pd.Series, main_only: bool = False) -> dict:
    hit = known(P, old, spec[1])
    r = f.arm(P, a, sig, old, w, main_only, spec, hit)
    if main_only:
        return r
    base, H = P.reg == spec[1], spec[2]
    on = sig[a] & base
    for k in ("9.81 강도 상위", "9.361 다"):
        if spec[1] == "하락장" and not (k == "9.361 다" and a.startswith("다")):
            r[f"{k} 밖"] = f.J(f.gap(P, on & ~old[k], base & ~old[k], H, w), -1)
            r[f"{k} 안"] = f.J(f.gap(P, on & old[k], base & old[k], H, w), -1)
    if spec[1] == "하락장" and not a.startswith("다"):
        far = hit | old["9.361 다"]
        r["기존 규칙 · 다 밖(서술)"] = f.J(f.gap(P, on & ~far, base & ~far, H, w), -1)
        r["바스켓 안 구간"] = f.episodes(f.gap(P, on & P.basket, base & P.basket, H, w), -1)
    return r


def run(sample: str, mode: str) -> None:
    P = panel(sample, mode)
    one = pd.Series(1.0, index=P.index)
    sig, old, five = signals(P, one)
    both = {**ARMS, **SUPP}
    out = {"갈래": {a: one_arm(P, a, s, sig, old, one) for a, s in both.items()}, "묶음": {str(H): bundle(P, H, five, one) for H in (20, 60)}}
    dn = P.reg == "하락장"
    out["신호끼리 겹침(행이 켜졌을 때 열도 켜진 비율)"] = {a: {b: round(float(sig[b][sig[a] & dn].mean()), 2) for b in ("다(9.361)", "사", "아", "자20")} for a in ("다(9.361)", "사", "아", "자20")}
    if (sample, mode) == ("P1", "in"):
        w = one.where(~P.dead, f.DEAD_W)
        s3, o3, _ = signals(P, w)
        out["W31"] = {a: one_arm(P, a, s, s3, o3, w, True) for a, s in both.items()}
        P.to_pickle(vd.PARTS / "avoid3_P1_in.pkl")
    (vd.PARTS / f"avoid3_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for part, d in out.items():
        for a, v in d.items():
            print("==", part, a)
            for k, r in v.items():
                print("  ", k, r)


def verdict(a: str, res: dict) -> dict:
    ok = lambda v: v["판정"] == "검증됨"
    p1 = res["P1_in"]["갈래"][a]
    main, need = p1["주"], {"P2": ok(res["P2_in"]["갈래"][a]["주"]), "W31": ok(res["P1_in"]["W31"][a]["주"])}
    q = main.get("q")
    grade = main["판정"]
    if ok(main) and a not in SUPP:
        grade = "약함(q > 0.10)" if q is None or q > 0.10 else "검증됨(선택 뒤 재확인)" if all(need.values()) else "불안정"
    use = {"바스켓": ok(p1["바스켓 안"]), "기존 규칙 밖": ok(p1["기존 규칙에 안 걸린 종목 안"])}
    if "하락장 구간" in p1:
        use["구간"] = p1["하락장 구간"]["통과"]
    return {"등급": grade, "등급 조건": need, "화면 조건": use, "화면에 넣을 근거": "없음" if not grade.startswith("검증됨") else "있음" if all(use.values()) else "참고만"}


def report() -> None:
    res, rows = {k: json.loads((vd.PARTS / f"avoid3_{k}.json").read_text(encoding="utf-8")) for k in KEYS}, []
    for key, r in res.items():
        for part in ("갈래", "W31"):
            cells = r.get(part, {})
            for a, q in zip(ARMS, bh([cells[a]["주"]["p"] for a in ARMS]) if cells else []):
                cells[a]["주"]["q"] = q
            for a, v in cells.items():
                rows += [{"갈래": a, "칸": c, "표본": key if part == "갈래" else "W31", **x} for c, x in v.items() if isinstance(x, dict) and "판정" in x]
        for H, v in r["묶음"].items():
            for c, x in {**{k: y for k, y in v.items() if k != "하나씩"}, **v["하나씩"]}.items():
                rows.append({"갈래": f"묶음 {H}일", "칸": c, "표본": key, **x})
    res["판정"] = {a: verdict(a, res) for a in {**ARMS, **SUPP}}
    d = pd.DataFrame(rows).rename(columns={"달 수": "주 수"}).sort_values(["갈래", "칸"], kind="stable")
    d[["갈래", "칸", "표본", "R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "q", "한 주 종목", "주 수"]].to_csv(results_dir() / "hub_avoid3_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "hub_avoid3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for a, v in res["판정"].items():
        print(a, v)
        print("    ", [(k, res[k]["갈래"][a]["주"]["판정"], res[k]["갈래"][a]["주"]["R 앞"], res[k]["갈래"][a]["주"]["R 최근"], res[k]["갈래"][a]["주"].get("q")) for k in KEYS])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
