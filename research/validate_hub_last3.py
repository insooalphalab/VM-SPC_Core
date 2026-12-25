"""9.364 허브 4 · 5차 탐색의 셋(차 사기 · 카 · 타 피하기) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_hub_last3.py P1 in        # 표본 P0 · P1 · P2, in · ex — validate_hub_five.py(9.361)가 만든 패널에 측정만 더한다
  python research/validate_hub_last3.py report       # → results/hub_last3.json · hub_last3_cells.csv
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

import validate_box as vb
import validate_delisted as vd
import validate_fail_doe_market as m
import validate_hub_avoid3 as a3
import validate_hub_five as f
from fundamentals import quarterly
from v2_config import LONG_HISTORY, results_dir
from validate_flow_scan import boot_p
from validate_hub_themes2 import bh

DN, UP, KEYS, CELLS_SEEN = "하락장", "상승장", a3.KEYS, 200
ARMS = {"차": (1, DN, 20, None), "카": (-1, UP, 60, None), "타": (-1, UP, 60, None)}
CONDS = {"차": (("r5p", "하"), ("ind_flow", "상"), ("priv", "상")), "카": (("adv", "상"), ("revg", "하"), ("vwap", "하")), "타": (("adv", "상"), ("vwap", "하"), ("jump", "상"))}


# ── 새 측정 ─────────────────────────────────────────────────────────
def extra(S: vd.Src, code: str, dates: pd.Series) -> pd.DataFrame:
    dead = code in S.dead
    b = S.bars(60)(LONG_HISTORY, code)
    b = m.clean(b[~b.index.duplicated()])
    x = (b[b.index <= S.last[code]] if dead else b).reindex(vd.CAL)
    val, roll = x.close * x.volume, lambda s: s.rolling(120, min_periods=80).sum()
    r = x.close.ffill().pct_change().where(x.close.notna())
    d = pd.DataFrame({"vwap": x.close.ffill() / (roll(val) / roll(x.volume)) - 1,
                      "jump": (r > 0.15).astype(float).where(r.notna()).rolling(60, min_periods=40).sum(), "priv": np.nan}, index=vd.CAL)
    p = (vd.DEL if dead else vd.DATA) / "_investor_detail" / f"{code}.csv"
    if p.exists() and p.stat().st_size > 50:
        q = pd.read_csv(p, usecols=["date", "사모"], dtype={"date": str})
        q.index = pd.to_datetime(q.date)
        q = q[~q.index.duplicated()]["사모"].astype(float).reindex(vd.CAL) * 1e6
        d["priv"] = q.rolling(20, min_periods=15).sum() / val.where(q.notna()).rolling(20, min_periods=15).sum()
    return d.reindex(pd.DatetimeIndex(dates))


def revenue(root) -> pd.DataFrame:
    """code, known(두 분기가 모두 접수된 날), rcept(최근 분기 접수일), revg. 뒤늦게 정정된 옛 분기는 더 새 분기가 나온 뒤면 버린다."""
    fin = pd.read_csv(root / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    q = quarterly(fin, "rev")
    q["k"], q["rcept"] = q.year.astype(int) * 4 + q.q.astype(int), pd.to_datetime(q.rcept_dt, format="%Y%m%d")
    q = q[["stock_code", "k", "value", "rcept"]]
    t = q.merge(q.assign(k=q.k + 4), on=["stock_code", "k"], suffixes=("", "_p"))
    t = t[(t.value > 0) & (t.value_p > 0)]
    t["known"], t["revg"] = t[["rcept", "rcept_p"]].max(axis=1), t.value / t.value_p - 1
    t = t.sort_values(["stock_code", "known", "k"])
    t = t[t.k == t.groupby("stock_code").k.cummax()].drop_duplicates(["stock_code", "known"], keep="last")
    return t.rename(columns={"stock_code": "code"})[["code", "known", "rcept", "revg"]]


def panel(sample: str, mode: str) -> pd.DataFrame:
    S, P = vd.Src(sample, mode), a3.panel(sample, mode)
    parts = []
    for code, g in P.groupby("code"):
        d = extra(S, code, g.date)
        d.index = g.index
        parts.append(d)
    P = P.join(pd.concat(parts))
    t = pd.concat([revenue(vd.DATA)] + ([revenue(vd.DEL)] if S.dead else [])).drop_duplicates(["code", "known"]).sort_values("known")
    P = pd.merge_asof(P.sort_values("date"), t, left_on="date", right_on="known", by="code", allow_exact_matches=False)
    lo = pd.Series(vd.CAL[np.maximum(vd.CAL.searchsorted(P.date) - 200, 0)], index=P.index)
    P["revg"] = P.revg.where(P.rcept >= lo)
    return P.sort_values(["code", "date"]).reset_index(drop=True)


# ── 신호 ──────────────────────────────────────────────────────────
def signals(P: pd.DataFrame, w: pd.Series) -> tuple[dict, dict, dict]:
    R = {k: f.wrank(P, k, w) for k in {k for c in CONDS.values() for k, _ in c}}
    part = {a: {k: (R[k] <= 1 / 3) if s == "하" else (R[k] > 2 / 3) for k, s in c} for a, c in CONDS.items()}
    sig = {a: np.logical_and.reduce(list(p.values())) for a, p in part.items()}
    sig = {a: pd.Series(v, index=P.index) for a, v in sig.items()}
    s5, o5 = f.signals(P, w)
    s3, _, _ = a3.signals(P, w)
    dn, up = P.reg == DN, P.reg == UP
    old = {"9.355 하위 1/5": P.low355, "9.332": o5["9.332"], "9.361 나": s5["나"] & dn, "9.361 다": s5["다"] & dn, "9.81": (P.trend >= 0.80) & dn,
           "상승장 약세": o5["상승장 약세"], "9.360 −50%": o5["9.360 −50%"], "9.361 라": s5["라"] & up, "9.361 마": s5["마"] & up, "9.362 바": s3["바"] & up,
           "약세(장세 무관)": P.trend <= 0.20}
    return sig, old, {"조건": part, "순위": R}


def known(old: dict) -> pd.Series:
    return pd.concat([v for k, v in old.items() if k != "약세(장세 무관)"], axis=1).any(axis=1)


def p_fine(z: pd.Series) -> float | None:
    keep, vb.N_BOOT = vb.N_BOOT, 20000
    try:
        return boot_p(z, np.random.default_rng(1))
    finally:
        vb.N_BOOT = keep


def one_arm(P: pd.DataFrame, a: str, sig: dict, old: dict, part: dict, w: pd.Series, main_only: bool) -> dict:
    sign, rg, H, _ = spec = ARMS[a]
    hit = known(old)
    r = f.arm(P, a, sig, old, w, main_only, spec, hit)
    if main_only:
        return r
    base, cost = P.reg == rg, f.COST if sign > 0 else 0
    on = sig[a] & base
    z = f.gap(P, on, base, H, w)
    r["주"]["p20000"] = p_fine(z - cost)
    r["구간"] = f.episodes(z - cost, sign, rg)
    r["바스켓 안 구간"] = f.episodes(f.gap(P, on & P.basket, base & P.basket, H, w) - cost, sign, rg)
    r["하나씩 뺌: 밖"] = {k: f.J(f.gap(P, on & ~v, base & ~v, H, w), sign) for k, v in old.items() if (v & base).any() and k != "약세(장세 무관)"}
    r["조건 하나씩 뺀 값"] = {f"{k} 뺌": f.J(f.gap(P, pd.concat([v for j, v in part[a].items() if j != k], axis=1).all(axis=1) & base, base, H, w), sign) for k in part[a]}
    e, x = P.date < m.SPLIT, P[f"x{H}"]
    share = lambda g: [round(float((x[g & t & x.notna()] > 0).mean()), 3) for t in (e, ~e)]
    r["평균보다 나은 종목 비율"] = {"신호": share(on), "대상": share(base), "바스켓 신호": share(on & P.basket), "바스켓 대상": share(base & P.basket)}
    r["바스켓 절대 수익"] = f.absolute(P, on & P.basket, f.gap(P, on & P.basket, base & P.basket, H, w), H)
    return r


# ── 카 · 타 · 바의 관계, 급등 날 수 동점 ──────────────────────────────────────
def relation(P: pd.DataFrame, sig: dict, old: dict, part: dict, w: pd.Series) -> dict:
    base, H = P.reg == UP, 60
    T = {"바": old["9.362 바"], "카": sig["카"] & base, "타": sig["타"] & base}
    g = lambda on, b=base: f.gap(P, on & b, b, H, w)
    out = {f"{a} · {b} 밖": f.J(g(T[a] & ~T[b], base & ~T[b]), -1) for a in T for b in T if a != b}
    out["겹침(행 중 열)"] = {a: {b: round(float(T[b][T[a]].mean()), 2) for b in T} for a in T}
    n = sum(v.astype(int) for v in T.values())
    z, one = g(n >= 1), pd.DataFrame({a: g(v) for a, v in T.items()})
    out["묶음 바 ∪ 카 ∪ 타"], out["묶음 바스켓 안"] = f.J(z, -1), f.J(f.gap(P, (n >= 1) & P.basket, base & P.basket, H, w), -1)
    out["묶음 비율(대상 중)"] = round(float((n >= 1)[base].mean()), 3)
    out["묶음 − 셋 평균"] = f.J((z - one.mean(axis=1, skipna=False)).dropna(), -1)
    out["카 ∪ 타"], out["카 ∪ 타 바스켓 안"] = f.J(g(T["카"] | T["타"]), -1), f.J(f.gap(P, (T["카"] | T["타"]) & P.basket, base & P.basket, H, w), -1)
    out["카 ∪ 타 · 바 밖"] = f.J(g((T["카"] | T["타"]) & ~T["바"], base & ~T["바"]), -1)
    for k in range(4):
        out[f"해당 {k}개"] = {**f.J(g(n == k), -1), "비율": round(float((n == k)[base].mean()), 3)}
    core = part["타"]["adv"] & part["타"]["vwap"]
    zc = g(core)
    out["뼈대(거래대금 상 ∧ 매수가 아래)"], out["뼈대 비율"] = f.J(zc, -1), round(float(core[base].mean()), 3)
    for a in ("카", "타"):
        out[f"{a} − 뼈대"] = f.J((one[a] - zc).dropna(), -1)
        out[f"뼈대 · {a} 밖"] = f.J(g(core & ~T[a], base & ~T[a]), -1)
    fixed = core & (P.jump >= 1)
    out["급등 날 수"] = {"0일 비율(대상)": round(float((P.jump[base & P.jump.notna()] == 0).mean()), 3),
                     "날 수별 순위 상위 1/3에 든 비율": P[base & P.jump.notna()].assign(t=part["타"]["jump"], k=P.jump.clip(upper=5)).groupby("k").t.mean().round(3).to_dict(),
                     "주마다 0일 비율 5 · 50 · 95%": P[base & P.jump.notna()].assign(o=P.jump == 0).groupby("date").o.mean().quantile([.05, .5, .95]).round(3).tolist(),
                     "1일 이상 고정": f.J(g(fixed), -1), "1일 이상 고정 바스켓": f.J(f.gap(P, fixed & P.basket, base & P.basket, H, w), -1),
                     "종목 수(순위 · 고정 · 둘 다)": [int(T["타"].sum()), int((fixed & base).sum()), int((T["타"] & fixed).sum())]}
    return out


def run(sample: str, mode: str) -> None:
    P = panel(sample, mode)
    one = pd.Series(1.0, index=P.index)
    sig, old, more = signals(P, one)
    out = {"갈래": {a: one_arm(P, a, sig, old, more["조건"], one, False) for a in ARMS}, "관계": relation(P, sig, old, more["조건"], one)}
    out["자료 있는 비율(앞, 최근)"] = {k: [round(float(P[k][t].notna().mean()), 3) for t in (P.date < m.SPLIT, P.date >= m.SPLIT)] for k in ("vwap", "jump", "priv", "ind_flow", "revg")}
    if (sample, mode) == ("P1", "in"):
        w = one.where(~P.dead, f.DEAD_W)
        s3, o3, m3 = signals(P, w)
        out["W31"] = {a: one_arm(P, a, s3, o3, m3["조건"], w, True) for a in ARMS}
        P.to_pickle(vd.PARTS / "last3_P1_in.pkl")
    (vd.PARTS / f"last3_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for a, d in {**{f"갈래 {k}": v for k, v in out["갈래"].items()}, "관계": out["관계"], "자료": out["자료 있는 비율(앞, 최근)"], "W31": out.get("W31", {})}.items():
        print("==", a)
        for k, r in d.items():
            print("  ", k, r)


# ── 등록한 읽는 규칙 ───────────────────────────────────────────────────
def verdict(a: str, res: dict) -> dict:
    sign, ok = ARMS[a][0], lambda v: v["판정"] == "검증됨"
    p1 = res["P1_in"]["갈래"][a]
    main = p1["주"]
    need = {"P2": ok(res["P2_in"]["갈래"][a]["주"]), "W31": ok(res["P1_in"]["W31"][a]["주"])}
    if not ok(main):
        grade = main["판정"]
    elif main["q"] is None or max(main["q"], main["q200"]) > 0.10:
        grade = "약함(고른 칸 수 반영)"
    else:
        grade = "검증됨(선택 뒤 재확인)" if all(need.values()) else "불안정"
    n = [sign * v - (f.COST if sign > 0 else 0) for v in p1["겹치지 않게 앞/최근 · 기대 방향인 시작 주"][0]]
    use = {"바스켓": ok(p1["바스켓 안"]), "아는 갈래 밖": ok(p1["기존 규칙에 안 걸린 종목 안"]), "구간": p1["구간"]["통과"], "안 겹치게": n[0] > 0 and n[1] >= 0.5}
    if sign > 0:
        use["KODEX 200 이김"] = all(v > 0 for v in p1["절대 수익"]["비용 0.3 뺀 신호 − KODEX 200"])
    return {"등급": grade, "등급 조건": need, "화면 조건": use, "화면에 넣을 근거": "없음" if not grade.startswith("검증됨") else "있음" if all(use.values()) else "참고만"}


def report() -> None:
    res, rows = {k: json.loads((vd.PARTS / f"last3_{k}.json").read_text(encoding="utf-8")) for k in KEYS}, []
    for key, r in res.items():
        for part in ("갈래", "W31"):
            cells = r.get(part, {})
            for a, q in zip(ARMS, bh([cells[a]["주"]["p"] for a in ARMS]) if cells else []):
                cells[a]["주"]["q"] = q
            if part == "갈래":
                for a, q in zip(ARMS, bh([cells[a]["주"]["p20000"] for a in ARMS] + [1.0] * (CELLS_SEEN - len(ARMS)))):
                    cells[a]["주"]["q200"] = q
            for a, v in cells.items():
                flat = {**v, **{f"{k} {j}": x for k in ("하나씩 뺌: 밖", "조건 하나씩 뺀 값") for j, x in v.get(k, {}).items()}}
                rows += [{"갈래": a, "칸": c, "표본": key if part == "갈래" else "W31", **x} for c, x in flat.items() if isinstance(x, dict) and "판정" in x]
        rows += [{"갈래": "관계", "칸": c, "표본": key, **x} for c, x in r["관계"].items() if isinstance(x, dict) and "판정" in x]
    V, rel = {a: verdict(a, res) for a in ARMS}, res["P1_in"]["관계"]
    out = {a: rel[f"{a} · {b} 밖"]["판정"] == "검증됨" for a, b in (("카", "타"), ("타", "카"))}
    if V["카"]["화면에 넣을 근거"] == V["타"]["화면에 넣을 근거"] == "있음":
        for a in out:
            if not out[a]:
                V[a]["화면에 넣을 근거"] = "참고만(다른 하나와 같은 정보)"
    res["판정"] = {**V, "서로 밖에서 검증됨": out, "묶는 편이 나음": rel["묶음 − 셋 평균"]["판정"] == "검증됨"}
    d = pd.DataFrame(rows).rename(columns={"달 수": "주 수"}).sort_values(["갈래", "칸"], kind="stable")
    d[["갈래", "칸", "표본", "R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "q", "q200", "한 주 종목", "주 수"]].to_csv(results_dir() / "hub_last3_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "hub_last3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d[d["칸"].isin(["주", "바스켓 안", "기존 규칙에 안 걸린 종목 안"])][["갈래", "칸", "표본", "R 앞", "R 최근", "최근 CI", "판정", "p", "q", "q200", "한 주 종목", "주 수"]].to_string(index=False))
    for a, v in res["판정"].items():
        print(a, v)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
