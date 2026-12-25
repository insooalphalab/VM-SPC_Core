"""9.363 하락장 "이익 실현 고려"(9.81 추세 강도 상위) 재검증 — 상장폐지 종목 포함 · 화면 정의 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_profit_take.py P0         # 표본 P0 · P1 · P2, in · ex — validate_hub_five.py(9.361)가 만든 패널을 씀
  python research/validate_profit_take.py P1 in
  python research/validate_profit_take.py report     # → results/profit_take.json · profit_take_cells.csv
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
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_holding_factors import boot, sample_days
from validate_hub_themes2 import bh
from valuation import _asof, stock_fundamentals

HS, TOP, PBR_TOP = (20, 60), 0.80, 0.80
KEYS = ("P0_in", "P1_in", "P1_ex", "P2_in", "P2_ex")
CELLS = ("1 원 정의 상위 − 하위 20일", "2 신호 − 대상 20일", "3 신호 − 대상 60일", "4 바스켓 안 20일", "5 바스켓 안 60일", "6 다 제외 20일", "7 다 제외 60일", "8 PBR 상단 − 나머지 20일")


# ── 가. 원 정의(9.80 패널 방식) ─────────────────────────────────────────
def old_rows(S: vd.Src, code: str, days: pd.DatetimeIndex) -> pd.DataFrame | None:
    b = S.bars(300)(LONG_HISTORY, code)
    if b is None or len(b) < 300:
        return None
    b = b[(b[vd.OHLC] > 0).all(axis=1)]
    c, h = b.close, b.high
    d = pd.DataFrame({"ma60": c / c.rolling(60).mean() - 1, "ma120": c / c.rolling(120).mean() - 1, "hi52": c / h.rolling(252).max() - 1,
                      "rs": sum(w * (c / c.shift(k) - 1) for w, k in ((0.4, 63), (0.2, 126), (0.2, 189), (0.2, 252))),
                      **{f"fwd{H}": (c.shift(-H) / c - 1) * 100 for H in HS}}, index=b.index)
    d = d[d.index.isin(days)]
    if code in S.dead:
        d = d[[S.allowed(code, t) for t in d.index]]
    return d.assign(code=code, dead=code in S.dead).rename_axis("date").reset_index() if len(d) else None


def old_panel(S: vd.Src) -> pd.DataFrame:
    P = pd.concat([d for d in (old_rows(S, c, sample_days()) for c in S.codes(validation_codes())) if d is not None], ignore_index=True)
    return P[P.date.map(regime()) == "하락장"].reset_index(drop=True)


def trend(P: pd.DataFrame, w: pd.Series, hi: str) -> pd.Series:
    return pd.concat([f.wrank(P, k, w) for k in ("ma60", "ma120", hi, "rs")], axis=1).mean(axis=1, skipna=False)


def legs(P: pd.DataFrame, H: int, w: pd.Series) -> pd.DataFrame:
    """그날 상위 20% · 하위 20% · 전체 · 백분위 평균 ≥ 0.80 의 이후 수익(%)."""
    d = P.assign(t=trend(P, w, "hi52"), w=w).dropna(subset=["t", f"fwd{H}"])
    d = d[d.groupby("date").t.transform("size") >= 100]
    q = f.wrank(d, "t", d.w)
    avg = lambda on: (d[f"fwd{H}"] * d.w)[on].groupby(d.date[on]).sum() / d.w[on].groupby(d.date[on]).sum()
    return pd.DataFrame({"상위": avg(q > 0.8), "하위": avg(q <= 0.2), "전체": avg(q > 0), "0.80 이상": avg(d.t >= TOP)})


def old_verdict(s: pd.Series) -> dict:
    """9.81 원 판정(소수 비율 단위의 boot 를 % 로)."""
    rng = np.random.default_rng(0)
    e, r = (boot(x, rng) for x in (s[s.index < m.SPLIT], s[s.index >= m.SPLIT]))
    out = {"앞 [CI]": [round(v, 2) for v in e], "최근 [CI]": [round(v, 2) for v in r]}
    same, ex = np.sign(e[0]) == np.sign(r[0]), lambda c: c[1] > 0 or c[2] < 0
    out["원 판정"] = "유지" if same and ex(e) and ex(r) and min(abs(e[0]), abs(r[0])) >= 1 else "참고(약함)" if same else "판단 없음"
    return out


def original(S: vd.Src) -> dict:
    P = old_panel(S)
    one, out = pd.Series(1.0, index=P.index), {}
    for nm, w in {"": one, **({" W31": one.where(~P.dead, f.DEAD_W)} if (S.sample, S.mode) == ("P1", "in") else {})}.items():
        for H in HS:
            g = legs(P, H, w)
            s = g["상위"] - g["하위"]
            out[f"상위 − 하위 {H}일{nm}"] = {**f.J(s.dropna(), -1), **old_verdict(s.dropna())}
            out[f"다리 {H}일{nm}"] = {k: f.mm(g[k].dropna()) for k in g}
            out[f"상위 − 전체 {H}일{nm}"], out[f"0.80 이상 − 전체 {H}일{nm}"] = f.J((g["상위"] - g["전체"]).dropna(), -1), f.J((g["0.80 이상"] - g["전체"]).dropna(), -1)
    t = trend(P, one, "hi52")
    q = t.groupby(P.date).rank(pct=True)
    out["폐지 비율 상위 · 하위 · 전체(앞, 최근)"] = [[round(float(P.dead[on & e].mean()), 3) for e in (P.date < m.SPLIT, P.date >= m.SPLIT)] for on in (q > 0.8, q <= 0.2, q > 0)]
    if P.dead.any():                                            # 순위는 폐지 포함으로 매기고 평균에서만 폐지 종목을 뺌
        d = P.assign(t=t, q=q).dropna(subset=["t", "fwd20"])
        a = lambda on: d.fwd20[on].groupby(d.date[on]).mean()
        out["폐지 종목을 평균에서만 뺀 다리 20일"] = {"상위": f.mm(a((d.q > 0.8) & ~d.dead)), "하위": f.mm(a((d.q <= 0.2) & ~d.dead)), "전체": f.mm(a(~d.dead))}
    return out


# ── 나. 화면 정의(9.361 공통 정의) ───────────────────────────────────────
def pbr_pct(S: vd.Src, P: pd.DataFrame) -> pd.Series:
    """그날 PBR 의 자기 직전 1,251거래일 백분위(9.129 = 화면 pbr_band). 자료 없으면 NaN."""
    out = pd.Series(np.nan, index=P.index)
    fin = [pd.read_csv(r / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str}) for r in ([vd.DATA] + ([vd.DEL] if S.dead else []))]
    funda = [stock_fundamentals(x) for x in fin]
    for code, g in P[(P.reg == "하락장") & (P.trend >= 0.75)].groupby("code"):
        fd = (funda[1] if code in S.dead else funda[0]).get(code, {})
        if "eq" not in fd:
            continue
        b = S.bars(60)(LONG_HISTORY, code)
        eq = _asof(fd["eq"], "equity", b.index)
        s = (b.close / eq.where(eq > 0)).to_numpy(float)
        for i, p in zip(g.index, b.index.get_indexer(pd.DatetimeIndex(g.date))):
            x = s[max(0, p - 1250):p + 1]
            x = x[np.isfinite(x)]
            if len(x) >= 250 and np.isfinite(s[p]):
                out[i] = float((x <= x[-1]).mean())
    return out


def pbr_split(P: pd.DataFrame, on: pd.Series, base: pd.Series, H: int, w: pd.Series) -> dict:
    keep, f.LEAST = f.LEAST, 3
    try:
        z = {k: f.gap(P, on & c, base, H, w) for k, c in (("상단", P.pbr >= PBR_TOP), ("나머지", P.pbr < PBR_TOP), ("모름", P.pbr.isna()))}
    finally:
        f.LEAST = keep
    d = (z["상단"] - z["나머지"]).dropna()
    out = {f"{k} − 대상": f.J(v, -1) for k, v in z.items()}
    out["상단 − 나머지"] = {**f.J(d, -1), "기대 방향(+)": f.J(d, 1, 0)}
    out["신호 중 비율 상단 · 나머지 · 모름"] = [round(float(c[on].mean()), 3) for c in (P.pbr >= PBR_TOP, P.pbr < PBR_TOP, P.pbr.isna())]
    return out


def absolute(P: pd.DataFrame, on: pd.Series, base: pd.Series, H: int) -> dict:
    z = f.gap(P, on, base, H, pd.Series(1.0, index=P.index))
    return {**f.absolute(P, on, z, H), "대상 평균": f.mm(P[base & P.date.isin(z.index)].groupby("date")[f"ret{H}"].mean())}


def screen(P: pd.DataFrame, w: pd.Series, full: bool) -> dict:
    t = trend(P, w, "far")
    da = (f.wrank(P, "night", w) > 2 / 3) & (f.wrank(P, "ind_flow", w) <= 1 / 3)
    sig, base, out = {"신호": t >= TOP}, P.reg == "하락장", {}
    old = {"9.355 하위 1/5": P.low355, "9.361 다": da, "약세(장세 무관)": t <= 0.20}
    for H in HS:
        r = f.arm(P, "신호", sig, old, w, not full, (-1, "하락장", H, None), da)
        on, bk = sig["신호"] & base, base & P.basket
        if full:
            r["다 제외"] = r.pop("기존 규칙에 안 걸린 종목 안")
            r["바스켓 · 다 제외(서술)"] = r.pop("바스켓 · 기존 규칙 밖(서술)")
            r["바스켓 안 구간"] = f.episodes(f.gap(P, on & P.basket, bk, H, w), -1)
            r["바스켓 절대 수익"] = absolute(P, on & P.basket, bk, H)
            r["절대 수익"] = absolute(P, on, base, H)
            r["PBR"], r["PBR 바스켓"] = pbr_split(P, on, base, H, w), pbr_split(P, on & P.basket, bk, H, w)
        out[f"{H}일"] = r
    return out


def run(sample: str, mode: str) -> None:
    S = vd.Src(sample, mode)
    out = {"원 정의": original(S)}
    P = pd.read_pickle(vd.PARTS / f"five_{sample}_{mode}.pkl")
    P["pbr"] = pbr_pct(S, P)
    one = pd.Series(1.0, index=P.index)
    out["화면 정의"] = screen(P, one, True)
    if (sample, mode) == ("P1", "in"):
        out["화면 정의 W31"] = screen(P, one.where(~P.dead, f.DEAD_W), False)
    (vd.PARTS / f"take_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for part, d in out.items():
        for a, v in d.items():
            print("==", part, a)
            for k, r in (v.items() if isinstance(v, dict) else [("", v)]):
                print("  ", k, r)


def family(r: dict) -> list:
    """BH 가족 8칸(등록 표 순서)."""
    a, b = r["화면 정의"]["20일"], r["화면 정의"]["60일"]
    return [r["원 정의"]["상위 − 하위 20일"], a["주"], b["주"], a["바스켓 안"], b["바스켓 안"], a["다 제외"], b["다 제외"], a["PBR"]["상단 − 나머지"]["기대 방향(+)"]]


def advice(res: dict) -> dict:
    ok = lambda v: v["판정"] == "검증됨"
    p1, c2 = res["P1_in"], family(res["P1_in"])[1]
    w31 = res["P1_in"]["화면 정의 W31"]["20일"]["주"]
    grade = c2["판정"] if not ok(c2) else "검증됨" if c2["q"] <= 0.10 and ok(family(res["P2_in"])[1]) and ok(w31) else "불안정"
    a = p1["화면 정의"]["20일"]["절대 수익"]
    word = all(v < 0 for v in a["신호(비용 전)"] + a["종목 중앙값"])
    if c2["판정"] == "아님" and family(res["P0_in"])[1]["판정"] == "아님":
        r = "뺌"
    elif grade != "검증됨" or not ok(family(p1)[3]):
        r = "참고로 낮춤"
    else:
        r = "검증됨 유지" if word else "문구만 바꿈"
    return {"칸 2 등급": grade, "이익 실현 문구 조건": word, "권고": r}


def report() -> None:
    res, rows = {k: json.loads((vd.PARTS / f"take_{k}.json").read_text(encoding="utf-8")) for k in KEYS}, []
    for key, r in res.items():
        cells = family(r)
        for n, v, q in zip(CELLS, cells, bh([v["p"] for v in cells])):
            v["q"] = q
            rows.append({"칸": n, "표본": key, **{k: v.get(k) for k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "q", "한 주 종목")}, "주 수": v.get("달 수")})
    for H in HS:
        for n, c in (("신호 − 대상", "주"), ("바스켓 안", "바스켓 안")):
            v = res["P1_in"]["화면 정의 W31"][f"{H}일"][c]
            rows.append({"칸": f"{n} {H}일", "표본": "W31", **{k: v.get(k) for k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "한 주 종목")}})
    res["권고"] = advice(res)
    d = pd.DataFrame(rows).sort_values("칸", kind="stable")
    d.to_csv(results_dir() / "profit_take_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "profit_take.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d.to_string(index=False))
    print(res["권고"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
