"""9.361 허브 2차 탐색의 다섯 갈래 재확인 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_hub_five.py P0            # 표본 P0 · P1 · P2, in = 정리매매 포함 · ex = 제외
  python research/validate_hub_five.py P1 in
  python research/validate_hub_five.py report        # → results/hub_five.json · hub_five_cells.csv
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
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_delisted_flow import jcell
from validate_flow_scan import codes as flow_codes
from validate_flow_scan2 import CTRL, basket_codes, fm_series
from validate_hub_themes2 import bh
from validate_industry_action import sectors

HS, DEAD_W, LEAST = (20, 60), 0.31, 5
# 갈래: (방향 +1 사기 · −1 피하기, 장세, 기간, ((측정, 쪽), (측정, 쪽)))
ARMS = {"가": (1, None, 60, (("adv", "하"), ("mom", "상"))),
        "나": (1, "하락장", 60, (("far", "하"), ("inst", "하"))),
        "다": (-1, "하락장", 20, (("night", "상"), ("ind", "하"))),
        "라": (-1, "상승장", 60, (("ma120", "하"), ("dry", "하"))),
        "마": (-1, "상승장", 20, (("spot", "하"), ("sue", "하")))}
RANKS = ("adv", "mom", "far", "inst", "night", "ind", "ma120", "dry", "spot", "sue", "r20p")
COST = 0.3


# ── 패널 ──────────────────────────────────────────────────────────
def flows(code: str, dead: bool) -> pd.DataFrame | None:
    p = (vd.DEL if dead else vd.DATA) / "_investor_detail" / f"{code}.csv"
    if not p.exists() or p.stat().st_size < 50:
        return None
    q = pd.read_csv(p, usecols=["date", "개인", "기관합계"], dtype={"date": str})
    q.index = pd.to_datetime(q.date)
    return q[~q.index.duplicated()].drop(columns="date").astype(float).reindex(vd.CAL) * 1e6


def stock_rows(S: vd.Src, code: str, days: pd.DatetimeIndex) -> pd.DataFrame | None:
    b = S.bars(60)(LONG_HISTORY, code)
    if b is None:
        return None
    dead = code in S.dead
    b = m.clean(b[~b.index.duplicated()])
    x = (b[b.index <= S.last[code]] if dead else b).reindex(vd.CAL)
    c, n = x.close, len(vd.CAL)
    traded, held = c.notna(), c.ffill()
    end = c.bfill().ffill().to_numpy(float)                      # 청산: 멈춘 날은 재개 뒤 첫 종가, 폐지 뒤는 마지막 종가
    val, vol = c * x.volume, x.volume
    r20 = lambda s: s.rolling(20, min_periods=15)
    span = (x.high - x.low).where(x.high > x.low)
    d = pd.DataFrame({"adv": r20(val).mean(), "mom": held.shift(20) / held.shift(250) - 1, "far": held / x.high.rolling(250, min_periods=200).max() - 1,
                      "night": r20(x.open / held.shift(1) - 1).sum(), "ma60": held / held.rolling(60).mean() - 1, "ma120": held / held.rolling(120).mean() - 1,
                      "dry": vol.rolling(5, min_periods=3).mean() / vol.rolling(60, min_periods=40).mean(), "spot": r20((c - x.low) / span).mean(),
                      "rs": sum(w * (held / held.shift(k) - 1) for w, k in ((0.4, 63), (0.2, 126), (0.2, 189), (0.2, 252))),
                      "r5p": held / held.shift(5) - 1, "r20p": held / held.shift(20) - 1, "r60p": held / held.shift(60) - 1,
                      "vol20": held.pct_change().rolling(20).std()}, index=vd.CAL)
    q = flows(code, dead)
    for k, name in (("inst", "기관합계"), ("ind", "개인")):
        d[k] = np.nan if q is None else r20(q[name]).sum() / r20(val.where(q[name].notna())).sum()
    o = x.open.to_numpy(float)
    for H in HS:
        r = np.full(n, np.nan)
        r[:n - H] = (end[H:] / np.r_[o[1:], np.nan][:n - H] - 1) * 100
        d[f"ret{H}"] = r
    ok = traded & traded.shift(-1, fill_value=False) & (d.adv >= 5e8)
    if dead and S.sample == "P2":
        ok &= S.ok[code].reindex(vd.CAL).fillna(False).astype(bool)
    d = d[ok & vd.CAL.isin(days)]
    return d.assign(code=code, dead=dead).rename_axis("date").reset_index() if len(d) else None


def add_sue(P: pd.DataFrame, S: vd.Src) -> pd.DataFrame:
    t = pd.concat([vd.surprise(vd.DATA)] + ([vd.surprise(vd.DEL)] if S.sample != "P0" else [])).rename(columns={"stock_code": "code"})
    t = t.drop_duplicates(["code", "ann"], keep="last").sort_values("ann")
    P = pd.merge_asof(P.sort_values("date"), t, left_on="date", right_on="ann", by="code")
    lo = pd.Series(vd.CAL[np.maximum(vd.CAL.searchsorted(P.date) - 63, 0)], index=P.index)
    P["sue"] = P.sue.where(P.ann > lo)
    return P.sort_values(["code", "date"]).reset_index(drop=True)


def combo_low(S: vd.Src) -> pd.DataFrame:
    """9.355 W_C 하위 1/5(월말) — combo_cells 가 만든 점수를 받아 쓴다. 다음 월말 전까지 유효."""
    M, got, keep = pd.read_pickle(vd.PARTS / f"month_{S.sample}_{S.mode}.pkl"), [], vd.avoid_bottom
    vd.avoid_bottom = lambda s, P, H: (got.append(s), keep(s, P, H))[1]
    try:
        vd.combo_cells(M)
    finally:
        vd.avoid_bottom = keep
    d = pd.DataFrame({"mdate": M.date, "code": M.code.astype(str), "s": got[0]}).dropna()     # 첫 호출 = W_C
    d["low355"] = d.groupby("mdate").s.rank(pct=True) <= 0.2
    return d.drop(columns="s").sort_values("mdate")


def panel(S: vd.Src) -> pd.DataFrame:
    w = pd.Series(vd.CAL, index=vd.CAL).groupby(vd.CAL.to_period("W")).max()
    days = pd.DatetimeIndex(w[w >= m.START])
    P = pd.concat([d for d in (stock_rows(S, c, days) for c in S.codes(sorted(set(validation_codes()) | set(flow_codes())))) if d is not None], ignore_index=True)
    P = add_sue(P, S)
    P["reg"] = P.date.map(regime())
    parts = [P.groupby("date")[k].rank(pct=True) for k in ("ma60", "ma120", "far", "rs")]
    P["trend"] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
    P = pd.merge_asof(P.sort_values("date"), combo_low(S), left_on="date", right_on="mdate", by="code", tolerance=pd.Timedelta(days=40))
    P = P.sort_values(["code", "date"]).reset_index(drop=True)
    P["low355"] = P.low355.eq(True)
    P["ladv"] = np.log(P.adv)
    for k in CTRL:
        P[f"q_{k}"] = P.groupby("date")[k].rank(pct=True) - 0.5
    for H in HS:
        P[f"x{H}"] = P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")
    sec, info, bsk = sectors(), S.info.set_index("code").mket_id_cd, basket_codes()
    P["ind_flow"] = P.pop("ind")                                # fm_series 는 ind 를 업종 · 시장 묶음으로 읽는다
    P["ind"] = P.code.map(lambda c: ("kospi" if info[c] == "STK" else "kosdaq") if c in S.dead else sec.get(c, "기타:").split(":")[0])
    P["basket"] = P.code.isin(bsk)
    return P


# ── 신호와 값 ────────────────────────────────────────────────────────
def wrank(P: pd.DataFrame, k: str, w: pd.Series) -> pd.Series:
    """무게를 준 순위(동점은 가운데). 무게가 모두 1이면 pandas rank(pct=True) 와 같다."""
    d = pd.DataFrame({"date": P.date, "v": P[k], "w": w}).dropna()
    g = d.groupby(["date", "v"]).w.agg(["sum", "size"])
    cum, tot = g["sum"].groupby(level=0).cumsum(), g["sum"].groupby(level=0).transform("sum")
    r = ((cum - g["sum"] + g["sum"] * (g["size"] + 1) / (2 * g["size"])) / tot).rename("r")
    return d.join(r, on=["date", "v"]).r.reindex(P.index)


def signals(P: pd.DataFrame, w: pd.Series) -> tuple[dict, dict]:
    R = {k: wrank(P, "ind_flow" if k == "ind" else k, w) for k in RANKS}
    side = lambda k, s: (R[k] <= 1 / 3) if s == "하" else (R[k] > 2 / 3)
    sig = {a: side(*c[0]) & side(*c[1]) for a, (_, _, _, c) in ARMS.items()}
    weak, up = P.trend <= 0.20, P.reg == "상승장"
    old = {"상승장 약세": weak & up, "9.360 −50%": (P.far <= -0.5) & up, "9.355 하위 1/5": P.low355, "9.332": (R["r20p"] > 2 / 3) & (R["ind"] > 2 / 3), "약세(장세 무관)": weak}
    return sig, old


def gap(P: pd.DataFrame, on: pd.Series, base: pd.Series, H: int, w: pd.Series) -> pd.Series:
    y = P[f"ret{H}"]
    base = base & y.notna()
    on = on & base
    mean = lambda f: (y * w)[f].groupby(P.date[f]).sum() / w[f].groupby(P.date[f]).sum()
    a = mean(on)
    return (a[on[on].groupby(P.date[on]).size() >= LEAST] - mean(base)).dropna()


def mm(z: pd.Series) -> list:
    return [round(float(z[z.index < m.SPLIT].mean()), 2), round(float(z[z.index >= m.SPLIT].mean()), 2)]


def J(z: pd.Series, sign: int, cost: float = COST) -> dict:
    if (z.index >= m.SPLIT).sum() < 30:
        return {"앞/최근": mm(z) if len(z) else None, "달 수": len(z), "최근 주": int((z.index >= m.SPLIT).sum()), "판정": "판단 불가(표본 부족)", "p": None}
    r = jcell(z - (cost if sign > 0 else 0), 63, sign)
    return {k: r[k] for k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "판정", "p", "달 수")}


def episodes(z: pd.Series, sign: int, rg: str = "하락장") -> dict:
    """하락장 구간 — 하락장 주 사이가 28일 넘게 비면 새 구간(장세 달력으로 나눔)."""
    reg = regime()
    d = pd.Series(vd.CAL, index=vd.CAL).groupby(vd.CAL.to_period("W")).max()
    d = pd.DatetimeIndex([t for t in d if t >= m.START and reg[t] == rg])
    e = pd.Series((pd.Series(d).diff().dt.days > 28).cumsum().to_numpy(), index=d)
    g = z.groupby(e.reindex(z.index).to_numpy())
    t = pd.DataFrame({"start": [str(e[e == i].index[0].date()) for i, _ in g], "mean": g.mean().round(2).to_numpy(), "n": g.size().to_numpy()})
    early, late = t["mean"][t.start < str(m.SPLIT.date())], t["mean"][t.start >= str(m.SPLIT.date())]
    loo = [round(float(late.drop(i).mean()), 2) for i in late.index]
    return {"구간(시작, 평균, 주)": t.values.tolist(), "구간 균등 앞/최근": [round(float(early.mean()), 2), round(float(late.mean()), 2)], "최근 하나씩 뺀 평균": loo,
            "통과": bool(sign * early.mean() > 0 and all(sign * v > 0 for v in loo))}


def absolute(P: pd.DataFrame, on: pd.Series, z: pd.Series, H: int) -> dict:
    kx = load_bars(LONG_HISTORY, "069500").reindex(vd.CAL)
    kr = ((kx.close.shift(-H) / kx.open.shift(-1) - 1) * 100).reindex(z.index)
    Q = P[on & P.date.isin(z.index)].dropna(subset=[f"ret{H}"])
    a = Q.groupby("date")[f"ret{H}"].mean()
    e, y = Q.date < m.SPLIT, Q[f"ret{H}"]
    return {"신호(비용 전)": mm(a), "KODEX 200": mm(kr), "비용 0.3 뺀 신호 − KODEX 200": mm(a - COST - kr), "종목 중앙값": [round(float(y[f].median()), 2) for f in (e, ~e)],
            "오른 종목 비율": [round(float((y[f] > 0).mean()), 3) for f in (e, ~e)], "신호 중 폐지 비율": [round(float(Q.dead[f].mean()), 3) for f in (e, ~e)]}


def arm(P: pd.DataFrame, a: str, sig: dict, old: dict, w: pd.Series, main_only: bool = False, spec: tuple | None = None, hit: pd.Series | None = None) -> dict:
    sign, rg, H, _ = spec or ARMS[a]
    base = pd.Series(True, index=P.index) if rg is None else P.reg == rg
    on = sig[a] & base
    z = gap(P, on, base, H, w)
    size = lambda f, z: round(float(f[P.date.isin(z.index)].sum() / max(len(z), 1)), 1)
    out = {"주": {**J(z, sign), "한 주 종목": size(on, z)}}
    zb = gap(P, on & P.basket, base & P.basket, H, w)
    out["바스켓 안"] = {**J(zb, sign), "한 주 종목": size(on & P.basket, zb)}
    if main_only:
        return out
    if hit is None:
        hit = (old["상승장 약세"] | old["9.360 −50%"] | old["9.355 하위 1/5"]) if sign < 0 else old["9.332"]
    zn = gap(P, on & ~hit, base & ~hit, H, w)
    out["기존 규칙에 안 걸린 종목 안"] = {**J(zn, sign), "한 주 종목": size(on & ~hit, zn)}
    nw = ~old["약세(장세 무관)"] & P.trend.notna()
    out["약세 아닌 종목 안"] = J(gap(P, on & nw, base & nw, H, w), sign)
    out["바스켓 · 기존 규칙 밖(서술)"] = J(gap(P, on & ~hit & P.basket, base & ~hit & P.basket, H, w), sign)
    out["겹침: 신호 중 비율 · 대상 중 비율"] = {k: [round(float(v[on].mean()), 3), round(float(v[base].mean()), 3)] for k, v in old.items()}
    out["폐지 종목 뺌"] = J(gap(P, on & ~P.dead, base & ~P.dead, H, w), sign)
    out["통제 후 계수"] = J(fm_series(P, base, on.astype(float), H, True), sign, 0)
    step = {20: 4, 60: 12}[H]
    k = pd.Series(vd.CAL.searchsorted(z.index) // 5, index=z.index)
    s = [mm(z[k % step == i]) for i in range(step)]
    out["겹치지 않게 앞/최근 · 기대 방향인 시작 주"] = [np.nanmean(s, axis=0).round(2).tolist(), [int(sum(sign * v[j] > 0 for v in s)) for j in (0, 1)], step]
    y = z.groupby(z.index.year).agg(["mean", "size"])
    out["해마다(비용 전, 주)"] = {int(i): [round(float(r["mean"]), 2), int(r["size"])] for i, r in y.iterrows()}
    out["절대 수익"] = absolute(P, on, z, H)
    if rg == "하락장":
        out["하락장 구간"] = episodes(z - (COST if sign > 0 else 0), sign)
    if a == "가":
        for c in (0.6, 1.0):
            out[f"비용 {c}"] = J(z, sign, c)
    return out


def run(sample: str, mode: str) -> None:
    P = panel(vd.Src(sample, mode))
    P.to_pickle(vd.PARTS / f"five_{sample}_{mode}.pkl")
    one = pd.Series(1.0, index=P.index)
    sig, old = signals(P, one)
    out = {"행 · 주 · 폐지 행": [len(P), int(P.date.nunique()), int(P.dead.sum())], "갈래": {a: arm(P, a, sig, old, one) for a in ARMS}}
    if (sample, mode) == ("P1", "in"):
        w = one.where(~P.dead, DEAD_W)
        s3, o3 = signals(P, w)
        out["W31"] = {a: arm(P, a, s3, o3, w, True) for a in ARMS}
    (vd.PARTS / f"five_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out["행 · 주 · 폐지 행"])
    for part in ("갈래", "W31"):
        for a, v in out.get(part, {}).items():
            print("==", part, a)
            for k, r in v.items():
                print("  ", k, r)


# ── 등록한 읽는 규칙 ───────────────────────────────────────────────────
def verdict(a: str, r: dict) -> dict:
    sign, rg, _, _ = ARMS[a]
    ok = lambda v: v["판정"] == "검증됨"
    p1 = r["P1_in"]["갈래"][a]
    main, q = p1["주"], p1["주"]["q"]
    need = {"P2": ok(r["P2_in"]["갈래"][a]["주"]), **({"W31": ok(r["P1_in"]["W31"][a]["주"])} if sign < 0 else {})}
    grade = main["판정"] if not (ok(main) and q is not None and q <= 0.10) else "검증됨(선택 뒤 재확인)" if all(need.values()) else "불안정"
    if ok(main) and (q is None or q > 0.10):
        grade = "약함(q > 0.10)"
    use = {"바스켓": ok(p1["바스켓 안"]), "기존 규칙 밖": ok(p1["기존 규칙에 안 걸린 종목 안"])}
    if rg == "하락장":
        use["구간"] = p1["하락장 구간"]["통과"]
    if sign > 0:
        use["KODEX 200 이김"] = all(v > 0 for v in p1["절대 수익"]["비용 0.3 뺀 신호 − KODEX 200"])
    if a == "가":
        use["비용 0.6"] = ok(p1["비용 0.6"])
    return {"등급": grade, "등급 조건": need, "화면 조건": use, "화면에 넣을 근거": "없음" if not grade.startswith("검증됨") else "있음" if all(use.values()) else "참고만"}


def report() -> None:
    keys = ("P0_in", "P1_in", "P1_ex", "P2_in", "P2_ex")
    res = {k: json.loads((vd.PARTS / f"five_{k}.json").read_text(encoding="utf-8")) for k in keys}
    rows = []
    for key, r in res.items():
        for part in ("갈래", "W31"):
            cells = r.get(part, {})
            for v, q in zip(cells.values(), bh([v["주"]["p"] for v in cells.values()])):
                v["주"]["q"] = q
            for a, v in cells.items():
                for c, x in v.items():
                    if isinstance(x, dict) and "판정" in x:
                        rows.append({"갈래": a, "칸": c, "표본": key if part == "갈래" else "W31", **{k: x.get(k) for k in ("R 앞", "R 최근", "최근 CI", "판정", "p", "q", "한 주 종목", "달 수")}})
    res["판정"] = {a: verdict(a, res) for a in ARMS}
    d = pd.DataFrame(rows).rename(columns={"달 수": "주 수"}).sort_values(["갈래", "칸"], kind="stable")
    d.to_csv(results_dir() / "hub_five_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "hub_five.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d.to_string(index=False))
    for a, v in res["판정"].items():
        print(a, v)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
