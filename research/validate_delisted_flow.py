"""9.359 생존 편향 2 — 연기금 연속 매수 · 개인 누적(9.321 · 9.322 · 9.326 · 9.332)을 상장폐지 종목을 넣어 다시 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_delisted_flow.py P0        # 점검(업종 통제 = 원 정의도 같이 계산)
  python research/validate_delisted_flow.py P1 in     # in = 정리매매 포함 · ex = 제외, P2 = 크기 맞춤
  python research/validate_delisted_flow.py report    # → results/delisted_flow.json · delisted_flow_cells.csv

월 패널은 validate_delisted.py(9.358)가 만든 results/delisted_parts/month_*.pkl 을 쓰고, 통제 변수와 250일 수익만 더한다.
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
from rejudge_top_rules import judge
from v2_config import LONG_HISTORY, results_dir
from validate_flow_scan import boot_p
from validate_flow_scan2 import CTRL, fm_series, raw_series
from validate_hub_themes2 import bh
from validate_industry_action import sectors
from validate_ma_scan import stage2_series

KEYS = ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근", "판정")


def extra(S: vd.Src, code: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """vd.one_stock 과 같은 거래일 축에서 통제 변수(9.321)와 250일 수익(9.326)."""
    dead = code in S.dead
    full = m.clean(S.bars(300)(LONG_HISTORY, code))
    pg = pd.read_csv((vd.DEL if dead else vd.DATA) / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
    pg.index = pd.to_datetime(pg.date)
    x = full[["open", "close"]].join(pg.loc[~pg.index.duplicated(), ["value"]], how="left" if dead else "inner")
    if dead:
        x = x[x.value.notna() | (x.index > S.last[code])]
    x = x[~x.index.duplicated()]
    c, n = x.close.astype(float), len(x)
    r = np.full(n, np.nan)
    if n > 250:
        r[:n - 250] = (c.to_numpy()[250:] / x.open.to_numpy(float)[1:n - 249] - 1) * 100
    d = pd.DataFrame({"r5p": c / c.shift(5) - 1, "r60p": c / c.shift(60) - 1, "vol20": c.pct_change().rolling(20).std(), "ret250": r}, index=x.index)
    return d.reindex(dates).reset_index(drop=True)


def panel(S: vd.Src) -> pd.DataFrame:
    P = pd.read_pickle(vd.PARTS / f"month_{S.sample}_{S.mode}.pkl").reset_index(drop=True)
    parts = []
    for code, g in P.groupby("code"):
        d = extra(S, code, pd.DatetimeIndex(g.date))
        d.index = g.index
        parts.append(d)
    P = P.join(pd.concat(parts))
    P["ladv"] = np.log(P.adv.where(P.adv > 0))
    P["x250"] = P.ret250 - P.groupby("date").ret250.transform("mean")
    for k in CTRL:
        P[f"q_{k}"] = P.groupby("date")[k].rank(pct=True) - 0.5
    sec, info = sectors(), S.info.set_index("code").mket_id_cd
    P["sector"] = P.code.map(lambda c: sec.get(c, "기타:0000"))
    P["market"] = P.code.map(lambda c: ("kospi" if info[c] == "STK" else "kosdaq") if c in S.dead else sec.get(c, "기타:").split(":")[0])
    P["liq"] = P.code.isin([c for c in S.dead if vd.liquidation(S.raw_dead(c)) > 0]) if S.dead else False
    return P


def jcell(x: pd.Series, block: int, sign: int = 1) -> dict:
    """판정은 기대 방향(sign)으로, 값은 원래 부호로 적는다."""
    vb.BLOCK = block
    j = judge(pd.DataFrame({"code": "X", "entry_date": x.index, "R": sign * x.to_numpy(float)}), np.random.default_rng(0))
    out = {k: j.get(k) for k in KEYS}
    if sign < 0:
        for k in KEYS[:-1]:
            v = out[k]
            out[k] = None if v is None else [-v[1], -v[0]] if isinstance(v, list) else -v
    out["p"], out["이긴 달"], out["달 수"] = boot_p(x, np.random.default_rng(1)), round(float((sign * x > 0).mean()), 3), len(x)
    vb.BLOCK = 63
    return out


def flags(P: pd.DataFrame) -> dict:
    rk = lambda k: P.groupby("date")[k].rank(pct=True)
    a, b = rk("r20p"), rk("ind20")
    return {"pen": np.where(P.pen.isna(), np.nan, (P.pen > 0.5).astype(float)),
            "top": np.where(b.isna(), np.nan, (b > 0.9).astype(float)),
            "both": np.where(a.isna() | b.isna(), np.nan, ((a > 2 / 3) & (b > 2 / 3)).astype(float))}


def avoid_buy(P: pd.DataFrame, f, mode: str, y: str, base_all: bool) -> pd.Series:
    """9.322 는 신호 값이 없는 종목도 모집단에 넣고(base_all), 9.332 는 신호 있는 종목만 쓴다."""
    return stage2_series(P, np.nan_to_num(f, nan=0.0) if base_all else f, mode, y, P.mo)


def cells(P: pd.DataFrame, ind: str) -> dict:
    P = P.assign(ind=P[ind])
    F = flags(P)
    fm = lambda k, H, cond: fm_series(P, P.mo, P[k], H, cond)
    return {"1 연기금 연속 5일+ 빼기 20일 (9.322 ①)": jcell(avoid_buy(P, F["pen"], "빼기", "ret20", True), 63),
            "2 연기금 연속 5일+ 통제 계수 60일 (9.321)": jcell(fm("pen", 60, True), 63, -1),
            "3 연기금 연속 5일+ 통제 계수 250일 (9.326 ①)": jcell(fm("pen", 250, True), 252, -1),
            "4 개인 20일 상위 10% 사기 20일 (9.322 ②)": jcell(avoid_buy(P, F["top"], "사기", "ret20", True), 63),
            "5 개인 20일 통제 계수 60일 (9.321)": jcell(fm("ind20", 60, False), 63),
            "6 개인 20일 통제 계수 250일 (9.326 ④)": jcell(fm("ind20", 250, False), 252),
            "7 ROC 20 ∧ 개인 20일 상위 1/3 사기 20일 (9.332)": jcell(avoid_buy(P, F["both"], "사기", "ret20", False), 63)}


def mm(z: pd.Series) -> list:
    return [round(float(z[z.index < m.SPLIT].mean()), 2), round(float(z[z.index >= m.SPLIT].mean()), 2)]


def describe(P: pd.DataFrame) -> dict:
    F, out = flags(P), {}
    out["원 스프레드 앞/최근"] = {f"{n} {H}일": mm(raw_series(P, P.mo, P[k], H, c)) for n, k, c in (("연기금 연속 5일+", "pen", True), ("개인 20일 상위 − 하위", "ind20", False)) for H in (20, 60, 250)}
    out["보유별 모집단 대비 앞/최근"] = {f"{n} {H}일": mm(avoid_buy(P, F[k], mode, f"x{H}", k != "both")) for n, k, mode in
                              (("연기금 빼기", "pen", "빼기"), ("개인 상위 10% 사기", "top", "사기"), ("ROC ∧ 개인 사기", "both", "사기")) for H in (20, 60, 250)}
    r = {}
    for n, k in (("연기금 연속 5일+", "pen"), ("개인 상위 10%", "top"), ("ROC ∧ 개인", "both")):
        for lab, w in (("폐지", P.dead), ("산 종목", ~P.dead)):
            on, all_ = w & (F[k] == 1), w & ~np.isnan(F[k])
            if all_.any():
                r[f"{n} · {lab}"] = {"켜짐 비율": round(float(on.sum() / all_.sum()), 4), "한 달 평균 수": round(float(on.sum() / P.date.nunique()), 1),
                                   "초과 20 · 60 · 250일 앞": [round(float(P.loc[on & (P.date < m.SPLIT), f"x{H}"].mean()), 2) for H in (20, 60, 250)],
                                   "최근": [round(float(P.loc[on & (P.date >= m.SPLIT), f"x{H}"].mean()), 2) for H in (20, 60, 250)]}
    out["신호 켜진 종목"] = r
    return out


def subset(P: pd.DataFrame, keep: pd.Series) -> pd.DataFrame:
    """산 종목 + 폐지 종목 일부 — 순위 · 같은 날 평균을 다시 계산."""
    Q = P[~P.dead | keep].reset_index(drop=True)
    for H in (20, 60, 250):
        Q[f"x{H}"] = Q[f"ret{H}"] - Q.groupby("date")[f"ret{H}"].transform("mean")
    for k in CTRL:
        Q[f"q_{k}"] = Q.groupby("date")[k].rank(pct=True) - 0.5
    return Q


def run(sample: str, mode: str) -> None:
    P = panel(vd.Src(sample, mode))
    out = {"칸": cells(P, "market"), "서술": describe(P), "행 · 폐지 행": [len(P), int(P.dead.sum())]}
    if sample == "P0":
        out["원 정의(업종 통제)"] = cells(P, "sector")
    if (sample, mode) == ("P1", "in"):
        out["정리매매 있던 종목만 더함"], out["정리매매 없던 종목만 더함"] = cells(subset(P, P.liq), "market"), cells(subset(P, ~P.liq), "market")
    (vd.PARTS / f"flow_{sample}_{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in out.items():
        print("==", k)
        for a, b in (v.items() if isinstance(v, dict) else [("", v)]):
            print("  ", a, b)


def report() -> None:
    res, rows = {}, []
    for key in ("P0_in", "P1_in", "P1_ex", "P2_in", "P2_ex"):
        r = json.loads((vd.PARTS / f"flow_{key}.json").read_text(encoding="utf-8"))
        for part in ("칸", "원 정의(업종 통제)", "정리매매 있던 종목만 더함", "정리매매 없던 종목만 더함"):
            if part in r:
                for (c, v), q in zip(r[part].items(), bh([v["p"] for v in r[part].values()])):
                    v["q"] = q
                    rows.append({"칸": c, "표본": key + ("" if part == "칸" else f" · {part}"), **{k: v[k] for k in ("R 앞", "R 최근", "최근 CI", "이긴 달", "판정", "p", "q")}})
        res[key] = r
    d = pd.DataFrame(rows).sort_values("칸", kind="stable")
    d.to_csv(results_dir() / "delisted_flow_cells.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "delisted_flow.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "in")
