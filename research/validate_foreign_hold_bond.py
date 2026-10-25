"""9.356 외국인 코스피 보유 비중 · 외국인 원화 채권 순매수 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

판정 틀은 9.350(validate_spot_arbt.cell). 허브 macro_ext.csv · bond_foreign.csv는 읽기만.

  python research/validate_foreign_hold_bond.py   → results/foreign_hold_bond.json · foreign_hold_bond_cells.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import validate_spot_arbt as sa
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_spot_arbt import SPLIT, START, Y2025, cell, frame, scale

HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro\data")
HS = (20, 60, 126)
sa.BLK[126] = 126
OLD0 = pd.Timestamp("2010-01-01")


def kodex() -> pd.Series:
    try:
        import render_risk as rr
        _, b = rr.load_stock("069500")
        long = load_bars(LONG_HISTORY, "069500")
        k = pd.concat([long.close[long.index < b.index.min()], b.close]).astype(float)
    except Exception:
        k = load_bars(LONG_HISTORY, "069500").close.astype(float)
    k.index = pd.to_datetime(k.index)
    return k[~k.index.duplicated(keep="last")].sort_index()


def rank3(s: pd.Series, n=756) -> pd.Series:
    return s.rolling(n, min_periods=n // 2).rank(pct=True)


def terc_cells(rows, group, name, rk, Y, rng, outcome="KODEX"):
    valid = rk.notna()
    for H, y in Y.items():
        A, B = frame(valid & (rk >= 2 / 3), y, valid & (rk <= 1 / 3))
        r = cell(A, B, H, float(y[valid & (y.index >= START)].mean()), rng)
        rows.append({"묶음": group, "측정": name, "결과": f"{outcome} {H}일", **r})


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    k = kodex()
    idx = k.index
    Y = {H: (k.shift(-H) / k - 1) * 100 for H in HS}
    mx = pd.read_csv(HUB / "macro_ext.csv", index_col=0, parse_dates=True)
    fp = mx.s_kospi_fpct.dropna().reindex(idx).ffill(limit=3)
    mcap = mx.s_kospi_mcap.dropna().reindex(idx).ffill(limit=3)
    krw = mx.y_krw.dropna().reindex(idx).ffill(limit=3)
    YK = {H: -(np.log(krw.shift(-H)) - np.log(krw)) * 100 for H in HS}       # + = 원화 강세
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    fam = inv.foreign_amt.astype(float).reindex(idx)                            # 백만 원
    bd = pd.read_csv(HUB / "bond_foreign.csv", parse_dates=["date"]).set_index("date").sort_index()
    bnet = bd.f_net_all.astype(float)

    rows, desc = [], {}
    # A 보유 비중
    terc_cells(rows, "A 수준", "비중 3년 순위", rank3(fp), Y, rng)
    terc_cells(rows, "A 수준", "비중 5년 순위", rank3(fp, 1260), Y, rng)
    for n in (20, 60, 120):
        terc_cells(rows, "A 변화", f"비중 {n}일 변화", rank3(fp - fp.shift(n)), Y, rng)
    flow60 = fam.rolling(60, min_periods=55).sum() / mcap * 100
    d60 = fp - fp.shift(60)
    price60 = d60 - flow60
    terc_cells(rows, "A 흐름 · 가격", "60일 흐름 몫(순매수 ÷ 시총)", rank3(flow60), Y, rng)
    terc_cells(rows, "A 흐름 · 가격", "60일 가격 몫(변화 − 흐름)", rank3(price60), Y, rng)
    r5 = rank3(fp, 1260)
    valid = r5.notna()
    for H, y in Y.items():
        ev = valid & (r5 <= 0.10)
        A, B = frame(ev, y, valid & ~ev)
        rows.append({"묶음": "A 바닥권", "측정": "비중 5년 순위 ≤ 0.10", "결과": f"KODEX {H}일", **cell(A, B, H, float(y[valid & (idx >= START)].mean()), rng)})
    # B 채권
    bs = scale(bnet)
    for W in (20, 60):
        c = bs.rolling(W, min_periods=W).sum().reindex(idx)
        terc_cells(rows, "B② 채권 → 코스피", f"채권 {W}일 누적", rank3(c), Y, rng)
        terc_cells(rows, "B② 채권 → 원화", f"채권 {W}일 누적", rank3(c), YK, rng, "원화")
    s60 = scale(inv.foreign_amt.astype(float)).rolling(60, min_periods=60).sum().reindex(idx)
    b60 = bs.rolling(60, min_periods=60).sum().reindex(idx)
    vq = s60.notna() & b60.notna()
    for nm, (a_, b_) in {"주식+ 채권+": (1, 1), "주식+ 채권−": (1, -1), "주식− 채권+": (-1, 1), "주식− 채권−": (-1, -1)}.items():
        mk = vq & (np.sign(s60) == a_) & (np.sign(b60) == b_)
        for H, y in Y.items():
            A, B = frame(mk, y, vq & ~mk)
            rows.append({"묶음": "B③ 4분면", "측정": nm, "결과": f"KODEX {H}일", "칸 날": int((mk & (idx >= START)).sum()),
                         **cell(A, B, H, float(y[vq & (idx >= START)].mean()), rng)})

    for r, q in zip(rows, bh([r["p"] for r in rows])):
        r["q"] = q
    ps = [r["p"] for r in rows if r["p"] is not None]
    sg = [r for r in rows if r.get("최근") is not None]
    desc["요약"] = {"칸": len(rows), "p 계산": len(ps), "p<0.05": sum(p < 0.05 for p in ps), "우연 기대": round(0.05 * len(ps), 1),
                  "살아남음 q≤0.10": sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10),
                  "앞 · 최근 부호 일치": round(float(np.mean([np.sign(r["앞"]) == np.sign(r["최근"]) for r in sg])), 3),
                  "판정 수": pd.Series([r["판정"] for r in rows]).value_counts().to_dict()}

    # 서술 ① 원화 고유 몫(주간) ↔ 채권 순매수 주간 합 교차상관
    lk, ld = np.log(mx.y_krw.dropna()), np.log(mx.y_dxy.dropna())
    wk = pd.DataFrame({"k": lk, "d": ld}).dropna().resample("W-FRI").last().diff().dropna()
    own = pd.Series(np.nan, index=wk.index)
    for i in range(104, len(wk)):
        w = wk.iloc[i - 104:i]
        beta = np.polyfit(w.d, w.k, 1)[0]
        own.iloc[i] = -(wk.k.iloc[i] - beta * wk.d.iloc[i])
    bw = bnet.resample("W-FRI").sum()
    sw = inv.foreign_amt.astype(float).resample("W-FRI").sum()

    def xc(a, b, lo, hi):
        z = pd.DataFrame({"a": a, "b": b}).dropna()
        z = z[(z.index >= lo) & (z.index < hi)]
        return {k_: round(float(z.b.corr(z.a.shift(-k_), method="spearman")), 3) for k_ in range(-8, 9, 2)}
    desc["① 원화 고유 몫(주) ↔ 채권 순매수 주간 합 교차상관(k > 0 = 채권이 k주 앞섬)"] = {
        "2016 – ": xc(own, bw, START, pd.Timestamp("2100-01-01")), "2010 – 2015": xc(own, bw, OLD0, START),
        "2016 – 2024": xc(own, bw, START, Y2025)}
    desc["① 원화 고유 몫(주) ↔ 외국인 주식 순매수 주간 합(비교)"] = {"2016 – ": xc(own, sw, START, pd.Timestamp("2100-01-01"))}
    own13 = own.rolling(13).sum()
    sw60 = scale(inv.foreign_amt.astype(float)).rolling(60).sum().resample("W-FRI").last()
    srk = sw60.rolling(156, min_periods=78).rank(pct=True)
    bw60 = bs.rolling(60).sum().resample("W-FRI").last()
    case = (srk <= 0.10) & (own13 > 0)
    z = pd.DataFrame({"case": case, "b": bw60, "own": own13}).dropna()
    z = z[z.index >= OLD0]
    cs = z[z.case]
    desc["② 9.340 괴리(주식 60일 3년 순위 ≤ 0.10 ∧ 원화 고유 13주 > 0) 주의 채권 60일 누적(크기 맞춤)"] = {
        "괴리 주 수": int(len(cs)), "괴리 주 채권 평균": round(float(cs.b.mean()), 2) if len(cs) else None,
        "주식 대량 매도 ∧ 원화 고유 약세 주 채권 평균": round(float(z[(srk.reindex(z.index) <= 0.10) & (z.own <= 0)].b.mean()), 2),
        "전체 평균": round(float(z.b.mean()), 2), "괴리 주 중 채권 + 비율": round(float((cs.b > 0).mean()), 3) if len(cs) else None,
        "괴리 구간(시작 주)": [str(d.date()) for d in cs.index[(cs.index.to_series().diff() > pd.Timedelta(days=21)) | (cs.index == cs.index[0])]] if len(cs) else []}
    # ③ 비중 수준 ↔ 외국인 순매수 흐름, 가격 몫 비율
    zz = pd.DataFrame({"lvl": rank3(fp), "flow": flow60, "d60": d60, "price": price60, "y60": Y[60]}).dropna()
    zz = zz[zz.index >= START]
    desc["③ 비중 60일 변화 분산 중 가격 몫 비율 · 흐름 몫과 변화 상관"] = [round(float(zz.price.var() / zz.d60.var()), 3), round(float(zz.flow.corr(zz.d60)), 3)]
    desc["③ 비중 3년 순위 ↔ 같은 날 60일 흐름 몫 · 직전 60일 KOSPI 수익 순위 상관"] = [
        round(float(zz.lvl.corr(zz.flow, method="spearman")), 3),
        round(float(zz.lvl.corr(((k / k.shift(60) - 1) * 100).reindex(zz.index), method="spearman")), 3)]
    # ④ 2010 – 2015 서술: 주요 칸 차이
    old = {}
    for nm, s, y in (("비중 5년 순위 상위 − 하위 1/3 · 60일", rank3(fp, 1260), Y[60]), ("채권 60일 상위 − 하위 1/3 · KODEX 60일", rank3(b60), Y[60]),
                     ("채권 60일 상위 − 하위 1/3 · 원화 60일", rank3(b60), YK[60]), ("비중 60일 변화 상위 − 하위 · 60일", rank3(d60), Y[60])):
        q = pd.DataFrame({"r": s, "y": y}).dropna()
        q = q[(q.index >= OLD0) & (q.index < START)]
        old[nm] = round(float(q.y[q.r >= 2 / 3].mean() - q.y[q.r <= 1 / 3].mean()), 3) if len(q) else None
    desc["④ 2010 – 2015 서술"] = old

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "foreign_hold_bond_cells.csv", index=False, encoding="utf-8-sig")
    (out / "foreign_hold_bond.json").write_text(json.dumps({"칸": rows, "서술": desc}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["묶음"], "|", r["측정"], "|", r["결과"], "| 기대", r.get("기대"), "앞", r.get("앞"), "최근", r.get("최근"), "25뺌", r.get("최근 2025 – 뺌"),
              "−평소", r.get("칸 평균 − 평소"), r["판정"], "p", r["p"], "q", r["q"])
    print(json.dumps(desc, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
