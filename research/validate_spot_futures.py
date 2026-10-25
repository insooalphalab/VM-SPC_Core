"""9.351 코스피200 선물 투자자별 순매수 × 같은 주체 현물 + 외국인 선물 단독 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

정의 · 판정 함수는 9.350 validate_spot_arbt.py와 같음. 허브 futures_investor.csv는 읽기만.

  python research/validate_spot_futures.py   → results/spot_futures.json · spot_futures_cells.csv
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

from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_spot_arbt import HS, QUAD, START, WS, Y2025, cell, ctrl, dedup, frame, scale, zpast

FUT = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\2_kr_market\data\futures_investor.csv")
WHO = {"외국인": ("foreign_amt", "frgn_amt"), "기관": ("inst_amt", "orgn_amt"), "개인": ("indiv_amt", "prsn_amt")}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    fut = pd.read_csv(FUT)
    fut = fut[fut.source == "krx"]
    fut.index = pd.to_datetime(fut.date)
    prg = pd.read_csv(data_dir() / "_market" / "program_kospi.csv", dtype={"date": str})
    prg.index = pd.to_datetime(prg.date)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    k.index = pd.to_datetime(k.index)
    idx = inv.index.intersection(fut.index).intersection(k.index)
    kk = k.reindex(idx)
    Y = {H: (kk.shift(-H) / kk - 1) * 100 for H in HS}
    past20 = (kk / kk.shift(20) - 1) * 100
    cum = lambda s, w: s.rolling(w, min_periods=w).sum()

    spot = {w: scale(inv[c].reindex(idx).astype(float)) for w, (c, _) in WHO.items()}
    futs = {w: scale(fut[c].reindex(idx).astype(float)) for w, (_, c) in WHO.items()}
    arb = scale(prg.arbt_net.reindex(idx).astype(float))

    rows, meta = [], {}

    def add(group, who, W, name, mk, other, valid, H, with_ctrl=True):
        A, B = frame(mk, Y[H], other)
        base = float(Y[H][valid & (Y[H].index >= START)].mean())
        r = cell(A, B, H, base, rng)
        if with_ctrl:
            r["직전20일 통제 최근"] = ctrl(mk[valid], Y[H][valid], past20[valid])
        rows.append({"묶음": group, "주체": who, "창": W, "칸": name, "결과": H, "평소": round(base, 3), **r})

    # A 4분면
    for who in WHO:
        for W in WS:
            fs, ff = cum(spot[who], W), cum(futs[who], W)
            valid = fs.notna() & ff.notna()
            for qn, (sf, sa) in QUAD.items():
                mk = valid & (np.sign(fs) == sf) & (np.sign(ff) == sa)
                for H in HS:
                    add("A 4분면", who, W, qn.replace("차", "선"), mk, valid & ~mk, valid, H)
    # B 크로스
    for who in WHO:
        D = zpast(cum(spot[who], 20)) - zpast(cum(futs[who], 20))
        valid = D.notna() & D.shift(1).notna()
        up = dedup(valid & (D > 0) & (D.shift(1) <= 0))
        dn = dedup(valid & (D < 0) & (D.shift(1) >= 0))
        meta[f"크로스 {who}"] = {"위로": int(up[idx >= START].sum()), "아래로": int(dn[idx >= START].sum())}
        for nm, ev in (("위로(현물이 선물 넘어섬)", up), ("아래로", dn)):
            for H in HS:
                add("B 크로스", who, 20, nm, ev, valid & ~ev, valid, H)
    # C 비중
    for who in WHO:
        s20, f20 = cum(spot[who], 20), cum(futs[who], 20)
        rk = (f20 / (s20.abs() + f20.abs())).rolling(756, min_periods=378).rank(pct=True)
        valid = rk.notna()
        for H in HS:
            add("C 비중", who, 20, "선물 비중 상위 1/3 − 하위 1/3", valid & (rk >= 2 / 3), valid & (rk <= 1 / 3), valid, H, False)
    # D 외국인 선물 단독
    for W in WS:
        rk = cum(futs["외국인"], W).rolling(756, min_periods=378).rank(pct=True)
        valid = rk.notna()
        for H in HS:
            add("D 외국인 선물", "외국인", W, "3년 순위 상위 1/3 − 하위 1/3", valid & (rk >= 2 / 3), valid & (rk <= 1 / 3), valid, H, False)
    f20 = cum(futs["외국인"], 20)
    valid = f20.notna()
    for H in HS:
        add("D 외국인 선물", "외국인", 20, "누적 + − 누적 −", valid & (f20 > 0), valid & (f20 < 0), valid, H)

    q = bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = qq
    ps = [r["p"] for r in rows if r["p"] is not None]
    sign = [r for r in rows if r.get("최근") is not None]
    meta.update({"칸": len(rows), "p 계산": len(ps), "p<0.05": sum(p < 0.05 for p in ps), "우연 기대 p<0.05": round(0.05 * len(ps), 1),
                 "살아남음 q≤0.10": sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10),
                 "앞 · 최근 부호 일치": round(float(np.mean([np.sign(r["앞"]) == np.sign(r["최근"]) for r in sign])), 3),
                 "판정 수": pd.Series([r["판정"] for r in rows]).value_counts().to_dict(),
                 "묶음별 p<0.05": pd.Series([r["묶음"] for r in rows if r["p"] is not None and r["p"] < 0.05]).value_counts().to_dict()})

    # 서술: 순위 상관(2017 – )
    def sp(x, y, lo=START, hi=None):
        d = pd.DataFrame({"x": x, "y": y}).dropna()
        d = d[(d.index >= lo) & ((d.index < hi) if hi is not None else True)]
        return round(float(d.x.corr(d.y, method="spearman")), 3)

    desc = {}
    fz = zpast(cum(spot["외국인"], 20)) - zpast(cum(futs["외국인"], 20))
    for nm, s in (("외국인 선물 20일", cum(futs["외국인"], 20)), ("외국인 현물 − 선물 z", fz),
                  ("기관 선물 20일", cum(futs["기관"], 20)), ("개인 선물 20일", cum(futs["개인"], 20))):
        desc[nm] = {"이후 20일 전체": sp(s, Y[20]), "2025 – 뺌": sp(s, Y[20], hi=Y2025), "2025 – 만": sp(s, Y[20], lo=Y2025),
                    "같은 기간 KOSPI 20일(동시)": sp(s, past20)}
    meta["순위 상관(서술)"] = desc
    meta["20일 누적끼리 상관(2017 – )"] = {
        **{f"{w} 현물 ↔ 선물": sp(cum(spot[w], 20), cum(futs[w], 20)) for w in WHO},
        "차익(9.350 대리) ↔ 외국인 선물": sp(cum(arb, 20), cum(futs["외국인"], 20)),
        "차익 ↔ 기관 선물": sp(cum(arb, 20), cum(futs["기관"], 20))}

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "spot_futures_cells.csv", index=False, encoding="utf-8-sig")
    keep = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])[:20]
    dgrp = [r for r in rows if r["묶음"].startswith("D")]
    (out / "spot_futures.json").write_text(json.dumps({"요약": meta, "상위 20칸": keep, "D 외국인 선물 단독": dgrp},
                                                      ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    show = lambda r: print(r["묶음"], r["주체"], r["창"], r["칸"], r["결과"], "기대", r.get("기대"), "앞", r.get("앞"), "최근", r.get("최근"),
                           "25뺌", r.get("최근 2025 – 뺌"), "통제", r.get("직전20일 통제 최근"), "−평소", r.get("칸 평균 − 평소"),
                           "날", r.get("칸 날"), r["판정"], "p", r["p"], "q", r["q"])
    print("── 상위 20")
    for r in keep:
        show(r)
    print("── D")
    for r in dgrp:
        show(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
