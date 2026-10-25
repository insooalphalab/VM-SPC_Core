"""9.350 현물 투자자 수급 × 프로그램 차익(선물 – 현물 연결 대리) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_spot_arbt.py   → results/spot_arbt.json · spot_arbt_cells.csv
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

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

START, SPLIT, Y2025 = pd.Timestamp("2017-01-01"), m.SPLIT, pd.Timestamp("2025-01-01")
HS, WS = (5, 20, 60), (5, 20, 60)
BLK = {5: 21, 20: 63, 60: 126}
WHO = {"외국인": "foreign_amt", "기관": "inst_amt", "개인": "indiv_amt"}
QUAD = {"현+ 차+": (1, 1), "현+ 차−": (1, -1), "현− 차+": (-1, 1), "현− 차−": (-1, -1)}


def scale(s: pd.Series) -> pd.Series:
    return s / s.abs().rolling(250, min_periods=200).mean().shift(1)


def zpast(s: pd.Series) -> pd.Series:
    r = s.rolling(250, min_periods=200)
    return (s - r.mean().shift(1)) / r.std().shift(1)


def dedup(mask: pd.Series, gap=40) -> pd.Series:
    out, last = pd.Series(False, index=mask.index), -999
    for i in np.where(mask.to_numpy())[0]:
        if i - last >= gap:
            out.iloc[i], last = True, i
    return out


def frame(mask: pd.Series, y: pd.Series, other: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = y.notna() & (y.index >= START)
    a = mask & ok
    b = (other if other is not None else ~mask) & ok
    mk = lambda s: pd.DataFrame({"code": "K", "entry_date": s.index[s.to_numpy()], "R": y[s].to_numpy()})
    return mk(a), mk(b)


def cell(A: pd.DataFrame, B: pd.DataFrame, H: int, base: float, rng) -> dict:
    vb.BLOCK = BLK[H]
    fa, fb = A[A.entry_date < SPLIT], B[B.entry_date < SPLIT]
    if len(fa) < 10 or len(fb) < 10:
        return {"판정": "판단 불가", "p": None}
    front = float(fa.R.mean() - fb.R.mean())
    sgn = 1 if front >= 0 else -1
    A2, B2 = A.assign(R=A.R * sgn), B.assign(R=B.R * sgn)
    ra = A[A.entry_date >= SPLIT]
    if len(ra) < 10:
        return {"기대": "좋음" if sgn > 0 else "약함", "앞": round(front, 3), "판정": "판단 불가", "p": None, "칸 날": int(len(A))}
    j = judge_diff(A2, B2, rng)
    rb = B[B.entry_date >= SPLIT]
    ex = lambda a, b: round(float(a[a.entry_date < Y2025].R.mean() - b[b.entry_date < Y2025].R.mean()), 3) if (a.entry_date < Y2025).sum() >= 5 else None
    pan = j["판정"]
    if pan == "검증됨":
        pan = "최근경향"  # 방향을 앞에서 골랐으므로 상한
    return {"기대": "좋음" if sgn > 0 else "약함", "앞": round(front, 3), "최근": round(float(ra.R.mean() - rb.R.mean()), 3),
            "최근 CI(기대 방향)": j["최근 CI"], "최근1/최근2(기대 방향)": [j["최근1"], j["최근2"]],
            "최근 2025 – 뺌": ex(ra, rb), "칸 평균 − 평소": round(float(A.R.mean() - base), 3),
            "칸 날": int(len(A)), "앞 날": int(len(fa)), "최근 날": int(len(ra)), "판정": pan, "p": diff_p(A2, B2, rng)}


def ctrl(mask: pd.Series, y: pd.Series, past: pd.Series) -> float | None:
    """직전 20일 KOSPI 수익 3분위 안 차이의 평균(최근)."""
    d = pd.DataFrame({"m": mask, "y": y, "p": past})
    d = d[(d.index >= SPLIT)].dropna()
    d["t"] = pd.qcut(d.p, 3, labels=False)
    v = [g.y[g.m].mean() - g.y[~g.m].mean() for _, g in d.groupby("t") if g.m.sum() >= 5 and (~g.m).sum() >= 5]
    return round(float(np.mean(v)), 3) if v else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    inv = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    inv.index = pd.to_datetime(inv.date)
    prg = pd.read_csv(data_dir() / "_market" / "program_kospi.csv", dtype={"date": str})
    prg.index = pd.to_datetime(prg.date)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    k.index = pd.to_datetime(k.index)
    idx = inv.index.intersection(prg.index).intersection(k.index)
    kk = k.reindex(idx)
    Y = {H: (kk.shift(-H) / kk - 1) * 100 for H in HS}
    past20 = (kk / kk.shift(20) - 1) * 100

    flows = {w: scale(inv[c].reindex(idx).astype(float)) for w, c in WHO.items()}
    arb = scale(prg.arbt_net.reindex(idx).astype(float))
    nab = scale(prg.nabt_net.reindex(idx).astype(float))
    cum = lambda s, w: s.rolling(w, min_periods=w).sum()

    rows, meta = [], {}
    # A 4분면
    for who, f in flows.items():
        for W in WS:
            fs, ar = cum(f, W), cum(arb, W)
            valid = fs.notna() & ar.notna()
            for qn, (sf, sa) in QUAD.items():
                mk = valid & (np.sign(fs) == sf) & (np.sign(ar) == sa)
                for H in HS:
                    A, B = frame(mk, Y[H], valid & ~mk)
                    base = float(Y[H][valid & (Y[H].index >= START)].mean())
                    r = cell(A, B, H, base, rng)
                    r["직전20일 통제 최근"] = ctrl(mk[valid], Y[H][valid], past20[valid])
                    rows.append({"묶음": "A 4분면", "주체": who, "창": W, "칸": qn, "결과": H, "평소": round(base, 3), **r})
    # B 크로스
    za = zpast(cum(arb, 20))
    for who, f in flows.items():
        D = zpast(cum(f, 20)) - za
        valid = D.notna() & D.shift(1).notna()
        up = dedup(valid & (D > 0) & (D.shift(1) <= 0))
        dn = dedup(valid & (D < 0) & (D.shift(1) >= 0))
        meta[f"크로스 {who}"] = {"위로": int(up[idx >= START].sum()), "아래로": int(dn[idx >= START].sum())}
        for dn_name, ev in (("위로(현물이 차익 넘어섬)", up), ("아래로", dn)):
            for H in HS:
                A, B = frame(ev, Y[H], valid & ~ev)
                base = float(Y[H][valid & (Y[H].index >= START)].mean())
                r = cell(A, B, H, base, rng)
                r["직전20일 통제 최근"] = ctrl(ev[valid], Y[H][valid], past20[valid])
                rows.append({"묶음": "B 크로스", "주체": who, "창": 20, "칸": dn_name, "결과": H, "평소": round(base, 3), **r})
    # C 비율
    a20, n20 = cum(arb, 20), cum(nab, 20)
    sh = a20 / (a20.abs() + n20.abs())
    rk = sh.rolling(756, min_periods=378).rank(pct=True)
    valid = rk.notna()
    for H in HS:
        hi, lo = valid & (rk >= 2 / 3), valid & (rk <= 1 / 3)
        A, B = frame(hi, Y[H], lo)
        base = float(Y[H][valid & (Y[H].index >= START)].mean())
        r = cell(A, B, H, base, rng)
        rows.append({"묶음": "C 비율", "주체": "차익 비중", "창": 20, "칸": "상위 1/3 − 하위 1/3", "결과": H, "평소": round(base, 3), **r})

    q = bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = qq
    ps = [r["p"] for r in rows if r["p"] is not None]
    sign = [r for r in rows if r.get("최근") is not None]
    meta["칸"] = len(rows)
    meta["p 계산"] = len(ps)
    meta["p<0.05"] = sum(p < 0.05 for p in ps)
    meta["우연 기대 p<0.05"] = round(0.05 * len(ps), 1)
    meta["살아남음 q≤0.10"] = sum(1 for r in rows if r["q"] is not None and r["q"] <= 0.10)
    meta["앞 · 최근 부호 일치"] = round(float(np.mean([np.sign(r["앞"]) == np.sign(r["최근"]) for r in sign])), 3)
    meta["판정 수"] = pd.Series([r["판정"] for r in rows]).value_counts().to_dict()

    # 허브 사건 다시 세기: 외국인 60일 누적 < 0 이던 상태에서 20일 누적이 − → + 로 바뀐 날(40일 중복 제거), 2016 – 2024
    f60, f20 = cum(flows["외국인"], 60), cum(flows["외국인"], 20)
    ev = dedup((f60.shift(1) < 0) & (f20 > 0) & (f20.shift(1) <= 0))
    sel = ev & (idx < Y2025)
    meta["허브 사건(60일 매도 뒤 20일 매수 전환, – 2024)"] = {
        "사건": int(sel.sum()), "20일 뒤 평균": round(float(Y[20][sel].mean()), 3),
        "평소(같은 기간)": round(float(Y[20][(idx < Y2025) & f60.notna()].mean()), 3),
        "2025 – 사건": int((ev & (idx >= Y2025)).sum()), "2025 – 20일 뒤": round(float(Y[20][ev & (idx >= Y2025)].mean()), 3)}

    # 서술: 2025 – 넣고 / 빼고 같은 날 상관(외국인 현물 20일 누적 · 차익 20일 누적 ↔ 이후 20일)
    desc = {}
    for nm, s in (("외국인 20일", f20), ("차익 20일", a20), ("외국인 − 차익 z", zpast(f20) - za)):
        d = pd.DataFrame({"x": s, "y": Y[20]}).dropna()
        d = d[d.index >= START]
        desc[nm] = {"전체": round(float(d.x.corr(d.y, method="spearman")), 3),
                    "2025 – 뺌": round(float(d[d.index < Y2025].x.corr(d[d.index < Y2025].y, method="spearman")), 3),
                    "2025 – 만": round(float(d[d.index >= Y2025].x.corr(d[d.index >= Y2025].y, method="spearman")), 3)}
    meta["순위 상관(이후 20일, 서술)"] = desc

    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "spot_arbt_cells.csv", index=False, encoding="utf-8-sig")
    keep = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])[:15]
    (out / "spot_arbt.json").write_text(json.dumps({"요약": meta, "상위 15칸": keep}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    for r in keep:
        print(r["묶음"], r["주체"], r["창"], r["칸"], r["결과"], "기대", r.get("기대"), "앞", r.get("앞"), "최근", r.get("최근"),
              "25뺌", r.get("최근 2025 – 뺌"), "통제", r.get("직전20일 통제 최근"), "−평소", r.get("칸 평균 − 평소"), "날", r.get("칸 날"),
              r["판정"], "p", r["p"], "q", r["q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
