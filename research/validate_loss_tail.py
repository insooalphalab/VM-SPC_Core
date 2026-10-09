"""9.143 돌파에서 큰 손실 사건(칸당 −10% 이하)을 진입 전 특징으로 가려낼 수 있는가."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_sideways_breakout import CFG, LONG_HISTORY, load_bars, results_dir, simulate, vb  # noqa: E402

SPLIT, HALF = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01")
BIG = -0.10
FEATS = {"손절 거리": "sp", "250일 변동성": "vol250", "돌파 강도": "strength", "박스 폭": "width"}


def events() -> pd.DataFrame:
    ev = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    ev = ev[(ev.reg == "상승장") & (ev.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6))
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ma = pd.Series(c).rolling(50).mean().to_numpy()
        for _, x in g.iterrows():
            e = int(b.index.searchsorted(x.entry_date))
            if e >= len(b) or b.index[e] != x.entry_date or e < 60 or np.isnan(atr[e - 1]):
                continue
            stop0 = c[e - 1] - atr[e - 1]
            sp = max(1 - stop0 / o[e], 0.01)
            ret, hold = simulate(o, h, l, c, ma, atr, e, stop0, CFG)
            rows.append({"code": code, "entry_date": x.entry_date, "sp": sp, "net": ret - vb.COST,
                         "R": (ret - vb.COST) / sp, "hold": hold, **{k: x[k] for k in ("vol250", "strength", "width")}})
    d = pd.DataFrame(rows)
    return d.assign(big=(d.net <= BIG).astype(float))


def diff_ci(x: pd.DataFrame, col: str, rng) -> list[float]:
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.loc[y.hi, col].sum(), y.hi.sum(), y.loc[~y.hi, col].sum(), (~y.hi).sum())
                    for _, y in x.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    with np.errstate(all="ignore"):
        bs = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return [round(float(x.loc[x.hi, col].mean() - x.loc[~x.hi, col].mean()), 4), round(float(lo), 4), round(float(hi), 4)]


def pf(r: pd.Series) -> float:
    return round(float(r[r > 0].sum() / -r[r < 0].sum()), 2)


def top1_out(r: pd.Series) -> float:
    return float(r[r < r.quantile(0.99)].mean())


def summary(x: pd.DataFrame) -> dict:
    return {"n": int(len(x)), "큰 손실": round(float(x.big.mean()), 3), "하위5% 평균": round(float(x.net[x.net <= x.net.quantile(.05)].mean()), 4),
            "R ≤ −1.5": round(float((x.R <= -1.5).mean()), 3), "R": round(float(x.R.mean()), 3), "칸 수익": round(float(x.net.mean()), 4),
            "승률": round(float((x.net > 0).mean()), 3), "PF": pf(x.R), "상위1% 뺀 R": round(top1_out(x.R), 3)}


def per_period(d: pd.DataFrame) -> dict:
    return {"앞": d[d.entry_date < SPLIT], "최근": d[d.entry_date >= SPLIT],
            "반쪽1": d[(d.entry_date >= SPLIT) & (d.entry_date < HALF)], "반쪽2": d[d.entry_date >= HALF]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = events()
    d.to_csv(results_dir() / "loss_tail_events.csv", index=False)
    P = per_period(d)
    res = {"전체": {k: summary(v) for k, v in P.items()}, "특징": {}}
    for name, col in FEATS.items():
        cut = float(P["앞"][col].quantile(2 / 3))
        out = {"경계(앞 상위 1/3)": round(cut, 4)}
        dirs, ok_a, ok_b = [], True, True
        for k, x in P.items():
            x = x.assign(hi=x[col] >= cut)
            hi, lo = x[x.hi], x[~x.hi]
            top_r = x.R >= x.R.quantile(0.99)
            top_n = x.net >= x.net.quantile(0.99)
            row = {"높음": summary(hi), "나머지": summary(lo), "높음 비율": round(float(x.hi.mean()), 3),
                   "R 상위1% 중 높음": round(float(x.hi[top_r].mean()), 3), "칸수익 상위1% 중 높음": round(float(x.hi[top_n].mean()), 3),
                   "큰 손실 차이": round(float(hi.big.mean() - lo.big.mean()), 4)}
            if k in ("앞", "최근"):
                row["큰 손실 차이 [CI]"] = diff_ci(x, "big", rng)
                ok_a &= row["R 상위1% 중 높음"] <= row["높음 비율"] + 0.05
                ok_b &= lo.R.mean() >= x.R.mean()
            dirs.append(row["큰 손실 차이"] > 0)
            out[k] = row
        ci_ok = out["앞"]["큰 손실 차이 [CI]"][1] > 0 and out["최근"]["큰 손실 차이 [CI]"][1] > 0
        out["판정"] = ("검증됨" if all(dirs) and ci_ok and ok_a and ok_b else
                      "약함" if all(dirs) else "아님")
        out["조건"] = {"방향 4구간": bool(all(dirs)), "CI 앞·최근": bool(ci_ok), "ⓐ 승자 보존": bool(ok_a), "ⓑ 나머지 R ≥ 전체": bool(ok_b)}
        res["특징"][name] = out
    m = d.assign(m=d.entry_date.dt.to_period("M")).groupby("m").agg(n=("big", "size"), big=("big", "sum"))
    top = m.big.rank(ascending=False, method="first") <= max(1, round(len(m) * 0.05))
    res["월 집중"] = {"월 수": int(len(m)), "상위 5% 월": [str(i) for i in m.index[top]],
                   "큰 손실 중 비율": round(float(m.big[top].sum() / m.big.sum()), 3), "사건 중 비율": round(float(m.n[top].sum() / m.n.sum()), 3)}
    bins = pd.cut(d.sp, [0, .05, .08, .12, 9], right=False, labels=["<5%", "5–8%", "8–12%", "≥12%"])
    top_r = d.R >= d.R.quantile(0.99)
    res["손절 거리 구간"] = {str(b): {**summary(g), "R 상위1% 승자 수": int(top_r[g.index].sum())} for b, g in d.groupby(bins)}
    (results_dir() / "loss_tail.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
