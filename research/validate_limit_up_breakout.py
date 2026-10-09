"""상한가로 돌파한 날은 후보에서 뺀다 — docs/검증/04_돌파.md 9.134 사전 등록 그대로.

  python research/validate_limit_up_breakout.py   → results/limit_up_breakout.json  (먼저 validate_sideways_breakout.py)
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
from build_winrate_table import pf
from reclassify_recent import cal_block
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.003
LIMIT = 0.29
SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")


def diff_ci(a: pd.DataFrame, b: pd.DataFrame, rng) -> tuple[float, float, float]:
    """(a − b) 평균 R 차이, 달력 20영업일 블록 부트스트랩."""
    x = pd.concat([a.assign(g=1), b.assign(g=0)])
    agg = np.array([(y.loc[y.g == 1, "R"].sum(), (y.g == 1).sum(), y.loc[y.g == 0, "R"].sum(), (y.g == 0).sum())
                    for _, y in x.groupby(cal_block(x.entry_date))], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(a.R.mean() - b.R.mean()), float(lo), float(hi)


def stats(z: pd.DataFrame) -> dict:
    return {"건수": len(z), "승률": round(float((z.R > 0).mean()), 3), "R": round(float(z.R.mean()), 3), "수익 배수": pf(z.R),
            "거래당 %": f"{(z.ret - COST).mean():+.2%}", "손실 시 평균 %": f"{(z.ret - COST)[z.ret - COST < 0].mean():+.1%}",
            "최악 %": f"{(z.ret - COST).min():+.0%}"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6))
    rows = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        for i, x in zip(g.index, g.entry_date):
            e = int(b.index.searchsorted(x))
            if e < 2 or e >= len(c):
                continue
            t = e - 1
            rows.append((i, c[t] / c[t - 1] - 1, bool(o[t] == h[t] == l[t] == c[t]), o[e] / c[t] - 1))
    d = d.join(pd.DataFrame(rows, columns=["i", "bday", "flat", "gap"]).set_index("i"), how="inner")
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]

    lim, rest = d[d.bday >= LIMIT], d[d.bday < LIMIT]
    oc, rc = diff_ci(per(lim, OLD, SPLIT), per(rest, OLD, SPLIT), rng), diff_ci(per(lim, SPLIT, END), per(rest, SPLIT, END), rng)
    h1 = float(per(lim, SPLIT, HALF).R.mean() - per(rest, SPLIT, HALF).R.mean())
    h2 = float(per(lim, HALF, END).R.mean() - per(rest, HALF, END).R.mean())
    cut = d.R.quantile(0.99)
    lt, rt = lim[lim.R <= cut], rest[rest.R <= cut]
    tr = [float(per(lt, a, z).R.mean() - per(rt, a, z).R.mean()) for a, z in ((OLD, SPLIT), (SPLIT, END))]
    signs = [oc[0], rc[0], h1, h2, *tr]
    if all(s < 0 for s in signs):
        v = "검증됨 — 제외 적용" if oc[2] < 0 and rc[2] < 0 else "약함 — 제외 적용(방향 일관)"
    else:
        v = "아님 — 적용 안 함"
    res = {"사건": len(d), "상한가 돌파": len(lim), "비율": round(len(lim) / len(d), 4),
           "판정": v,
           "상한가 − 나머지 R 앞 [CI]": [round(q, 3) for q in oc], "최근 [CI]": [round(q, 3) for q in rc],
           "최근 반쪽": [round(h1, 3), round(h2, 3)], "상위 1% 뺀 차이 앞 / 최근": [round(q, 3) for q in tr],
           "기간별": {nm: {"상한가": stats(per(lim, a, z)), "나머지": stats(per(rest, a, z)), "전체": stats(per(d, a, z))}
                    for nm, a, z in (("앞 2016–2021-05", OLD, SPLIT), ("최근 2021-06~", SPLIT, END), ("최근 앞 반쪽", SPLIT, HALF), ("최근 뒤 반쪽", HALF, END))}}
    # 서술: 경계 민감도, 점상 / 장중, 손절 거리
    desc = {}
    for th in (0.15, 0.20, 0.25, 0.29):
        a, b_ = d[d.bday >= th], d[d.bday < th]
        desc[f"돌파일 ≥ {th:.0%} 제외"] = {"제외 건수": len(a), "제외 R 앞 / 최근": [round(float(per(a, OLD, SPLIT).R.mean()), 3), round(float(per(a, SPLIT, END).R.mean()), 3)],
                                       "남은 R 앞 / 최근": [round(float(per(b_, OLD, SPLIT).R.mean()), 3), round(float(per(b_, SPLIT, END).R.mean()), 3)],
                                       "남은 수익 배수": pf(b_.R)}
    desc["점상한가"] = stats(lim[lim.flat])
    desc["장중 상한가(점상 아님)"] = stats(lim[~lim.flat])
    desc["손절 거리 20% 초과"] = stats(d[d.stop_pct > 0.20])
    desc["손절 거리 20% 초과 · 상한가 아님"] = stats(rest[rest.stop_pct > 0.20])
    desc["상한가 중 손절 거리 20% 초과 비율"] = round(float((lim.stop_pct > 0.20).mean()), 3)
    res["서술"] = desc
    (results_dir() / "limit_up_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
