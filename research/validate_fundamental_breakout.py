"""펀더멘털로 본 전고점 돌파 3종 — 9.123 밸류에이션 리셋 · 9.124 실적 확인 직후 · 9.125 오버행 소화 — docs/검증/04_돌파.md 사전 등록 그대로.

  python research/validate_fundamental_breakout.py   → results/fundamental_breakout.json
  (먼저 validate_sideways_breakout.py, 9.125는 dart_events/collect.py --validation-events)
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

import validate_base_patterns as vbp
import validate_rebreakout as vr
from build_winrate_table import pf
from client import dart_dir
from growth import table
from valuation import _asof, stock_fundamentals
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
T, WIDE = 0.15, 0.204


def base_start(h: np.ndarray, t: int) -> int:
    """9.116 기본 정의: [s, t−1] 최고가가 1.03 × H30 이하로 유지되는 가장 이른 s(250일 안)."""
    H30 = h[t - 30:t].max()
    s = t - 30
    while s - 1 >= max(0, t - 250) and h[s - 1] <= 1.03 * H30:
        s -= 1
    return s


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "sideways_breakout_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d = d[(d.reg == "상승장") & (d.rs >= 0.70)].assign(code=lambda z: z.code.str.zfill(6), R=lambda z: z.R2).reset_index(drop=True)
    fin = pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    funda, op = stock_fundamentals(fin), table(fin, "op")
    ev = pd.read_csv(dart_dir() / "events.csv", dtype={"stock_code": str, "rcept_dt": str})
    ev = ev[ev["type"].isin(["rights", "cb", "bw"])].assign(d=lambda z: pd.to_datetime(z.rcept_dt, format="%Y%m%d"))
    evs = {c: g.d.sort_values().to_numpy() for c, g in ev.groupby("stock_code")}
    info = {}
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        b = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        f = funda.get(code, {})
        eq = _asof(f["eq"], "equity", b.index).to_numpy() if "eq" in f else None
        ni = _asof(f["ni"], "ttm", b.index).to_numpy() if "ni" in f else None
        s_ = vbp.S(b)
        ot = op.get(code)
        dates = b.index.to_numpy()
        for i, e in zip(g.index, b.index.searchsorted(g.entry_date)):
            t = e - 1
            if t < 260:
                continue
            row = {}
            s0 = base_start(h, t)
            ih = s0 + int(np.argmax(h[s0:t]))                       # 기저 고점일
            row["w30"] = h[t - 30:t].max() / l[t - 30:t].min() - 1
            bp = vbp.bp_cup(s_, t)
            row["cup"] = bool(bp is not None and c[t] > bp >= c[t - 1])
            # 9.123
            if eq is not None and eq[t] > 0 and eq[ih] > 0:
                row["pbr_ratio"] = (c[t] / eq[t]) / (c[ih] / eq[ih])
            if ni is not None and np.isfinite(ni[t]) and np.isfinite(ni[ih]):
                row["ni_grow"] = bool(ni[t] > 0 and ni[t] > ni[ih])
                if ni[t] > 0 and ni[ih] > 0:
                    row["per_ratio"] = (c[t] / ni[t]) / (c[ih] / ni[ih])
            # 9.124
            if ot is not None:
                known = ot[ot.rcept <= b.index[t]]
                if not known.empty:
                    k = int(known.index.max())
                    rd = known.at[k, "rcept"]
                    row["days_since_filing"] = int(t - b.index.searchsorted(rd))
                    cur, prev = known.at[k, "value"], known["value"].get(k - 4)
                    if pd.notna(cur) and prev is not None and pd.notna(prev):
                        row["op_good"] = bool(cur > 0 and (prev <= 0 or cur / prev - 1 >= 0.20))
            # 9.125
            ed = evs.get(code)
            for W in (90, 180, 365):
                for D in (0.10, 0.15, 0.20):
                    hit = False
                    if ed is not None:
                        lo_d, hi_d = dates[max(0, t - W)], dates[t - 30]
                        for x in ed[(ed >= lo_d) & (ed <= hi_d)]:
                            j = int(b.index.searchsorted(x))
                            if j < t and l[j:t].min() <= c[j] * (1 - D):
                                hit = True
                                break
                    row[f"oh_{W}_{int(D * 100)}"] = hit
            info[i] = row
    d = d.join(pd.DataFrame.from_dict(info, orient="index"))
    d.to_csv(results_dir() / "fundamental_breakout_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    excl = lambda q: q[1] > 0 or q[2] < 0
    cut = d.R.quantile(0.99)

    def comp(a, b_, ci=True):
        if ci:
            o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng) if len(per(a, OLD, SPLIT)) >= 30 else (np.nan,) * 3
            r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng) if len(per(a, SPLIT, END)) >= 30 else (np.nan,) * 3
        else:
            o_ = (float(per(a, OLD, SPLIT).R.mean() - per(b_, OLD, SPLIT).R.mean()),)
            r2 = (float(per(a, SPLIT, END).R.mean() - per(b_, SPLIT, END).R.mean()),)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        return o_, r2, h1, h2

    def judge(mask_fn, base_mask=None, variants=()):
        x = d if base_mask is None else d[base_mask(d)]
        a, b_ = x[mask_fn(x)], x[~mask_fn(x)]
        o_, r2, h1, h2 = comp(a, b_)
        if not (np.isfinite(o_[0]) and np.isfinite(r2[0])):
            v = "표본 부족"
        elif abs(r2[0]) >= T and abs(o_[0]) >= T and np.sign(o_[0]) == np.sign(r2[0]) and excl(o_) and excl(r2):
            v = "검증됨"
        elif abs(r2[0]) >= T and excl(r2) and np.sign(h1) == np.sign(h2) == np.sign(r2[0]):
            v = "최근경향"
        else:
            v = "아님"
        sign = np.sign(r2[0]) if np.isfinite(r2[0]) else 0
        var_ok = []
        for vf in variants:
            oo, rr_, *_ = comp(x[vf(x)], x[~vf(x)], ci=False)
            var_ok.append(bool(np.sign(oo[0]) == np.sign(rr_[0]) == sign))
        xt = x[x.R <= cut]
        ot, rt, *_ = comp(xt[mask_fn(xt)], xt[~mask_fn(xt)], ci=False)
        ctrl = []
        for nm, cm in (("넓은 박스", lambda z: z.w30 > WIDE), ("좁은 박스", lambda z: z.w30 <= WIDE), ("컵앤핸들 아님", lambda z: ~z.cup.fillna(False).astype(bool))):
            y = x[cm(x)]
            oc, rc, *_ = comp(y[mask_fn(y)], y[~mask_fn(y)], ci=False)
            ctrl.append((nm, round(oc[0], 2), round(rc[0], 2)))
        chip = v != "아님" and v != "표본 부족" and all(var_ok) and np.sign(ot[0]) == np.sign(rt[0]) == sign and \
            all(np.sign(a_) == np.sign(b2) == sign for _, a_, b2 in ctrl)
        desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                          "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                          "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None}
        return {"충족": desc(a), "나머지": desc(b_), "차이 앞 [CI]": [round(q, 2) for q in o_], "차이 최근 [CI]": [round(q, 2) for q in r2],
                "반쪽": [round(h1, 2), round(h2, 2)], "판정": v, "DOE 같은 방향": var_ok,
                "상위 1% 뺀 앞 / 최근": [round(ot[0], 2), round(rt[0], 2)], "통제(앞 / 최근)": ctrl, "화면 반영 후보": bool(chip)}

    has_pbr = lambda z: z.pbr_ratio.notna()
    res = {"사건": len(d)}
    res["9.123 밸류에이션 리셋(PBR ≤ 0.7배)"] = judge(lambda z: z.pbr_ratio <= 0.7, has_pbr,
                                                 [lambda z: z.pbr_ratio <= 0.8, lambda z: z.pbr_ratio <= 0.6])
    res["9.123 함정 통제: 순이익 증가 묶음 안"] = judge(lambda z: z.pbr_ratio <= 0.7, lambda z: z.pbr_ratio.notna() & (z.ni_grow == True))
    res["9.123 서술: PER ≤ 0.7배"] = judge(lambda z: z.per_ratio <= 0.7, lambda z: z.per_ratio.notna())
    near = lambda k: (lambda z: (z.days_since_filing <= k) & (z.op_good == True))
    has_f = lambda z: z.days_since_filing.notna() & z.op_good.notna()
    res["9.124 실적 좋은 공시 0–5일 안 돌파 − 공시 창 밖"] = judge(near(5), lambda z: has_f(z) & ((z.days_since_filing <= 5) & (z.op_good == True) | (z.days_since_filing > 10)),
                                                         [near(3), near(10)])
    res["9.124 서술: 공시 창 안 실적 좋음 − 나쁨"] = judge(lambda z: z.op_good == True, lambda z: has_f(z) & (z.days_since_filing <= 5))
    res["9.125 오버행 소화(30–180일 · −15%)"] = judge(lambda z: z["oh_180_15"] == True, None,
                                                  [lambda z, W=W, D=D: z[f"oh_{W}_{D}"] == True for W in (90, 180, 365) for D in (10, 15, 20) if (W, D) != (180, 15)])
    (results_dir() / "fundamental_breakout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
