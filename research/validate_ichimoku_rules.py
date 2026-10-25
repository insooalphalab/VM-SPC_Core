"""9.314 일목균형표 × 현행 규칙(상승장 돌파 · 대량 복귀일 가짜 이탈) — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_ichimoku_rules.py   → results/ichimoku_rules.json · ichimoku_rules_cells.csv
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
from rejudge_top_rules import judge_diff, pf
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_ichimoku_confluence import first, parts, weekly_ok
from validate_recover_sector import load_events
from validate_take_profit_g2 import COST, MA, sim
from validate_trendlines import dedup, diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
CTRL = 0.03
NEAR = 5


def state(b: pd.DataFrame):
    """요소 개수(0 – 5)와 구름 위 여부 — 날짜별 배열."""
    h, l, c = (b[k].to_numpy(float) for k in ("high", "low", "close"))
    tk, kj, top, a, b52, c26 = parts(h, l, c)
    wk = weekly_ok(b)
    ok = ~(np.isnan(tk) | np.isnan(kj) | np.isnan(top) | np.isnan(b52) | np.isnan(c26) | np.isnan(wk))
    with np.errstate(invalid="ignore"):
        cs = [tk > kj, c > top, a > b52, c > c26, wk == 1]
    return ok, sum(x.astype(int) for x in cs), cs[1], cs


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    A = pd.read_csv(results_dir() / "entry_trigger_events_rs.csv", parse_dates=["entry_date"], dtype={"code": str})
    A = A[A.trig == "A 박스 돌파"].copy()
    A["code"] = A.code.str.zfill(6)
    B = load_events()
    B = B[B.ns >= 20].copy()
    codes = sorted(set(validation_codes()) | set(A.code) | set(B.code))
    a_rows, b_rows, h_rows = [], [], []
    for code in codes:
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = b[(b[["open", "high", "low", "close"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        ok, cnt, above, _ = state(b)
        a_pos = []
        ga = A[A.code == code]
        if len(ga):
            tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
            atr = pd.Series(tr).rolling(14).mean().to_numpy()
            ma = pd.Series(c).rolling(MA).mean().to_numpy()
            for d in ga.entry_date:
                e = int(idx.searchsorted(d))
                if e >= n or e < 1 or idx[e] != d:
                    continue
                a_pos.append(e - 1)
                stop = c[e - 1] - atr[e - 1]
                sp = max(1 - stop / o[e], 0.01)
                ret, hold = sim(o, h, l, c, ma, e, stop, False)
                if ok[e - 1]:
                    a_rows.append({"code": code, "entry_date": d, "R": (ret - COST) / sp, "net": ret - COST,
                                   "cnt": int(cnt[e - 1]), "above": bool(above[e - 1])})
        for _, r in B[B.code == code].iterrows():
            t = int(idx.searchsorted(r.rec_date))
            if t < n and idx[t] == r.rec_date and ok[t]:
                b_rows.append({"code": code, "entry_date": r.entry_date, "R": r.R, "reg": r.reg,
                               "cnt": int(cnt[t]), "above": bool(above[t])})
        if code not in set(validation_codes()):
            continue
        a_arr = np.array(a_pos, dtype=int)

        def ret(e):
            if e >= n or not o[e] > 0 or e + 59 >= n:
                return None
            return {f"r{H}": (c[e + H - 1] / o[e] - 1) * 100 for H in (20, 60)}
        full = dedup(first(cnt == 5, ok))
        for t in np.where(full)[0]:
            if idx[t] >= START and (r := ret(t + 1)):
                near = bool(len(a_arr) and np.abs(a_arr - t).min() <= NEAR)
                h_rows.append({"kind": "H1", "near": near, "code": code, "entry_date": idx[t + 1], **r})
        for t in np.where(rng.random(n) < CTRL)[0]:
            if idx[t] >= START and (r := ret(t + 1)):
                h_rows.append({"kind": "ct", "near": False, "code": code, "entry_date": idx[t + 1], **r})
    a, bd, hd = pd.DataFrame(a_rows), pd.DataFrame(b_rows), pd.DataFrame(h_rows)
    hd["reg"] = reg.reindex(pd.DatetimeIndex(hd.entry_date), method="pad").to_numpy()
    hd = hd[hd.reg == "상승장"]

    ns = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    mr = lambda x, col="R": [round(float(x[x.entry_date < m.SPLIT][col].mean()), 2) if len(x) else None,
                             round(float(x[x.entry_date >= m.SPLIT][col].mean()), 2) if len(x) else None]
    cells = []

    def cell(name, x, y, col="R"):
        c_ = {"칸": name, "n 앞/최근": [ns(x), ns(y)], "평균 앞/최근": [mr(x, col), mr(y, col)]}
        if ns(x)[1] < 30 or ns(y)[1] < 30:
            c_.update({"판정": "표본 부족", "p": None})
        else:
            x2, y2 = x.assign(R=x[col]), y.assign(R=y[col])
            j = judge_diff(x2[["code", "entry_date", "R"]], y2[["code", "entry_date", "R"]], rng)
            c_.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
            c_.update({"판정": j["판정"], "p": diff_p(x2[["entry_date", "R"]], y2[["entry_date", "R"]], rng)})
        cells.append(c_)

    cell("1 A 돌파: 완전 일치(5) − 나머지", a[a.cnt == 5], a[a.cnt < 5])
    cell("2 A 돌파: 구름 위 − 구름 아래 · 안", a[a.above], a[~a.above])
    h1o, ct = hd[(hd.kind == "H1") & ~hd.near], hd[hd.kind == "ct"]
    cell("3 돌파와 안 겹친 일목 완전 일치 − 대조 20일(%)", h1o, ct, "r20")
    cell("4 같은 칸 60일(%)", h1o, ct, "r60")
    for rg, lab in (("횡보·전환", "B1"), ("하락장", "B2")):
        x = bd[bd.reg == rg]
        cell(f"{'5' if lab == 'B1' else '6'} {lab} {rg} 가짜 이탈: 요소 ≤1 − ≥3", x[x.cnt <= 1], x[x.cnt >= 3])
    for rg, lab in (("횡보·전환", "B1"), ("하락장", "B2")):
        x = bd[bd.reg == rg]
        cell(f"{'7' if lab == 'B1' else '8'} {lab} {rg} 가짜 이탈: 구름 아래 · 안 − 구름 위", x[~x.above], x[x.above])
    for r, q in zip(cells, bh([x["p"] for x in cells])):
        r["q"] = q

    def by_cnt(x):
        return {str(k): {"n": ns(g), "R 앞/최근": mr(g), "승률 최근": round(float((g[g.entry_date >= m.SPLIT].R > 0).mean()), 2) if ns(g)[1] else None,
                         "수익 배수 최근": pf(g[g.entry_date >= m.SPLIT].R) if ns(g)[1] else None} for k, g in x.groupby("cnt")}
    h1 = hd[hd.kind == "H1"]
    desc = {"A 개수별": by_cnt(a), "A 구름 위 비율": round(float(a.above.mean()), 3), "A 건수": int(len(a)),
            "일목 완전 일치(상승장) 중 돌파와 ±5일 겹침 비율": round(float(h1.near.mean()), 3),
            "겹친 완전 일치 20 · 60일 앞/최근": [mr(h1[h1.near], "r20"), mr(h1[h1.near], "r60")],
            "B1 개수별": by_cnt(bd[bd.reg == "횡보·전환"]), "B2 개수별": by_cnt(bd[bd.reg == "하락장"]),
            "B 구름 위 비율 B1/B2": [round(float(bd[bd.reg == "횡보·전환"].above.mean()), 3), round(float(bd[bd.reg == "하락장"].above.mean()), 3)]}
    res = {"칸": cells, "서술": desc}
    out = results_dir()
    (out / "ichimoku_rules.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "ichimoku_rules_cells.csv", index=False, encoding="utf-8-sig")
    for r in cells:
        print({k: v for k, v in r.items() if k != "p"})
    print(json.dumps(desc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
