"""자사주 매입 결정 × 가짜 이탈 — docs/검증/03_가짜이탈.md 9.127 사전 등록 그대로.

  python research/validate_fail_buyback.py   → results/fail_buyback.json  (먼저 validate_fail_refined.py · validate_fail_fundamental.py)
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

import validate_rebreakout as vr
from build_winrate_table import pf
from client import dart_dir
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

SPLIT, HALF, END, OLD = pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2000-01-01")
T = 0.15


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "fail_fundamental_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    ev = pd.read_csv(dart_dir() / "events.csv", dtype={"stock_code": str, "rcept_dt": str})
    nm = ev.report_nm.str.replace(r"\s+", "", regex=True)
    ev = ev[(ev["type"] == "buyback") & ~nm.str.contains("해지|처분|연장")].assign(dt=lambda z: pd.to_datetime(z.rcept_dt, format="%Y%m%d"))
    bb = {c: g.dt.sort_values().to_numpy() for c, g in ev.groupby("stock_code")}
    out = []
    for code, g in d.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        idx = b.index
        ds = bb.get(code, np.array([], dtype="datetime64[ns]"))
        for i, x in g.iterrows():
            e = int(idx.searchsorted(x.entry_date))
            r, bk = e - 1, e - 1 - int(x.stay)
            lo20, lo60 = idx[max(0, bk - 20)], idx[max(0, bk - 60)]
            hit20 = bool(((ds >= lo20) & (ds <= idx[r])).any()) if len(ds) else False
            hit60 = bool(((ds >= lo60) & (ds <= idx[r])).any()) if len(ds) else False
            out.append((i, hit20, hit60))
    f = pd.DataFrame(out, columns=["i", "bb20", "bb60"]).set_index("i")
    d = d.join(f)
    d.to_csv(results_dir() / "fail_buyback_events.csv", index=False)
    per = lambda z, lo, hi: z[(z.entry_date >= lo) & (z.entry_date < hi)]
    excl = lambda q: q[1] > 0 or q[2] < 0
    desc = lambda g: {"건수 앞/최근": [len(per(g, OLD, SPLIT)), len(per(g, SPLIT, END))],
                      "R 앞 / 최근": [round(float(per(g, OLD, SPLIT).R.mean()), 2), round(float(per(g, SPLIT, END).R.mean()), 2)],
                      "승률": round(float((g.R > 0).mean()), 3) if len(g) else None, "수익 배수": pf(g.R) if len(g) else None}

    def comp(a, b_):
        ok = min(len(per(a, OLD, SPLIT)), len(per(a, SPLIT, END))) >= 30
        o_ = vr.diff_ci(per(a, OLD, SPLIT), per(b_, OLD, SPLIT), rng) if ok else (float(per(a, OLD, SPLIT).R.mean() - per(b_, OLD, SPLIT).R.mean()), np.nan, np.nan)
        r2 = vr.diff_ci(per(a, SPLIT, END), per(b_, SPLIT, END), rng) if ok else (float(per(a, SPLIT, END).R.mean() - per(b_, SPLIT, END).R.mean()), np.nan, np.nan)
        h1 = float(per(a, SPLIT, HALF).R.mean() - per(b_, SPLIT, HALF).R.mean())
        h2 = float(per(a, HALF, END).R.mean() - per(b_, HALF, END).R.mean())
        if not ok:
            v = "표본 부족(방향: " + ("같음" if np.sign(o_[0]) == np.sign(r2[0]) else "엇갈림") + ")"
        elif abs(r2[0]) >= T and abs(o_[0]) >= T and np.sign(o_[0]) == np.sign(r2[0]) and excl(o_) and excl(r2):
            v = "검증됨"
        elif abs(r2[0]) >= T and excl(r2) and np.sign(h1) == np.sign(h2) == np.sign(r2[0]):
            v = "최근경향"
        else:
            v = "아님"
        return {"차이 앞 [CI]": [round(q, 2) for q in o_], "차이 최근 [CI]": [round(q, 2) for q in r2], "반쪽": [round(h1, 2), round(h2, 2)], "판정": v}

    res = {"사건": len(d), "자사주 있음(20일)": int(d.bb20.sum())}
    for nm_, x in (("주: 횡보·전환 + 하락장", d[d.reg.isin(["횡보·전환", "하락장"])]), ("서술: 횡보·전환", d[d.reg == "횡보·전환"]),
                   ("서술: 하락장", d[d.reg == "하락장"]), ("서술: 상승장", d[d.reg == "상승장"])):
        res[nm_] = {"있음": desc(x[x.bb20]), "없음": desc(x[~x.bb20]), "있음 − 없음": comp(x[x.bb20], x[~x.bb20]),
                    "서술: 60일 창": comp(x[x.bb60], x[~x.bb60]),
                    "겹침: PBR 하단 안 / 밖": [comp(x[x.bb20 & (x.pbr_low == 1)], x[~x.bb20 & (x.pbr_low == 1)])["차이 최근 [CI]"][0],
                                          comp(x[x.bb20 & (x.pbr_low == 0)], x[~x.bb20 & (x.pbr_low == 0)])["차이 최근 [CI]"][0]]}
    (results_dir() / "fail_buyback.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
