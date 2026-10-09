"""9.195 가짜 이탈 복귀 뒤 5일선 기울기 양일 때만 매수 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_ma5_slope.py   → results/fail_ma5_slope.json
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
from rejudge_top_rules import judge, judge_diff, pf
from validate_fail_doe_market import SPLIT, clean
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HOLD = 20


def attach(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, g in ev.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None:
            continue
        b = clean(b)
        ma5 = b["close"].rolling(5).mean().to_numpy()
        o, c, idx = b["open"].to_numpy(float), b["close"].to_numpy(float), b.index
        for r in g.itertuples():
            t, e = int(idx.searchsorted(r.rec_date)), int(idx.searchsorted(r.entry_date))
            if idx[t] != r.rec_date or idx[e] != r.entry_date or t < 4 or e + HOLD > len(c):
                continue
            net20 = c[e + HOLD - 1] / o[e] - 1 - vb.COST
            rows.append((r.Index, ma5[t] - ma5[t - 1], ma5[t] - ma5[t - 3], net20))
    a = pd.DataFrame(rows, columns=["i", "s1", "s3", "net20"]).set_index("i")
    return ev.join(a, how="inner")


def stat(x: pd.DataFrame, col: str) -> dict:
    out = {}
    for pn, d in (("앞", x[x.entry_date < SPLIT]), ("최근", x[x.entry_date >= SPLIT])):
        y = d[col].dropna()
        out[pn] = {"n": int(len(y)), "평균%": round(float(y.mean() * 100), 2) if len(y) else None,
                   "승률": round(float((y > 0).mean()), 3) if len(y) else None, "PF": pf(y) if len(y) else None}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = load_events()
    ev["mass"] = ev.ns >= 20
    ev = attach(ev)
    ev["R20"] = ev.net20 / ev.sp
    print("사건", len(ev), "기울기 양 비율", round(float((ev.s1 > 0).mean()), 3), flush=True)
    sets = {"주: 횡보·전환 비대량": (ev.reg == "횡보·전환") & ~ev.mass, "하락장 비대량": (ev.reg == "하락장") & ~ev.mass,
            "횡보·전환 대량일": (ev.reg == "횡보·전환") & ev.mass}
    res = {"사건": len(ev), "집합": {}}
    keys = ["code", "entry_date", "sp"]
    for sn, m in sets.items():
        x = ev[m]
        res["집합"][sn] = {}
        for sl, col in (("1일 기울기", "s1"), ("3일 기울기(민감도)", "s3")):
            up, dn = x[x[col] > 0], x[~(x[col] > 0)]
            d = {"기울기 양 비율": round(float((x[col] > 0).mean()), 3), "건수": [int(len(up)), int(len(dn)), int(len(x))]}
            for rn, rc, nc in (("A 20일 고정", "R20", "net20"), ("B 현행 규칙", "R", "net")):
                d[rn] = {"기울기 양": {"통계": stat(up, nc), "판정": judge(up[keys + [rc]].rename(columns={rc: "R"}), rng)},
                       "나머지": {"통계": stat(dn, nc), "판정": judge(dn[keys + [rc]].rename(columns={rc: "R"}), rng)},
                       "전체": {"통계": stat(x, nc), "판정": judge(x[keys + [rc]].rename(columns={rc: "R"}), rng)}}
                if len(up) >= 60 and len(dn) >= 60:
                    d[rn]["양 − 나머지"] = judge_diff(up[keys + [rc]].rename(columns={rc: "R"}), dn[keys + [rc]].rename(columns={rc: "R"}), rng)
            res["집합"][sn][sl] = d
            print(sn, sl, d["건수"], {rn: (d[rn]["기울기 양"]["판정"].get("판정"), d[rn].get("양 − 나머지", {}).get("판정")) for rn in ("A 20일 고정", "B 현행 규칙")}, flush=True)
    (results_dir() / "fail_ma5_slope.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
