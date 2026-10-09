"""9.242 자사주 소각 결정 공시 · 9.243 CB/BW 전환(행사) 청구 시작일 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.
자료는 dart_events/collect_extra.py --retire --cbdetail 로 먼저 모은다.

  python research/validate_disclosure_events.py   → results/disclosure_events.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import re
import sys
import warnings

import numpy as np
import pandas as pd

from client import dart_dir
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_factor_shape import panel
from validate_fail_doe_market import START
from v2_config import results_dir

REGS = ("전체", "상승장", "횡보·전환", "하락장")


class Fwd:
    """진입 위치 e(시가) → e+h−1 종가 수익률과 같은 창의 표본 평균(캐시)."""

    def __init__(self, P: dict):
        self.c, self.o = P["close"].to_numpy(), P["open"].to_numpy()
        self.idx, self.cols = P["close"].index, {k: i for i, k in enumerate(P["close"].columns)}
        self.cache: dict = {}

    def mean(self, a: int, b: int, open_entry: bool) -> float:
        key = (a, b, open_entry)
        if key not in self.cache:
            base = self.o[a] if open_entry else self.c[a]
            self.cache[key] = float(np.nanmean(self.c[b] / base - 1))
        return self.cache[key]

    def ex(self, code: str, a: int, b: int, open_entry: bool = True) -> float:
        j = self.cols.get(code)
        if j is None or a < 0 or b >= len(self.idx):
            return np.nan
        base = self.o[a, j] if open_entry else self.c[a, j]
        v = self.c[b, j] / base - 1
        return float((v - self.mean(a, b, open_entry)) * 100) if v == v else np.nan


def fr(x: pd.DataFrame, col: str, date_col: str = "entry_date") -> pd.DataFrame:
    return pd.DataFrame({"code": x.code, "entry_date": x[date_col], "sp": 1.0, "R": x[col]}).dropna(subset=["R"])


def sel(x, rg):
    return x if rg == "전체" else x[x.reg == rg]


def nxt(idx: pd.DatetimeIndex, d) -> int:
    """d 다음 거래일 위치."""
    return int(idx.searchsorted(pd.Timestamp(d), side="right"))


def show(tag, j):
    return (tag, j.get("n 앞/최근"), j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("R 최근1"), j.get("R 최근2"), j.get("판정"))


def retire(F: Fwd, reg, rng) -> dict:
    rt = pd.read_csv(dart_dir() / "retire.csv", dtype=str)
    rt = rt[rt.report_nm.str.contains("결정")]
    bb = pd.read_csv(dart_dir() / "events.csv", dtype=str)
    bb = bb[bb.type == "buyback"]
    idx = F.idx

    def build(df, spacing):
        rows = []
        for code, g in df.sort_values("rcept_dt").groupby("stock_code"):
            last = -10 ** 9
            for d in g.rcept_dt:
                e = nxt(idx, d)
                if e - last < spacing or e >= len(idx) or idx[e] < START:
                    continue
                last = e
                rows.append({"code": code, "entry_date": idx[e], "e": e, "reg": reg.get(idx[e - 1]),
                             **{f"ex{h}": F.ex(code, e, e + h - 1) for h in (20, 60, 120)}})
        return pd.DataFrame(rows)

    ev = build(rt, 60)
    rpos = {c: sorted(g.e) for c, g in ev.groupby("code")} if len(ev) else {}
    ctl = build(bb, 60)
    ctl = ctl[[not any(abs(e - r) <= 120 for r in rpos.get(c, [])) for c, e in zip(ctl.code, ctl.e)]]
    print("9.242 소각", len(ev), "단순 매입", len(ctl), "연도별 소각", ev.entry_date.dt.year.value_counts().sort_index().to_dict(), flush=True)
    res = {"소각 n": int(len(ev)), "단순 매입 n": int(len(ctl)), "연도별 소각": ev.entry_date.dt.year.value_counts().sort_index().to_dict()}
    for rg in REGS:
        x, y = sel(ev, rg), sel(ctl, rg)
        cell = {}
        for h in ("ex20", "ex60", "ex120"):
            cell[h] = {"소각": judge(fr(x, h), rng), "단순 매입": judge(fr(y, h), rng), "소각 − 단순 매입": judge_diff(fr(x, h), fr(y, h), rng)}
        res[rg] = cell
        for h in ("ex20", "ex60"):
            d = cell[h]["소각 − 단순 매입"]
            print("9.242", rg, h, show("소각", cell[h]["소각"]), show("매입", cell[h]["단순 매입"]), "| 차이", d["앞"], d["최근"], d["최근 CI"], d["판정"], flush=True)
    return res


def kdate(s) -> pd.Timestamp | None:
    m = re.findall(r"\d+", str(s))
    if len(m) >= 3:
        try:
            return pd.Timestamp(int(m[0]), int(m[1]), int(m[2]))
        except ValueError:
            return None
    return None


def cbbw(F: Fwd, reg, rng) -> dict:
    cb = pd.read_csv(dart_dir() / "cb_detail.csv", dtype={"stock_code": str})
    idx, rows = F.idx, []
    for x in cb.itertuples():
        s = kdate(x.claim_start)
        if s is None or not (x.price and x.price > 0):
            continue
        t = int(idx.searchsorted(s))                         # 휴장이면 다음 거래일
        j = F.cols.get(x.stock_code)
        if j is None or t >= len(idx) or t < 21 or idx[t] < START or t + 121 >= len(idx):
            continue
        cs = F.c[t, j]
        if cs != cs:
            continue
        rows.append({"code": x.stock_code, "kind": x.kind, "entry_date": idx[t], "reg": reg.get(idx[t]), "itm": cs >= 1.1 * x.price,
                     "pre20": F.ex(x.stock_code, t - 20, t, open_entry=False), "post20": F.ex(x.stock_code, t + 1, t + 20),
                     "post60": F.ex(x.stock_code, t + 1, t + 60), "after": F.ex(x.stock_code, t + 60, t + 120, open_entry=False)})
    ev = pd.DataFrame(rows).drop_duplicates(["code", "entry_date"])
    print("9.243 청구 시작", len(ev), "이익 구간", int(ev.itm.sum()), ev.kind.value_counts().to_dict(), flush=True)
    res = {"n": int(len(ev)), "이익 구간 n": int(ev.itm.sum())}
    for nm, m in (("이익 구간(종가 ≥ 전환가 × 1.1)", ev.itm), ("손실 구간", ~ev.itm), ("전체", ev.itm | ~ev.itm)):
        cell = {}
        for rg in REGS:
            x = sel(ev[m], rg)
            cell[rg] = {k: judge(fr(x, k), rng) for k in ("pre20", "post20", "post60", "after")}
        res[nm] = cell
        for k in ("pre20", "post20", "post60", "after"):
            print("9.243", nm, k, show("전체 장세", cell["전체"][k]), flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    F = Fwd(panel())
    res = {}
    if (dart_dir() / "retire.csv").exists():
        res["9.242 소각"] = retire(F, reg, rng)
    if (dart_dir() / "cb_detail.csv").exists():
        res["9.243 CB · BW"] = cbbw(F, reg, rng)
    (results_dir() / "disclosure_events.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
