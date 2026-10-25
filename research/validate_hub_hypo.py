"""9.287 – 9.289 사용자 가설 3개(VM-Hub 요청 4) — docs/검증/05_장세.md 사전 등록 그대로. 비용 왕복 0.25%.

  G1 극단 갭 되돌림: 미국 QQQ · SOXX ±a% + 국내 시가 갭 ±g% → 시가 반대 매매, 종가 청산(KODEX 200 · 대장주)
  G2 미국 핵심 기업 시간외 급변(다음날 미국 시가 갭 ±5%, 대용) → 국내 2차 벤더 바스켓 K 시가 → K · K+2 종가
  G3 VIX 피크아웃(20일 +2σ 또는 ≥ 30 → 안쪽 재진입) → KODEX 200 10 · 20일

  python research/validate_hub_hypo.py   → results/hub_hypo.json · hub_hypo_cells.csv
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

import validate_hub_themes2 as v2
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_hub_themes import GLOBAL, HUB, theme_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

COST = 0.25
START = pd.Timestamp("2016-01-01")
MIN_EV = 20
REGS = ("상승장", "횡보·전환", "하락장")


def us_bars(tk: str) -> pd.DataFrame:
    f = sorted(p for p in (GLOBAL / "data").glob(f"*/{tk}.csv") if p.parent.name.startswith("us_"))[0]   # for_core 는 형식이 다름
    x = pd.read_csv(f, dtype={"date": str})
    x["date"] = pd.to_datetime(x["date"], format="%Y%m%d")
    return x.drop_duplicates("date").set_index("date").sort_index()


def kr(code: str, cal) -> pd.DataFrame:
    b = load_bars(LONG_HISTORY, code)
    return b[b.open > 0].reindex(cal)


def next_k(cal, D):
    k = cal.searchsorted(D, side="right")
    return k if k < len(cal) else None


def cell(cid: str, x: pd.DataFrame, base: float | None = None, raw: pd.Series | None = None, cost: bool = True) -> dict:
    x = x.dropna(subset=["R"])
    if len(x) < MIN_EV:
        c = {"칸": cid, "n": int(len(x)), "판정": "판단 불가", "반대 방향 판정": "판단 불가", "p": None, "us": False, "note": ""}
        v2.CELLS.append(c)
        return c
    c = v2.cell(cid, x, False, base)
    if raw is not None:
        c["비용 전 평균"] = round(float(raw.mean()), 3)
    if raw is not None and cost and c["판정"] != "표본 부족":    # 반대 매매도 비용을 낸다(−R 이면 비용이 더해짐)
        jo = judge(x.assign(R=-raw.loc[x.index] - COST)[["code", "entry_date", "R"]], v2.RNG)
        c["반대 방향 판정"] = jo.get("판정")
        c["반대 매매 R 앞 / 최근"] = [jo.get("R 앞"), jo.get("R 최근")]
    return c


# ── G1 ─────────────────────────────────────────────────────
def g1(cal, reg) -> dict:
    q, s = us_bars("QQQ").close.pct_change() * 100, us_bars("SOXX").close.pct_change() * 100
    us = pd.DataFrame({"q": q, "s": s}).dropna(how="all")
    up = us.max(axis=1)
    dn = us.min(axis=1)
    k2 = kr("069500", cal)
    ld = [kr(c, cal) for c in ("005930", "000660")]
    assets = {"KODEX 200": (k2.open / k2.close.shift(1) - 1, k2.close / k2.open - 1),
              "대장주(삼성 · 하이닉스)": (sum(b.open / b.close.shift(1) - 1 for b in ld) / 2, sum(b.close / b.open - 1 for b in ld) / 2)}
    res = {}
    for an, (gap, oc) in assets.items():
        gap, oc = gap * 100, oc * 100
        allo = oc.loc[START:].dropna()
        for a in (2, 2.5, 3):
            for g in (1, 1.5, 2):
                for side in ("상승", "하락"):
                    rows = []
                    for D in us.index:
                        hit = (up[D] >= a) if side == "상승" else (dn[D] <= -a)
                        if not hit:
                            continue
                        k = next_k(cal, D)
                        if k is None:
                            continue
                        K = cal[k]
                        gv = gap.iloc[k]
                        if pd.isna(gv) or (side == "상승" and gv < g) or (side == "하락" and gv > -g):
                            continue
                        sg = -1 if side == "상승" else 1
                        rows.append({"code": an, "entry_date": K, "raw": sg * oc.iloc[k], "reg": reg.get(cal[k - 1])})
                    x = pd.DataFrame(rows, columns=["code", "entry_date", "raw", "reg"]).drop_duplicates("entry_date")
                    x = x[x.entry_date >= START]
                    x["R"] = x.raw - COST
                    base = float((allo < 0).mean() if side == "상승" else (allo > 0).mean())
                    key = f"G1 {an} · 미국 {'+' if side == '상승' else '−'}{a}% · 갭 {'+' if side == '상승' else '−'}{g}%"
                    c = cell(key, x, base, x.raw)
                    c["평소 비용 전 평균"] = round(float(-allo.mean() if side == "상승" else allo.mean()), 3)
                    if a == 2.5 and g == 1.5:
                        c["장세"] = {rg: {"n": int((x.reg == rg).sum()), "R": round(float(x[x.reg == rg].R.mean()), 3) if (x.reg == rg).any() else None}
                                   for rg in REGS}
                    res[key] = c
    print("G1", {k: (v["n"], v.get("비용 전 평균"), v.get("R 앞"), v.get("R 최근"), v["판정"]) for k, v in res.items()}, flush=True)
    return res


# ── G2 ─────────────────────────────────────────────────────
def group_frames(names: list[str], cal) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tc = theme_codes()
    codes = sorted({c for n in names for c in tc[n][0]})
    C, O, V = {}, {}, {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        if b is None:
            continue
        b = b[b.open > 0].reindex(cal)
        C[c], O[c], V[c] = b.close, b.open, b.volume
    return pd.DataFrame(C), pd.DataFrame(O), pd.DataFrame(V)


def g2(cal, reg) -> dict:
    k200 = None
    kq = kr("229200", cal)
    res = {}
    specs = {"반도체(MU · NVDA)": (["MU", "NVDA"], ["반도체", "반도체 소부장"], ["005930", "000660"], {"042700"}, "bottom20"),
             "2차전지(TSLA)": (["TSLA"], ["2차전지"], ["373220"], set(), "drop_top2"),
             "IT(AAPL)": (["AAPL"], ["IT"], None, set(), "drop_top2")}
    for nm, (tks, groups, first, excl, rule) in specs.items():
        C, O, V = group_frames(groups, cal)
        tv = (C * V).rolling(20, min_periods=10).mean().shift(1)
        rows = []
        for tk in tks:
            b = us_bars(tk)
            gap = (b.open.shift(-1) / b.close - 1) * 100                       # D+1 미국 시가 ÷ D 종가 (사후 정보 — 사전 등록 한계)
            for D in gap.index[gap.abs() >= 5]:
                k = next_k(cal, D)
                if k is not None and k + 2 < len(cal):
                    rows.append({"k": k, "dir": int(np.sign(gap[D])), "tk": tk})
        ev = pd.DataFrame(rows)
        ev = ev.groupby("k").agg(dir=("dir", lambda s: s.iloc[0] if s.nunique() == 1 else 0), tk=("tk", "first")).reset_index()
        ev = ev[ev.dir != 0]
        out = []
        for _, e in ev.iterrows():
            k = int(e.k)
            K = cal[k]
            if K < START:
                continue
            t = tv.iloc[k].dropna()
            if first is None:
                f1 = list(t.nlargest(2).index)
                pool = [c for c in t.index if c not in f1 and c not in excl]
            else:
                f1 = first
                pool = [c for c in t.index if c not in set(first) | excl]
                if rule == "drop_top2":
                    pool = [c for c in pool if c not in set(t.drop(index=[c for c in first if c in t.index], errors="ignore").nlargest(2).index)]
            sec = list(t[pool].nsmallest(20).index) if rule == "bottom20" else pool
            if len(sec) < 3 or not all(c in C.columns and pd.notna(O.at[K, c]) for c in f1 if c in C.columns) or not any(c in C.columns for c in f1):
                continue
            f1 = [c for c in f1 if c in C.columns and pd.notna(O.at[K, c])]
            if not f1:
                continue
            for h, hn in ((0, "당일"), (2, "3일")):
                Kh = cal[k + h]
                r2 = ((C.loc[Kh, sec] / O.loc[K, sec]) - 1).mean() * 100
                r1 = ((C.loc[Kh, f1] / O.loc[K, f1]) - 1).mean() * 100
                rq = (kq.close.iloc[k + h] / kq.open.iloc[k] - 1) * 100
                out.append({"code": nm, "entry_date": K, "h": hn, "dir": e.dir, "abs": e.dir * r2, "vs1": e.dir * (r2 - r1),
                            "vsq": e.dir * (r2 - rq), "reg": reg.get(cal[k - 1])})
        df = pd.DataFrame(out)
        for hn in ("당일", "3일"):
            d = df[df.h == hn]
            for m, mn in (("abs", "2차 절대 − 비용"), ("vs1", "2차 − 1차"), ("vsq", "2차 − 코스닥150")):
                x = d.assign(R=d[m] - (COST if m == "abs" else 0))
                key = f"G2 {nm} · {hn} · {mn}"
                res[key] = cell(key, x, None, d[m], cost=(m == "abs"))
                res[key]["급등 · 급락 n"] = [int((d.dir > 0).sum()), int((d.dir < 0).sum())]
    print("G2", {k: (v["n"], v.get("R 앞"), v.get("R 최근"), v["판정"]) for k, v in res.items()}, flush=True)
    return res


# ── G3 ─────────────────────────────────────────────────────
def g3(cal, reg, rng) -> dict:
    m = pd.read_csv(HUB / "4_macro" / "data" / "macro_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    vix = m["VIX"].dropna()
    ma, sd = vix.rolling(20).mean(), vix.rolling(20).std()
    hot = (vix > ma + 2 * sd) | (vix >= 30)
    trig = (~hot) & hot.shift(1).rolling(10, min_periods=1).max().fillna(0).astype(bool)
    k2 = kr("069500", cal)
    o, c = k2.open, k2.close
    mass = sorted(pd.Timestamp(x) for x in json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8")))
    ev, last = [], None
    for D in trig[trig].index:
        k = next_k(cal, D)
        if k is None or cal[k] < START or k + 21 >= len(cal) or (last is not None and k - last < 20):
            continue
        last = k
        ev.append(k)
    near = {k for k in ev if any(abs((cal[k] - mm).days) <= 7 for mm in mass)}
    res = {"사건 수": len(ev), "대량 복귀일 ±7일 겹침": len(near),
           "사건": {str(cal[k].date()): {"장세": reg.get(cal[k - 1]), "겹침": k in near} for k in ev}}
    base_i = list(range(int(cal.searchsorted(START)) + 1, len(cal) - 22))
    for entry in ("종가", "시가"):
        for h in (10, 20):
            def ret(i):
                p0 = c.iloc[i] if entry == "종가" else o.iloc[i]
                j = i + h if entry == "종가" else i + h - 1
                return (c.iloc[j] / p0 - 1) * 100
            x = pd.DataFrame({"code": "K", "entry_date": [cal[k] for k in ev], "R": [ret(k) - COST for k in ev],
                              "reg": [reg.get(cal[k - 1]) for k in ev], "near": [k in near for k in ev]})
            b = pd.DataFrame({"code": "K", "entry_date": [cal[i] for i in base_i], "R": [ret(i) - COST for i in base_i],
                              "reg": [reg.get(cal[i - 1]) for i in base_i]}).dropna()
            key = f"G3 VIX 피크아웃 · {entry} 진입 · {h}일"
            cc = cell(key, x, float((b.R > -COST).mean()))
            cc["기준선(아무 날) R"] = round(float(b.R.mean()), 3)
            cc["상승 비율 · 기준선"] = [round(float((x.R > -COST).mean()), 3), round(float((b.R > -COST).mean()), 3)]
            cc["− 기준선"] = judge_diff(x[["code", "entry_date", "R"]], b[["code", "entry_date", "R"]], rng) if len(x) >= 5 else None
            cc["겹치지 않는 사건"] = {"n": int((~x.near).sum()), "R": round(float(x[~x.near].R.mean()), 3) if (~x.near).any() else None}
            cc["장세"] = {rg: {"n": int((x.reg == rg).sum()), "R": round(float(x[x.reg == rg].R.mean()), 3) if (x.reg == rg).any() else None,
                             "기준선 R": round(float(b[b.reg == rg].R.mean()), 3)} for rg in REGS}
            res[key] = cc
            d = cc["− 기준선"] or {}
            print("G3", key, cc["n"], cc.get("R 앞"), cc.get("R 최근"), cc["판정"], "| 기준선", cc["기준선(아무 날) R"], "| 차이", d.get("앞"), d.get("최근"),
                  d.get("최근 CI"), d.get("판정"), "| 겹침 아님", cc["겹치지 않는 사건"], "| 장세", cc["장세"], flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    v2.CELLS.clear()
    r1 = g1(cal, reg)
    r2 = g2(cal, reg)
    r3 = g3(cal, reg, rng)
    qs = v2.bh([c["p"] for c in v2.CELLS])
    GOOD = ("검증됨", "최근경향")
    for c, q in zip(v2.CELLS, qs):
        c["q"] = q
        c["살아남음"] = bool(q is not None and q <= 0.10 and (c["판정"] in GOOD or c["반대 방향 판정"] in GOOD))
    pd.DataFrame(v2.CELLS).to_csv(results_dir() / "hub_hypo_cells.csv", index=False, encoding="utf-8-sig")
    res = {"9.287 G1": r1, "9.288 G2": r2, "9.289 G3": r3, "살아남은 칸": [c for c in v2.CELLS if c["살아남음"]]}
    (results_dir() / "hub_hypo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("칸", len(v2.CELLS), "살아남음", sum(c["살아남음"] for c in v2.CELLS))
    for c in v2.CELLS:
        if c["살아남음"]:
            print("  ", c["칸"], c["n"], c.get("R 앞"), c.get("R 최근"), c.get("최근 CI"), c["판정"], c["반대 방향 판정"], c["q"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
