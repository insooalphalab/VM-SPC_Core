"""9.262 VI 대리 지표(장중 −10%) · 9.263 시장 폭 바닥 탈출(신고가 − 신저가 · ADR) — docs/검증/05_장세.md 사전 등록 그대로.
(사전 등록의 파일명 validate_vi_proxy.py · validate_breadth_turn.py 를 한 파일로 묶음)

  python research/validate_vi_breadth.py   → results/vi_proxy.json · results/breadth_turn.json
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

from rejudge_top_rules import judge, judge_diff
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import START, clean
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

REGS = ("전체", "상승장", "횡보·전환", "하락장")


def frame():
    cl, lo, hi = {}, {}, {}
    for c in validation_codes():
        b = load_bars(LONG_HISTORY, c)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        cl[c], lo[c], hi[c] = b["close"], b["low"], b["high"]
    C = pd.DataFrame(cl).sort_index()
    return C, pd.DataFrame(lo).reindex(C.index), pd.DataFrame(hi).reindex(C.index)


def fr(x, col):
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x[col]}).dropna(subset=["R"])


def vi(rng, reg, C, L, kr) -> dict:
    prev = C.shift(1)
    drop = L / prev - 1
    cnt = (drop <= -0.10).sum(axis=1)
    f1 = (C.shift(-1) / C - 1)
    f5 = (C.shift(-5) / C - 1)
    ex1 = f1.sub(f1.mean(axis=1), axis=0) * 100
    ex5 = f5.sub(f5.mean(axis=1), axis=0) * 100
    rec = (C - L) / (prev - L)
    idx = C.index
    rows = []
    for i, d in enumerate(idx):
        if d < START or i + 6 >= len(idx):
            continue
        dr = drop.iloc[i]
        hit = dr[dr <= -0.10].index
        near = dr[(dr <= -0.05) & (dr > -0.10)].index
        kind = "B 무더기" if cnt.iloc[i] >= 30 else ("A 개별" if kr.get(d, np.nan) >= -0.005 else None)
        if kind is None:
            continue
        for grp, codes in (("사건", hit), ("대조", near)):
            for c in codes:
                rows.append({"code": c, "entry_date": idx[i + 1], "date": d, "reg": reg.get(d), "kind": kind, "grp": grp,
                             "rec": rec.iloc[i][c], "ex1": ex1.iloc[i][c], "ex5": ex5.iloc[i][c]})
    d = pd.DataFrame(rows)
    res = {"무더기 날 수": int(d[d.kind == "B 무더기"].date.nunique())}
    import json as _j
    mass = {pd.Timestamp(x) for x in _j.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8"))}
    bd = sorted(d[d.kind == "B 무더기"].date.unique())
    res["무더기 날 중 5일 안 대량 복귀일"] = int(sum(any(0 <= (m - pd.Timestamp(x)).days <= 7 for m in mass) for x in bd))
    for kind in ("A 개별", "B 무더기"):
        for rg in REGS:
            x = d[(d.kind == kind) & ((d.reg == rg) if rg != "전체" else pd.Series(True, index=d.index))]
            a, b = x[x.grp == "사건"], x[x.grp == "대조"]
            cell = {"n 사건 / 대조": [int(len(a)), int(len(b))], "당일 회복률 중앙 사건 / 대조": [round(float(a.rec.median()), 3), round(float(b.rec.median()), 3)],
                    "다음날 초과 사건 / 대조": [round(float(a.ex1.mean()), 2), round(float(b.ex1.mean()), 2)],
                    "5일 사건": judge(fr(a, "ex5"), rng), "5일 사건 − 대조": judge_diff(fr(a, "ex5"), fr(b, "ex5"), rng),
                    "다음날 사건 − 대조": judge_diff(fr(a, "ex1"), fr(b, "ex1"), rng)}
            res[f"{kind} | {rg}"] = cell
            j, dd = cell["5일 사건"], cell["5일 사건 − 대조"]
            print("9.262", kind, rg, cell["n 사건 / 대조"], "회복", cell["당일 회복률 중앙 사건 / 대조"], "다음날", cell["다음날 초과 사건 / 대조"],
                  "| 5일", j.get("R 앞"), j.get("R 최근"), j.get("최근 CI"), j.get("판정"), "| −대조", dd["앞"], dd["최근"], dd["최근 CI"], dd["판정"], flush=True)
    print("무더기 날", res["무더기 날 수"], "그중 7일 안 대량 복귀일", res["무더기 날 중 5일 안 대량 복귀일"], flush=True)
    return res


def breadth(rng, reg, C, H, L, k) -> dict:
    idx = C.index
    hi52 = H.rolling(250, min_periods=200).max().shift(1)
    lo52 = L.rolling(250, min_periods=200).min().shift(1)
    valid = hi52.notna()
    n = valid.sum(axis=1).replace(0, np.nan)
    nhnl = ((C > hi52).sum(axis=1) - (C < lo52).sum(axis=1)) / n
    r = C.pct_change()
    adr = (r > 0).sum(axis=1).rolling(20).sum() / (r < 0).sum(axis=1).rolling(20).sum() * 100
    o, c = k["open"].reindex(idx), k["close"].reindex(idx)
    import json as _j
    mass = sorted(pd.Timestamp(x) for x in _j.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8")))
    nh5 = nhnl.rolling(5).mean()
    sigs = {f"N 신고가−신저가 ≤ {t}": (nhnl.rolling(20).min() <= t) & (nh5 > -0.05) & (nh5.shift(1) <= -0.05) for t in (-0.20, -0.15, -0.30)}
    sigs["A ADR20 ≤ 75 → 80"] = (adr.rolling(20).min() <= 75) & (adr >= 80) & (adr.shift(1) < 80)
    base_i = [i for i in range(int(idx.searchsorted(START)), len(idx) - 21)]
    res = {"NHNL 분포(5 · 50 · 95%)": [round(float(nhnl.quantile(q)), 3) for q in (0.05, 0.5, 0.95)], "ADR20 분포": [round(float(adr.quantile(q)), 1) for q in (0.05, 0.5, 0.95)]}
    for nm, s in sigs.items():
        ev, last = [], -10 ** 9
        for i in np.flatnonzero(s.fillna(False).to_numpy()):
            if idx[i] < START or i + 21 >= len(idx) or i - last < 20:
                continue
            last = i
            ev.append(i + 1)
        cell = {"사건 수": len(ev), "사건일": [str(idx[i - 1].date()) for i in ev]}
        for h in (20, 10):
            rk = [(c.iloc[i + h - 1] / o.iloc[i] - 1) * 100 for i in ev]
            bk = [(c.iloc[i + h - 1] / o.iloc[i] - 1) * 100 for i in base_i]
            fa = pd.DataFrame({"code": "K", "entry_date": [idx[i] for i in ev], "sp": 1.0, "R": rk}).dropna()
            fb = pd.DataFrame({"code": "K", "entry_date": [idx[i] for i in base_i], "sp": 1.0, "R": bk}).dropna()
            cell[f"{h}일"] = {"사건 평균%": round(float(np.nanmean(rk)), 2) if ev else None, "상승 비율": round(float(np.nanmean(np.array(rk) > 0)), 2) if ev else None,
                             "기준선%": round(float(np.nanmean(bk)), 2), "− 기준선": judge_diff(fa, fb, rng) if len(ev) >= 5 else None}
        near = [i for i in ev if any(abs((idx[i] - m).days) <= 7 for m in mass)]
        sep = [i for i in ev if i not in near]
        cell["대량 복귀일 겹침"] = len(near)
        cell["겹치지 않는 사건 20일 평균%"] = round(float(np.mean([(c.iloc[i + 19] / o.iloc[i] - 1) * 100 for i in sep])), 2) if sep else None
        cell["장세"] = pd.Series([reg.get(idx[i - 1]) for i in ev]).value_counts().to_dict()
        res[nm] = cell
        d2 = cell["20일"]["− 기준선"] or {}
        print("9.263", nm, "사건", len(ev), "20일", cell["20일"]["사건 평균%"], "상승", cell["20일"]["상승 비율"], "기준", cell["20일"]["기준선%"],
              "| 차이", d2.get("앞"), d2.get("최근"), d2.get("최근 CI"), d2.get("판정"), "| 겹침", len(near), "겹치지 않은", cell["겹치지 않는 사건 20일 평균%"], cell["장세"], flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    C, L, H = frame()
    k = load_bars(LONG_HISTORY, "069500")
    kr = k["close"].pct_change()
    (results_dir() / "vi_proxy.json").write_text(json.dumps(vi(rng, reg, C, L, kr), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (results_dir() / "breadth_turn.json").write_text(json.dumps(breadth(rng, reg, C, H, L, k), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
