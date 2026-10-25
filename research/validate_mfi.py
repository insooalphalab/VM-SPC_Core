"""9.317 MFI(14) — 과매도 회복 · 과매수 이탈 · 다이버전스 · 현행 규칙과의 관계 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_mfi.py   → results/mfi.json · mfi_cells.csv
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
from trend_lines import pivots
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_recover_sector import load_events
from validate_rsi_corr import analyse, rsi14, verdict
from validate_take_profit_g2 import COST, MA, sim
from validate_trendlines import _mean, dedup, diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
CTRL = 0.03
SIGS = {"H1": "MFI 20 회복", "H2": "MFI 80 이탈", "H3": "강세 다이버전스", "H4": "약세 다이버전스",
        "R1": "참고 RSI 30 회복", "R2": "참고 RSI 70 이탈"}
WARN = {"H2", "H4", "R2"}


def mfi14(b: pd.DataFrame) -> np.ndarray:
    tp = (b.high + b.low + b.close) / 3
    flow = tp * b.volume
    d = tp.diff()
    pos = flow.where(d > 0, 0.0).rolling(14).sum()
    neg = flow.where(d < 0, 0.0).rolling(14).sum()
    return (100 - 100 / (1 + pos / neg.replace(0, np.nan))).where(neg > 0, 100.0).where(pos.notna()).to_numpy()


def cross_up(x, lv):
    return np.r_[False, (x[1:] > lv) & (x[:-1] <= lv)]


def cross_dn(x, lv):
    return np.r_[False, (x[1:] < lv) & (x[:-1] >= lv)]


def divergence(px, mf, piv, low: bool, n: int) -> np.ndarray:
    sig = np.zeros(n, bool)
    for a, b in zip(piv[:-1], piv[1:]):
        if b - a > 60 or b + 5 >= n or np.isnan(mf[a]) or np.isnan(mf[b]):
            continue
        if low and px[b] < px[a] and mf[b] > mf[a] and mf[a] < 40:
            sig[b + 5] = True
        if not low and px[b] > px[a] and mf[b] < mf[a] and mf[a] > 60:
            sig[b + 5] = True
    return sig


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows, mfi_by = [], {}
    A = pd.read_csv(results_dir() / "entry_trigger_events_rs.csv", parse_dates=["entry_date"], dtype={"code": str})
    A = A[A.trig == "A 박스 돌파"].copy()
    A["code"] = A.code.str.zfill(6)
    B = load_events()
    B = B[B.ns >= 20].copy()
    codes = sorted(set(validation_codes()) | set(A.code) | set(B.code))
    vset = set(validation_codes())
    a_rows, b_rows = [], []
    for code in codes:
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        mf, rs = mfi14(b), rsi14(b.close).to_numpy()
        e20 = (b.close / b.close.rolling(20).mean() - 1).to_numpy()
        e60 = (b.close / b.close.rolling(60).mean() - 1).to_numpy()
        # H5 사건표
        ga = A[A.code == code]
        if len(ga):
            tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
            atr = pd.Series(tr).rolling(14).mean().to_numpy()
            ma = pd.Series(c).rolling(MA).mean().to_numpy()
            for d in ga.entry_date:
                e = int(idx.searchsorted(d))
                if e < 1 or e >= n or idx[e] != d or np.isnan(mf[e - 1]):
                    continue
                stop = c[e - 1] - atr[e - 1]
                sp = max(1 - stop / o[e], 0.01)
                ret, _ = sim(o, h, l, c, ma, e, stop, False)
                a_rows.append({"code": code, "entry_date": d, "R": (ret - COST) / sp, "rsi": mf[e - 1], "e20": e20[e - 1], "e60": e60[e - 1]})
        for _, r in B[B.code == code].iterrows():
            t = int(idx.searchsorted(r.rec_date))
            if t < n and idx[t] == r.rec_date and not np.isnan(mf[t]):
                b_rows.append({"code": code, "entry_date": r.entry_date, "R": r.R, "reg": r.reg, "rsi": mf[t], "e20": e20[t], "e60": e60[t]})
        if code not in vset:
            continue
        sig = {"H1": cross_up(mf, 20), "H2": cross_dn(mf, 80),
               "H3": divergence(l, mf, pivots(l, 5, False), True, n), "H4": divergence(h, mf, pivots(h, 5, True), False, n),
               "R1": cross_up(rs, 30), "R2": cross_dn(rs, 70)}

        def meas(t):
            if t + 61 >= n or not o[t + 1] > 0:
                return None
            return {f"r{H}": (c[t + H] / o[t + 1] - 1) * 100 for H in (20, 60)}
        for s, mk in sig.items():
            for t in np.where(dedup(mk))[0]:
                if idx[t] >= START and (r := meas(t)):
                    rows.append({"sig": s, "code": code, "entry_date": idx[t + 1], **r})
        for t in np.where(rng.random(n) < CTRL)[0]:
            if idx[t] >= START and (r := meas(t)):
                rows.append({"sig": "ct", "code": code, "entry_date": idx[t + 1], **r})
    d = pd.DataFrame(rows)
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.entry_date), method="pad").to_numpy()
    ns = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    cells = []
    for s, name in SIGS.items():
        sgn = -1 if s in WARN else 1
        for rg in REGS:
            e0, c0 = d[(d.sig == s) & (d.reg == rg)], d[(d.sig == "ct") & (d.reg == rg)]
            for H in (20, 60):
                e, ct = e0.assign(ret=e0[f"r{H}"]), c0.assign(ret=c0[f"r{H}"])
                cell = {"신호": s, "이름": name, "장세": rg, "기간": H, "n 앞/최근": ns(e),
                        "신호 평균% 앞/최근": [_mean(e, 0), _mean(e, 1)], "대조 평균% 앞/최근": [_mean(ct, 0), _mean(ct, 1)]}
                if ns(e)[1] < 30:
                    cell.update({"판정": "표본 부족", "p": None})
                else:
                    a, bb = e.assign(R=sgn * e.ret), ct.assign(R=sgn * ct.ret)
                    j = judge_diff(a[["code", "entry_date", "R"]], bb[["code", "entry_date", "R"]], rng)
                    cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
                    cell.update({"판정": j["판정"], "p": diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng)})
                cells.append(cell)
    main_cells = [c_ for c_ in cells if c_["신호"].startswith("H")]
    for r, q in zip(main_cells, bh([x["p"] for x in main_cells])):
        r["q"] = q
    ad, bd = pd.DataFrame(a_rows), pd.DataFrame(b_rows)
    h5 = {}
    for k, x in (("A 상승장 RS70 돌파(30일선)", ad), ("B 대량 복귀일 가짜 이탈(횡보·하락)", bd),
                 ("B1 횡보·전환", bd[bd.reg == "횡보·전환"]), ("B2 하락장", bd[bd.reg == "하락장"])):
        r_ = analyse(x.reset_index(drop=True), rng, [])
        r_["판정"] = verdict(r_)
        h5[k] = {kk: r_[kk] for kk in ("스피어만 RSI−R", "상위−하위 1/3", "판정", "3분위 경계(앞)")}
    res = {"건수": d.groupby("sig").size().to_dict(), "칸": cells, "H5 (열 이름 RSI = MFI)": h5}
    out = results_dir()
    (out / "mfi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "mfi_cells.csv", index=False, encoding="utf-8-sig")
    print(res["건수"])
    for r in cells:
        print(r["신호"], r["장세"], r["기간"], r["n 앞/최근"], r["신호 평균% 앞/최근"], r["대조 평균% 앞/최근"], r.get("차이 앞"), r.get("차이 최근"),
              r.get("차이 최근 CI"), r.get("차이 최근1"), r.get("차이 최근2"), r.get("차이 상위1% 뺀 최근"), r["판정"], r.get("q"))
    for k, v in h5.items():
        print(k, v["판정"], {p: v["스피어만 RSI−R"][p] for p in ("앞", "최근")}, {p: v["상위−하위 1/3"][p] for p in ("앞", "최근")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
