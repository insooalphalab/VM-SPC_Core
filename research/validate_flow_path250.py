"""9.326 수급 신호 뒤 경로 250일(1년) — 되돌아옴 · 멈춤 · 더 벌어짐 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_path250.py   → results/flow_path250.json · flow_path250_cells.csv

9.321 base(flow_scan2_parts/base.pkl)에 180 · 250일 · 120 → 250 구간 초과수익만 더하고(같은 행 · 같은 진입), 신호는 9.321 · 9.324 측정을 다시 쓴다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_flow_scan import SUBJ, wait_hub_window
from validate_flow_scan2 import PARTS as PARTS2, fm_series, judged, raw_series
from validate_flow_scan3 import f_values, h_values, keeps, measures
from validate_hub_themes2 import bh

vb.BLOCK = 252
START = pd.Timestamp("2016-01-01")
PATH = (1, 5, 20, 60, 120, 180, 250)


def add_long_returns(P: pd.DataFrame) -> pd.DataFrame:
    f = results_dir() / "flow_path250_parts" / "long_ret.pkl"
    if f.exists():
        L = pd.read_pickle(f)
    else:
        rows = []
        for code, g in P.groupby("code", observed=True):
            b = load_bars(LONG_HISTORY, code)
            if b is None:
                continue
            b = m.clean(b)[["open", "close"]]
            pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date"], dtype={"date": str})
            x = b[b.index.isin(pd.to_datetime(pg.date))]
            x = x[~x.index.duplicated()]
            o, c, n = x.open.to_numpy(float), x.close.to_numpy(float), len(x)
            pos = x.index.get_indexer(pd.DatetimeIndex(g.date))
            r = {"i": g.index.to_numpy()}
            for nm, (a, z, use_open) in {"r180": (1, 180, True), "r250": (1, 250, True), "r120_250": (120, 250, False)}.items():
                out = np.full(len(pos), np.nan)
                ok = (pos >= 0) & (pos + z < n)
                p = pos[ok]
                base = o[p + 1] if use_open else c[p + a]
                out[ok] = (c[p + z] / base - 1) * 100
                r[nm] = out
            rows.append(pd.DataFrame(r))
        L = pd.concat(rows).set_index("i")
        f.parent.mkdir(parents=True, exist_ok=True)
        L.to_pickle(f)
    P = P.join(L)
    for k, nm in (("r180", "x180"), ("r250", "x250"), ("r120_250", "x120_250")):
        P[nm] = (P[k] - P.groupby("date")[k].transform("mean")).astype(np.float32)
    return P


def classify(c120: dict, cseg: dict) -> str:
    a, b = c120["계수 앞/최근"][1], cseg["계수 앞/최근"][1]
    if cseg["따라가기 판정"] == "검증됨" or cseg["되돌림 판정"] == "검증됨":
        return "되돌아옴" if np.sign(a) != np.sign(b) else "더 벌어짐"
    if abs(b) < 0.25 * abs(a):
        return "멈춤"
    return "방향만 " + ("되돌아옴" if np.sign(a) != np.sign(b) else "더 벌어짐") + "(통계 미달)"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = add_long_returns(pd.read_pickle(PARTS2 / "base.pkl"))
    print("returns", int(P.x250.notna().sum()), P.date[P.x250.notna()].max(), flush=True)
    wait_hub_window()
    k = {s: pickle.load(open(PARTS2 / f"subj_{SUBJ.index(s):02d}.pkl", "rb"))["keep"] for s in ("연기금", "외국인+기관", "개인")}
    ss = h_values(P)["h_ss20"]
    c1 = measures(P, "기관합계")["c1"]
    sig = {"① 연기금 연속 순매수 5일+": (k["연기금"]["m6"], True), "② 기관합계 꾸준함": (c1, True),
           "③ 외국인+기관 20일 누적 ÷ ADV": (k["외국인+기관"]["m4"], False), "④ 개인 20일 누적 ÷ ADV": (k["개인"]["m4"], False),
           "⑤ 공매도 거래대금 비중 20일 평균": (ss, False)}
    mo = P.mo & (P.date >= START)
    cells, extra = [], {}
    for nm, (v, cond) in sig.items():
        val = pd.Series(v, index=P.index)
        for H, lab in ((120, "0 – 120일"), (250, "0 – 250일"), ("120_250", "120 → 250일 구간")):
            s = fm_series(P, mo, val, H, cond)
            cells.append({"신호": nm, "결과": lab, "조건형": cond, **judged(s, rng)})
        mm = lambda z: [round(float(z[z.index < m.SPLIT].mean()), 3), round(float(z[z.index >= m.SPLIT].mean()), 3)]
        extra[nm] = {"경로(원 스프레드) 앞/최근": {f"{h}일": mm(raw_series(P, mo, val, h, cond)) for h in PATH},
                     "120 → 250 구간(원) 앞/최근": mm(raw_series(P, mo, val, "120_250", cond)),
                     "바스켓 안(원) 120 · 250 · 120 → 250": {str(h): mm(raw_series(P, mo & P.basket, val, h, cond)) for h in (120, 250, "120_250")},
                     "250일 결과 있는 마지막 신호 달": str(P.date[mo & val.notna() & P.x250.notna()].max().date())}
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기(+)" if c_["따라가기 판정"] == "검증됨" else "되돌림(−)" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
    for nm in sig:
        c120 = next(c for c in cells if c["신호"] == nm and c["결과"] == "0 – 120일")
        cseg = next(c for c in cells if c["신호"] == nm and c["결과"] == "120 → 250일 구간")
        extra[nm]["분류"] = classify(c120, cseg)
    # 9.325 ④ 합집합 빼기를 12개월 보유로(매월 신호 · 250일 · 겹침) — 서술
    pen, f3 = k["연기금"]["m6"], f_values(P, keeps())["f3"]
    top = lambda v: (pd.Series(v, index=P.index).groupby(P.date).rank(pct=True) > 0.9).to_numpy() & ~np.isnan(v)
    flag = (np.nan_to_num(pen) > 0.5) | (np.nan_to_num(c1) > 0.5) | top(ss) | top(f3)
    bad = np.isnan(pen) | np.isnan(c1) | np.isnan(f3)
    hold = {}
    for H in (20, 60, 120, 250):
        col = "ret20" if H == 20 else f"x{H}"
        d = pd.DataFrame({"date": P.date, "r": P[col], "f": flag, "bad": bad})[mo].dropna(subset=["r"])
        d = d[~d.bad]
        x = (d[~d.f].groupby("date").r.mean() - d.groupby("date").r.mean()).dropna()
        hold[f"{H}일 보유"] = {"달 수": len(x), "모집단 대비 차이 평균%p 앞/최근": [round(float(x[x.index < m.SPLIT].mean()), 3), round(float(x[x.index >= m.SPLIT].mean()), 3)],
                            "이긴 달 비율": round(float((x > 0).mean()), 3), "빠지는 비율": round(float(d.groupby("date").f.mean().mean()), 3)}
    res = {"칸": cells, "신호별": extra, "9.325 ④ 합집합 빼기 보유 기간별(서술)": hold}
    out = results_dir()
    (out / "flow_path250.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "flow_path250_cells.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
