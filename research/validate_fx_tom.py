"""9.260 달러/원 환율 피크아웃 → KODEX 200 20일 · 9.261 월말 · 월초 효과 — docs/검증/05_장세.md · 08_새전략_후보.md 사전 등록 그대로.

  python research/validate_fx_tom.py   → results/fx_peakout.json · results/turn_of_month.json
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

from rejudge_top_rules import judge_diff
from validate_compression_regime import regime
from validate_factor_shape import panel
from validate_fail_doe_market import START
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars


def fr(dates, vals):
    return pd.DataFrame({"code": "K", "entry_date": list(dates), "sp": 1.0, "R": list(vals)}).dropna(subset=["R"])


def fx(rng, reg, k, ew) -> dict:
    fxd = pd.read_csv(data_dir() / "_market" / "usdkrw_yahoo.csv", index_col=0, parse_dates=True)["Close"].dropna()
    ma, sd = fxd.rolling(20).mean(), fxd.rolling(20).std()
    up = ma + 2 * sd
    above = fxd > up
    trig = (~above) & above.shift(1).rolling(10, min_periods=1).max().astype(bool)
    idx = k.index
    o, c = k["open"], k["close"]
    mass = sorted(pd.Timestamp(x) for x in json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8")))
    ev, last = [], None
    for d in trig[trig].index:
        if d < START:
            continue
        i = int(idx.searchsorted(d, side="right"))                        # 다음 한국 거래일
        if i + 20 >= len(idx) or (last is not None and i - last < 20):
            continue
        last = i
        ev.append(i)
    res = {"사건 수": len(ev)}
    for h in (20, 10):
        r_k = [(c.iloc[i + h - 1] / o.iloc[i] - 1) * 100 for i in ev]
        r_e = [(ew.iloc[i + h - 1] / ew.iloc[i - 1] - 1) * 100 for i in ev]
        base_i = [i for i in range(int(idx.searchsorted(START)), len(idx) - h - 1)]
        bk = [(c.iloc[i + h - 1] / o.iloc[i] - 1) * 100 for i in base_i]
        same = [i for i in base_i if reg.get(idx[i - 1]) in {reg.get(idx[e - 1]) for e in ev}]
        res[f"{h}일"] = {"KODEX 200 사건 평균%": round(float(np.mean(r_k)), 2) if ev else None, "상승 비율": round(float(np.mean(np.array(r_k) > 0)), 2) if ev else None,
                        "동일가중 사건 평균%": round(float(np.mean(r_e)), 2) if ev else None, "기준선(아무 날)%": round(float(np.mean(bk)), 2),
                        "− 기준선": judge_diff(fr([idx[i] for i in ev], r_k), fr([idx[i] for i in base_i], bk), rng) if len(ev) >= 5 else None}
    near = [i for i in ev if any(abs((idx[i] - m).days) <= 7 for m in mass)]
    res["대량 복귀일 ±5거래일(≈7일) 겹침"] = len(near)
    res["사건별"] = {str(idx[i].date()): {"장세": reg.get(idx[i - 1]), "KODEX200 20일%": round(float((c.iloc[i + 19] / o.iloc[i] - 1) * 100), 2),
                                        "대량 복귀일 겹침": i in near} for i in ev}
    sep = [i for i in ev if i not in near]
    res["겹치지 않는 사건 20일 평균%"] = round(float(np.mean([(c.iloc[i + 19] / o.iloc[i] - 1) * 100 for i in sep])), 2) if sep else None
    print("9.260 환율 피크아웃", res["사건 수"], {h: (res[f"{h}일"]["KODEX 200 사건 평균%"], res[f"{h}일"]["상승 비율"], res[f"{h}일"]["기준선(아무 날)%"],
                                               (res[f"{h}일"]["− 기준선"] or {}).get("앞"), (res[f"{h}일"]["− 기준선"] or {}).get("최근"), (res[f"{h}일"]["− 기준선"] or {}).get("판정")) for h in (20, 10)},
          "겹침", len(near), "겹치지 않은 사건 20일", res["겹치지 않는 사건 20일 평균%"], flush=True)
    return res


def tom(rng, reg, k, ew) -> dict:
    idx = k.index
    c = k["close"]
    s = pd.Series(range(len(idx)), index=idx)
    ym = idx.to_period("M")
    pos_in_m = s.groupby(ym).rank(method="first").astype(int) - 1
    n_in_m = s.groupby(ym).transform("size")
    starts = [i for i in range(len(idx) - 7) if idx[i] >= START and pos_in_m.iloc[i] == n_in_m.iloc[i] - 4]    # 마지막 3거래일 직전 날 종가 매수
    tset = set()
    for i in starts:
        tset.update(range(i - 2, i + 4))                                    # TOM 창과 많이 겹치는 시작일은 대조에서 뺀다
    others = [i for i in range(int(idx.searchsorted(START)), len(idx) - 7) if i not in tset]
    res = {}
    for nm, ser in (("KODEX 200", c), ("790종목 동일가중", ew)):
        r6 = (ser.shift(-6) / ser - 1) * 100
        a = [(idx[i], r6.iloc[i]) for i in starts]
        b = [(idx[i], r6.iloc[i]) for i in others]
        cell = {"TOM n": len(a), "TOM 평균%": round(float(np.nanmean([v for _, v in a])), 3), "다른 6일 창 평균%": round(float(np.nanmean([v for _, v in b])), 3),
                "TOM 상승 비율": round(float(np.nanmean([v > 0 for _, v in a])), 3),
                "− 다른 창": judge_diff(fr(*zip(*a)), fr(*zip(*b)), rng)}
        for q, lab in ((True, "분기말"), (False, "분기말 아님")):
            aq = [(d, v) for d, v in a if (d.month % 3 == 0) == q]
            cell[lab] = {"n": len(aq), "평균%": round(float(np.nanmean([v for _, v in aq])), 3), "− 다른 창": judge_diff(fr(*zip(*aq)), fr(*zip(*b)), rng)}
        for rg in ("상승장", "횡보·전환", "하락장"):
            ar = [(d, v) for d, v in a if reg.get(d) == rg]
            br = [(d, v) for d, v in b if reg.get(d) == rg]
            cell[rg] = {"n": len(ar), "평균%": round(float(np.nanmean([v for _, v in ar])), 3) if ar else None,
                        "다른 창%": round(float(np.nanmean([v for _, v in br])), 3) if br else None,
                        "− 다른 창": judge_diff(fr(*zip(*ar)), fr(*zip(*br)), rng) if len(ar) >= 5 else None}
        res[nm] = cell
        d0 = cell["− 다른 창"]
        print("9.261", nm, cell["TOM n"], cell["TOM 평균%"], cell["다른 6일 창 평균%"], cell["TOM 상승 비율"], "| 차이", d0["앞"], d0["최근"], d0["최근 CI"], d0["최근1"], d0["최근2"], d0["판정"],
              "| 분기말", cell["분기말"]["n"], cell["분기말"]["평균%"], cell["분기말"]["− 다른 창"]["판정"], "| 아님", cell["분기말 아님"]["평균%"], cell["분기말 아님"]["− 다른 창"]["판정"], flush=True)
        for rg in ("상승장", "횡보·전환", "하락장"):
            x = cell[rg]
            print("   ", rg, x["n"], x["평균%"], x["다른 창%"], (x["− 다른 창"] or {}).get("앞"), (x["− 다른 창"] or {}).get("최근"), (x["− 다른 창"] or {}).get("판정"), flush=True)
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    k = load_bars(LONG_HISTORY, "069500")
    k = k[k.index >= "2015-06-01"]
    C = panel()["close"].reindex(k.index)
    ew = (1 + C.pct_change().mean(axis=1).fillna(0)).cumprod()
    (results_dir() / "fx_peakout.json").write_text(json.dumps(fx(rng, reg, k, ew), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (results_dir() / "turn_of_month.json").write_text(json.dumps(tom(rng, reg, k, ew), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
