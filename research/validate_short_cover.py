"""9.247 공매도 비중 극단(A) · 대차잔고 정점 뒤 감소 + 첫 20일선 안착 양봉(B) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.
자료는 stock_track/collect_short.py 로 먼저 모은다.

  python research/validate_short_cover.py   → results/short_cover.json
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

from collect_short import load_short
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_disclosure_events import REGS, Fwd, fr, sel, show
from validate_factor_shape import panel
from validate_fail_doe_market import START
from v2_config import results_dir

GAP = 20
BAN = [("2020-03-16", "2021-05-02"), ("2023-11-06", "2025-03-30")]
PARTIAL = ("2021-05-03", "2023-11-05")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    P = panel()
    F = Fwd(P)
    idx = F.idx
    pct, dtc = {}, {}
    for code in P["close"].columns:
        s = load_short(code)
        if s is None or s.empty:
            continue
        s = s.reindex(idx)
        pct[code] = s["ssts_vol_pct"]
        dtc[code] = s["loan_stcn"] / s["vol"].rolling(20, min_periods=15).mean()
    pct, dtc = pd.DataFrame(pct), pd.DataFrame(dtc)
    print("공매도 자료 종목", pct.shape[1], flush=True)
    ok = pd.DataFrame(True, index=idx, columns=pct.columns)
    for a, b in BAN:
        ok.loc[a:b] = False
    part = (idx >= pd.Timestamp(PARTIAL[0])) & (idx <= pd.Timestamp(PARTIAL[1]))
    m20 = pct.rolling(20, min_periods=10).mean()
    ok.loc[part] = ok.loc[part] & (m20.loc[part] >= 1.0)
    ok = ok & pct.notna() & (pd.Series(idx >= START, index=idx).to_numpy()[:, None])
    dtc_rank = dtc.rank(axis=1, pct=True)
    c, o = P["close"][pct.columns], P["open"][pct.columns]
    ma20 = c.rolling(20).mean()
    reclaim = (c.shift(1) < ma20.shift(1)) & (c > ma20) & (c > o)
    res = {"종목": int(pct.shape[1])}

    def rows_for(mask: pd.DataFrame, spaced: bool) -> pd.DataFrame:
        out = []
        M = mask.to_numpy()
        for j, code in enumerate(mask.columns):
            last = -10 ** 9
            for t in np.flatnonzero(M[:, j]):
                if t + 61 >= len(idx) or (spaced and t - last < GAP):
                    continue
                last = t
                out.append({"code": code, "entry_date": idx[t + 1], "reg": reg.get(idx[t]), "ex20": F.ex(code, t + 1, t + 20), "ex60": F.ex(code, t + 1, t + 60)})
        return pd.DataFrame(out)

    samp = pd.Series(np.arange(len(idx)) % 5 == 0, index=idx).to_numpy()[:, None]
    ctl_any = rows_for(ok & samp, False)
    print("대조(아무 날)", len(ctl_any), flush=True)
    # A 공매도 비중 극단
    for thr in (20, 15, 10):
        cnt = (pct >= thr).astype(int).rolling(20, min_periods=10).sum()
        ev = rows_for(ok & (cnt >= 3) & (cnt.shift(1) < 3), True)
        cell = {"n": int(len(ev))}
        for rg in REGS:
            x, y = sel(ev, rg), sel(ctl_any, rg)
            cell[rg] = {h: {"사건": judge(fr(x, h), rng), "사건 − 대조": judge_diff(fr(x, h), fr(y, h), rng)} for h in ("ex20", "ex60")}
            d = cell[rg]["ex20"]["사건 − 대조"]
            print("9.247 A", thr, rg, len(x), show("20일", cell[rg]["ex20"]["사건"]), "| 차이", d["앞"], d["최근"], d["최근 CI"], d["판정"],
                  "| 60일", cell[rg]["ex60"]["사건"].get("R 앞"), cell[rg]["ex60"]["사건"].get("R 최근"), cell[rg]["ex60"]["사건 − 대조"]["판정"], flush=True)
        res[f"A 비중 ≥ {thr}% 20일 중 3일"] = cell
    # B 숏커버링
    peak60 = dtc.rolling(61, min_periods=40).max()
    is_peak = dtc >= peak60                                  # 그날이 지난 60일 최고
    peak_val = dtc.where(is_peak & (dtc_rank >= 0.8)).ffill(limit=60)
    peak_any = is_peak & (dtc_rank >= 0.8)
    recent_peak = peak_any.rolling(61, min_periods=1).max().astype(bool)
    b = ok & reclaim & recent_peak & (dtc <= 0.85 * peak_val)
    ev = rows_for(b, True)
    ctl = rows_for(ok & reclaim, True)
    cell = {"n": int(len(ev)), "대조 n": int(len(ctl))}
    for rg in REGS:
        x, y = sel(ev, rg), sel(ctl, rg)
        cell[rg] = {h: {"사건": judge(fr(x, h), rng), "대조": judge(fr(y, h), rng), "사건 − 대조": judge_diff(fr(x, h), fr(y, h), rng)} for h in ("ex20", "ex60")}
        d = cell[rg]["ex20"]["사건 − 대조"]
        print("9.247 B", rg, len(x), len(y), show("20일", cell[rg]["ex20"]["사건"]), show("대조", cell[rg]["ex20"]["대조"]), "| 차이", d["앞"], d["최근"], d["최근 CI"], d["판정"],
              "| 60일 차이", cell[rg]["ex60"]["사건 − 대조"]["앞"], cell[rg]["ex60"]["사건 − 대조"]["최근"], cell[rg]["ex60"]["사건 − 대조"]["판정"], flush=True)
    res["B 대차 정점 뒤 감소 + 첫 20일선 안착 양봉"] = cell
    (results_dir() / "short_cover.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
