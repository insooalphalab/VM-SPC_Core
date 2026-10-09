"""9.259 지수 급락일 D 뒤 D+2 반대매매 시점 — 신용 많은 종목의 D+2 투매 흡수 캔들 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_margin_call.py   → results/margin_call.json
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

from collect_credit import load_credit
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_disclosure_events import Fwd
from validate_fail_doe_market import START, clean
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

HS = (5, 10, 15)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    k = load_bars(LONG_HISTORY, "069500")["close"]
    kr = k.pct_change()
    codes = [c for c in validation_codes()]
    bars, cred = {}, {}
    for c in codes:
        b = load_bars(LONG_HISTORY, c)
        cr = load_credit(c)
        if b is None or len(b) < 400 or cr is None:
            continue
        bars[c] = clean(b)
        cred[c] = cr["loan_rate"]
    from validate_factor_shape import panel
    F = Fwd(panel())
    idx = F.idx
    O = pd.DataFrame({c: b["open"] for c, b in bars.items()}).reindex(idx)
    Hh = pd.DataFrame({c: b["high"] for c, b in bars.items()}).reindex(idx)
    Ll = pd.DataFrame({c: b["low"] for c, b in bars.items()}).reindex(idx)
    Cc = pd.DataFrame({c: b["close"] for c, b in bars.items()}).reindex(idx)
    Vv = pd.DataFrame({c: b["volume"] for c, b in bars.items()}).reindex(idx)
    VA = Vv.rolling(20).mean().shift(1)
    CR = pd.DataFrame(cred).reindex(idx).ffill(limit=10)
    res = {}
    for thr in (-0.03, -0.02):
        crash = [d for d in kr.index if kr[d] <= thr and d >= START and d in idx]
        days, last = [], None
        for d in crash:
            i = idx.get_loc(d)
            if last is None or i - last >= 5:
                days.append(i)
                last = i
        rows, gaps = [], []
        for i in days:
            j = i + 2
            if j + max(HS) >= len(idx):
                continue
            cr = CR.iloc[i - 1].dropna()
            if len(cr) < 50:
                continue
            p = cr.rank(pct=True)
            hi, lo = set(p[p >= 0.8].index), set(p[p <= 0.5].index)
            for off in (1, 2, 3):                                           # 기전 확인: D+1 · D+2 · D+3 시가 갭
                g = (O.iloc[i + off] / Cc.iloc[i + off - 1] - 1)
                gaps.append({"off": off, "hi": float(g[list(hi & set(g.dropna().index))].mean()), "lo": float(g[list(lo & set(g.dropna().index))].mean()),
                             "date": idx[i]})
            o, h, l, c, v, va = O.iloc[j], Hh.iloc[j], Ll.iloc[j], Cc.iloc[j], Vv.iloc[j], VA.iloc[j]
            gap = o / Cc.iloc[j - 1] - 1
            rngd = h - l
            tail = (np.minimum(o, c) - l) / rngd.where(rngd > 0)
            candle = (gap <= -0.01) & (tail >= 0.40) & (v >= 1.5 * va)
            for s in cr.index:
                if s not in F.cols or pd.isna(candle.get(s)):
                    continue
                grp = "hi" if s in hi else "lo" if s in lo else None
                if grp is None:
                    continue
                r = {"code": s, "entry_date": idx[j], "D": idx[i], "reg": reg.get(idx[i]), "grp": grp, "candle": bool(candle[s])}
                for hh in HS:
                    r[f"ex{hh}"] = F.ex(s, j, j + hh, open_entry=False)
                rows.append(r)
        d = pd.DataFrame(rows)
        g = pd.DataFrame(gaps)
        fr = lambda x, col: pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": 1.0, "R": x[col]}).dropna(subset=["R"])
        ev = d[(d.grp == "hi") & d.candle]
        c1 = d[(d.grp == "hi") & ~d.candle]
        c2 = d[(d.grp == "lo") & d.candle]
        cell = {"급락일 수": len(days), "사건 n": int(len(ev)), "대조① n": int(len(c1)), "대조② n": int(len(c2)),
                "기전: 시가 갭 평균% 신용 많음 / 적음": {f"D+{o_}": [round(float(x.hi.mean() * 100), 2), round(float(x.lo.mean() * 100), 2)] for o_, x in g.groupby("off")}}
        for hh in HS:
            cell[f"{hh}일"] = {"사건": judge(fr(ev, f"ex{hh}"), rng), "− 대조① 신용 많음 · 캔들 없음": judge_diff(fr(ev, f"ex{hh}"), fr(c1, f"ex{hh}"), rng),
                               "− 대조② 신용 적음 · 같은 캔들": judge_diff(fr(ev, f"ex{hh}"), fr(c2, f"ex{hh}"), rng),
                               "평균 사건 / ① / ②": [round(float(x[f"ex{hh}"].mean()), 2) for x in (ev, c1, c2)]}
        for rg in ("상승장", "횡보·전환", "하락장"):
            e2, c12 = ev[ev.reg == rg], c1[c1.reg == rg]
            cell[f"장세 {rg} 10일"] = {"n": int(len(e2)), "사건": judge(fr(e2, "ex10"), rng).get("판정"), "평균": round(float(e2.ex10.mean()), 2) if len(e2) else None,
                                      "− ①": judge_diff(fr(e2, "ex10"), fr(c12, "ex10"), rng) if len(e2) >= 5 else None}
        res[f"D ≤ {int(thr * 100)}%"] = cell
        print(f"D ≤ {thr:.0%}", "급락일", len(days), "사건", len(ev), "대조①", len(c1), "②", len(c2), "| 갭", cell["기전: 시가 갭 평균% 신용 많음 / 적음"], flush=True)
        for hh in HS:
            x = cell[f"{hh}일"]
            j1, d1, d2 = x["사건"], x["− 대조① 신용 많음 · 캔들 없음"], x["− 대조② 신용 적음 · 같은 캔들"]
            print(f"  {hh}일 평균", x["평균 사건 / ① / ②"], "| 사건", j1.get("R 앞"), j1.get("R 최근"), j1.get("최근 CI"), j1.get("판정"),
                  "| −①", d1["앞"], d1["최근"], d1["최근 CI"], d1["판정"], "| −②", d2["앞"], d2["최근"], d2["판정"], flush=True)
        for rg in ("상승장", "횡보·전환", "하락장"):
            x = cell[f"장세 {rg} 10일"]
            print("  ", rg, x["n"], x["평균"], x["사건"], (x["− ①"] or {}).get("앞"), (x["− ①"] or {}).get("최근"), (x["− ①"] or {}).get("판정"), flush=True)
    (results_dir() / "margin_call.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
