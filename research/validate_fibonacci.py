"""9.315 피보나치 되돌림 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_fibonacci.py   → results/fibonacci.json · fibonacci_cells.csv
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
from validate_trendlines import diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
K, MIN_RISE, MAX_WAIT = 10, 0.20, 250
FIB = (0.382, 0.5, 0.618)
FAKE = {0.382: (0.332, 0.432), 0.5: (0.45, 0.55), 0.618: (0.568, 0.668)}
LEVELS = sorted(set(FIB) | {x for v in FAKE.values() for x in v})
HS = (20, 60)


def swings(h, l, c):
    """상승 파동 (i1, i2, L, H, 끝 인덱스, 깊이, 끝 종류)."""
    ph, pl = pivots(h, K, True), pivots(l, K, False)
    out, n = [], len(c)
    for j, i2 in enumerate(ph):
        prev = ph[j - 1] if j else -1
        lows = pl[(pl > prev) & (pl < i2)]
        if not len(lows):
            continue
        i1 = int(lows[np.argmin(l[lows])])
        H, L = h[i2], l[i1]
        if H / L - 1 < MIN_RISE or i2 - i1 < 10:
            continue
        end, kind, mn = None, "기한", np.inf
        for t in range(i2 + 1, min(i2 + MAX_WAIT, n)):
            mn = min(mn, l[t])
            if l[t] < L:
                end, kind = t, "시작점 이탈"
                break
            if c[t] > H:
                end, kind = t, "신고가 재개"
                break
        if end is None:
            if i2 + MAX_WAIT >= n:
                continue                                   # 아직 안 끝난 파동
            end = i2 + MAX_WAIT - 1
        out.append((i1, int(i2), L, H, end, min((H - mn) / (H - L), 1.0), kind))
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    sw_rows, ev_rows = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        for i1, i2, L, H, end, depth, kind in swings(h, l, c):
            if idx[i2] < START:
                continue
            sw_rows.append({"code": code, "entry_date": idx[i2], "depth": depth, "kind": kind, "rise": H / L - 1})
            s = i2 + K
            R = H - L
            pre = l[i2 + 1:s].min() if s > i2 + 1 else np.inf
            for x in LEVELS:
                P = H - x * R
                if pre <= P:
                    continue                                   # 확정 전에 이미 닿음
                for t in range(s, min(end + 1, n)):
                    if l[t] <= P:
                        if c[t] >= P and t + 60 < n and o[t + 1] > 0:
                            ev_rows.append({"code": code, "lv": x, "entry_date": idx[t + 1],
                                            **{f"r{H_}": (c[t + H_] / o[t + 1] - 1) * 100 for H_ in HS}})
                        break
    sw, ev = pd.DataFrame(sw_rows), pd.DataFrame(ev_rows)
    ev["reg"] = reg.reindex(pd.DatetimeIndex(ev.entry_date), method="pad").to_numpy()
    sw["reg"] = reg.reindex(pd.DatetimeIndex(sw.entry_date), method="pad").to_numpy()

    # Q1 레벨 집중 배수
    def bump(d, x):
        inb = lambda a, w=0.02: ((d >= a - w) & (d <= a + w)).mean()
        side = (inb(x - 0.06) + inb(x + 0.06)) / 2
        return inb(x) / side if side > 0 else np.nan

    q1 = {}
    for x in FIB:
        q1[str(x)] = {}
        for per, part in (("앞", sw[sw.entry_date < m.SPLIT]), ("최근", sw[sw.entry_date >= m.SPLIT])):
            blk = np.busday_count(np.datetime64("2000-01-03"), part.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
            groups = [g.depth.to_numpy() for _, g in part.assign(b=blk).groupby("b")]
            bs = []
            for _ in range(vb.N_BOOT):
                pick = rng.integers(0, len(groups), len(groups))
                bs.append(bump(np.concatenate([groups[i] for i in pick]), x))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            q1[str(x)][per] = {"n 파동": int(len(part)), "집중 배수": round(float(bump(part.depth.to_numpy(), x)), 3),
                               "CI": [round(float(lo), 3), round(float(hi), 3)]}
        both = all(q1[str(x)][p]["CI"][0] > 1 for p in ("앞", "최근"))
        one = any(q1[str(x)][p]["CI"][0] > 1 for p in ("앞", "최근"))
        q1[str(x)]["판정"] = "검증됨" if both else "약함" if one else "아님"
    hist = {f"{a:.2f}": round(float(((sw.depth >= a) & (sw.depth < a + 0.02)).mean() * 100), 2) for a in np.arange(0.2, 0.9, 0.02)}

    # Q2 레벨 지지 매수: 피보나치 − 옆 가짜 레벨
    ns = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    mr = lambda x, col: [round(float(x[x.entry_date < m.SPLIT][col].mean()), 2), round(float(x[x.entry_date >= m.SPLIT][col].mean()), 2)]
    cells = []
    for x in FIB:
        a0, b0 = ev[ev.lv == x], ev[ev.lv.isin(FAKE[x])]
        for H_ in HS:
            a, bb = a0.assign(R=a0[f"r{H_}"]), b0.assign(R=b0[f"r{H_}"])
            j = judge_diff(a[["code", "entry_date", "R"]], bb[["code", "entry_date", "R"]], rng)
            cell = {"레벨": x, "기간": H_, "n 피보 앞/최근": ns(a), "n 가짜 앞/최근": ns(bb), "피보 평균% 앞/최근": mr(a, "R"), "가짜 평균% 앞/최근": mr(bb, "R"),
                    **{f"차이 {k}": v for k, v in j.items() if k != "판정"}, "판정": j["판정"],
                    "p": diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng),
                    "장세별 차이 최근(%p)": {rg: round(float(a[(a.reg == rg) & (a.entry_date >= m.SPLIT)].R.mean() - bb[(bb.reg == rg) & (bb.entry_date >= m.SPLIT)].R.mean()), 2) for rg in ("상승장", "횡보·전환", "하락장")}}
            cells.append(cell)
    for r, q in zip(cells, bh([x["p"] for x in cells])):
        r["q"] = q
    by_lv = {str(x): {"n": ns(ev[ev.lv == x]), "20일 앞/최근": mr(ev[ev.lv == x], "r20"), "60일 앞/최근": mr(ev[ev.lv == x], "r60")} for x in LEVELS}
    res = {"파동 수": int(len(sw)), "끝 종류": sw.kind.value_counts().to_dict(), "깊이 중앙값": round(float(sw.depth.median()), 3),
           "Q1": q1, "깊이 분포 %(0.02 칸)": hist, "Q2": cells, "레벨별": by_lv}
    out = results_dir()
    (out / "fibonacci.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "fibonacci_cells.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in res.items() if k != "Q2"}, ensure_ascii=False))
    for r in cells:
        print({k: v for k, v in r.items() if k != "p"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
