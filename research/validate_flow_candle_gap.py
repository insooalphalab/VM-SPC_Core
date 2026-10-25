"""9.318 코스피 외국인 · 기관 현물 수급 부호 + 지수 봉 → 다음 날 갭 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_candle_gap.py   → results/flow_candle_gap.json · flow_candle_gap_table.csv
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
from v2_config import data_dir, results_dir
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

vb.BLOCK = 20
START = pd.Timestamp("2016-01-01")


def frame() -> pd.DataFrame:
    d = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", dtype={"date": str})
    d.index = pd.to_datetime(d.date)
    o, c = d.kospi_open, d.kospi_close
    body = (c - o).abs()
    x = pd.DataFrame({
        "flow": np.where((d.foreign_amt > 0) & (d.inst_amt > 0), "동반 매수", np.where((d.foreign_amt < 0) & (d.inst_amt < 0), "동반 매도", "엇갈림")),
        "candle": np.where(c > o, "양봉", "음봉"),
        "big": (body / body.rolling(60).median().shift(1)) >= 1,
        "gap": (o.shift(-1) / c - 1) * 100, "oc": (c.shift(-1) / o.shift(-1) - 1) * 100, "cc": (c.shift(-1) / c - 1) * 100,
        "fz": (d.foreign_amt - d.foreign_amt.rolling(60).mean().shift(1)) / d.foreign_amt.rolling(60).std().shift(1),
        "iz": (d.inst_amt - d.inst_amt.rolling(60).mean().shift(1)) / d.inst_amt.rolling(60).std().shift(1),
    }, index=d.index)
    x["reg"] = regime().reindex(x.index, method="pad").to_numpy()
    x = x[(x.index >= START) & x.gap.notna() & d.kospi_open.gt(0).reindex(x.index)]
    x["code"], x["entry_date"] = "KOSPI", x.index
    return x


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    x = frame()
    ns = lambda s: [int((s.entry_date < m.SPLIT).sum()), int((s.entry_date >= m.SPLIT).sum())]
    case = {
        "1 동반 매수 + 양봉 → 갭 상승": ((x.flow == "동반 매수") & (x.candle == "양봉"), "gap", 1, None),
        "2 동반 매도 + 음봉 → 갭 하락": ((x.flow == "동반 매도") & (x.candle == "음봉"), "gap", -1, None),
        "3 동반 매도 + 양봉: 큰 봉 − 작은 봉 (종가→종가)": ((x.flow == "동반 매도") & (x.candle == "양봉") & x.big, "cc", 1,
                                                  (x.flow == "동반 매도") & (x.candle == "양봉") & ~x.big),
        "4 동반 매도 + 양봉 · 작은 봉 → 약세 (종가→종가)": ((x.flow == "동반 매도") & (x.candle == "양봉") & ~x.big, "cc", -1, None),
        "5 동반 매수 + 음봉 · 큰 봉 → 반등 (종가→종가)": ((x.flow == "동반 매수") & (x.candle == "음봉") & x.big, "cc", 1, None),
    }
    cells = []
    for name, (mask, col, sgn, other) in case.items():
        a = x[mask]
        b = x[other] if other is not None else x[~mask]
        cell = {"칸": name, "n 신호 앞/최근": ns(a), "n 비교 앞/최근": ns(b),
                "신호 평균% 앞/최근": [round(float(a[a.entry_date < m.SPLIT][col].mean()), 3), round(float(a[a.entry_date >= m.SPLIT][col].mean()), 3)],
                "비교 평균% 앞/최근": [round(float(b[b.entry_date < m.SPLIT][col].mean()), 3), round(float(b[b.entry_date >= m.SPLIT][col].mean()), 3)],
                "가설 방향 비율 신호/비교(최근)": [round(float((sgn * a[a.entry_date >= m.SPLIT][col] > 0).mean()), 3),
                                          round(float((sgn * b[b.entry_date >= m.SPLIT][col] > 0).mean()), 3)]}
        if ns(a)[1] < 30 or ns(b)[1] < 30:
            cell.update({"판정": "표본 부족", "p": None})
        else:
            A, B = a.assign(R=sgn * a[col]), b.assign(R=sgn * b[col])
            j = judge_diff(A[["code", "entry_date", "R"]], B[["code", "entry_date", "R"]], rng)
            cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
            cell.update({"판정": j["판정"], "p": diff_p(A[["entry_date", "R"]], B[["entry_date", "R"]], rng)})
        cells.append(cell)
    for r, q in zip(cells, bh([c["p"] for c in cells])):
        r["q"] = q

    rows = []
    allr = {k: round(float(x[k].mean()), 3) for k in ("gap", "oc", "cc")}
    up = {k: round(float((x[k] > 0).mean()), 3) for k in ("gap", "oc", "cc")}
    for (f, cd, bg), g in x.groupby(["flow", "candle", "big"]):
        for per, s in (("앞", g[g.entry_date < m.SPLIT]), ("최근", g[g.entry_date >= m.SPLIT])):
            rows.append({"수급": f, "봉": cd, "크기": "큰 봉" if bg else "작은 봉", "기간": per, "n": len(s),
                         **{f"{k} 평균%": round(float(s[k].mean()), 3) for k in ("gap", "oc", "cc")},
                         **{f"{k} 상승 비율": round(float((s[k] > 0).mean()), 3) for k in ("gap", "oc", "cc")}})
    tab = pd.DataFrame(rows)
    by_reg = {}
    for name in list(case)[:2]:
        mask, col, sgn, _ = case[name]
        by_reg[name] = {rg: {"n": int((mask & (x.reg == rg)).sum()), "갭 평균%": round(float(x[mask & (x.reg == rg)].gap.mean()), 3),
                             "같은 장세 평소 갭%": round(float(x[x.reg == rg].gap.mean()), 3),
                             "가설 방향 비율": round(float((sgn * x[mask & (x.reg == rg)].gap > 0).mean()), 3),
                             "같은 장세 평소 비율": round(float((sgn * x[x.reg == rg].gap > 0).mean()), 3)} for rg in ("상승장", "횡보·전환", "하락장")}
    z = {}
    for k in ("fz", "iz"):
        q1, q2 = x[k].quantile([1 / 3, 2 / 3])
        z[k] = {"상위 1/3 갭%": round(float(x[x[k] >= q2].gap.mean()), 3), "하위 1/3 갭%": round(float(x[x[k] <= q1].gap.mean()), 3),
                "상위 1/3 갭 상승 비율": round(float((x[x[k] >= q2].gap > 0).mean()), 3), "하위 1/3 갭 상승 비율": round(float((x[x[k] <= q1].gap > 0).mean()), 3)}
    res = {"날 수": int(len(x)), "평소 평균%": allr, "평소 상승 비율": up, "칸": cells, "장세별 케이스 1 · 2": by_reg, "60일 z 1/3": z}
    out = results_dir()
    (out / "flow_candle_gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tab.to_csv(out / "flow_candle_gap_table.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in res.items() if k != "칸"}, ensure_ascii=False))
    for r in cells:
        print({k: v for k, v in r.items() if k != "p"})
    print(tab.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
