"""9.319 종목 단위 외국인 · 기관 · 프로그램 3자 동반 순매수 → 이후 초과수익 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_three_way_flow.py   → results/three_way_flow.json · three_way_flow_cells.csv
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
from rejudge_top_rules import judge, judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
DEDUP, COST = 5, 0.25
SIGS = ("① 3자 동반", "② 3자 + 거래대금 2배(S 대리)", "③ 3자 + 거래대금 증가(A 대리)", "④ B 2자 + 프로그램 매도",
        "⑤ 3자 2일 연속", "⑥ 3자 3일 연속", "2자 동반(비교)")


def dedup(mask: np.ndarray) -> np.ndarray:
    out, last = np.zeros_like(mask), -99
    for t in np.where(mask)[0]:
        if t - last >= DEDUP:
            out[t], last = True, t
    return out


def events() -> set:
    ev = set()
    for f in ("events.csv", "prelim.csv"):
        d = pd.read_csv(data_dir() / "_dart" / f, dtype={"stock_code": str, "rcept_dt": str})
        ev |= set(zip(d.stock_code.str.zfill(6), pd.to_datetime(d.rcept_dt, errors="coerce")))
    return ev


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    ev = events()
    inv_dir, prog_dir = data_dir() / "_investor_detail", data_dir() / "_program"
    codes = sorted(p.stem for p in inv_dir.glob("*.csv") if (prog_dir / p.name).exists())
    alld, sig_rows = [], []
    for code in codes:
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)
        iv = pd.read_csv(inv_dir / f"{code}.csv", dtype={"date": str})
        pg = pd.read_csv(prog_dir / f"{code}.csv", dtype={"date": str})
        iv.index, pg.index = pd.to_datetime(iv.date), pd.to_datetime(pg.date)
        x = b.join(iv[["외국인", "기관합계"]], how="inner").join(pg[["prog_net", "value"]], how="inner")
        x = x[~x.index.duplicated()]
        if len(x) < 300:
            continue
        o, c = x.open.to_numpy(float), x.close.to_numpy(float)
        val = x.value.where(x.value > 0, x.close * x.volume).to_numpy(float)
        f, i, p = (x[k].to_numpy(float) for k in ("외국인", "기관합계", "prog_net"))
        n, idx = len(c), x.index
        R = {}
        for k, H in (("oc", 1), ("r5", 5), ("r20", 20)):
            r = np.full(n, np.nan)
            r[:n - H] = (c[H:] / o[1:n - H + 1] - 1) * 100
            R[k] = r
        alld.append(pd.DataFrame({"code": code, "date": idx, **R}))
        three = (f > 0) & (i > 0) & (p > 0)
        two = (f > 0) & (i > 0)
        vprev = np.r_[np.nan, val[:-1]]
        prev1, prev2 = np.r_[False, three[:-1]], np.r_[False, False, three[:-2]]
        masks = {SIGS[0]: three, SIGS[1]: three & (val >= 2 * vprev), SIGS[2]: three & (val > vprev),
                 SIGS[3]: two & (p < 0), SIGS[4]: three & prev1 & ~prev2, SIGS[5]: three & prev1 & prev2 & ~np.r_[False, False, False, three[:-3]],
                 SIGS[6]: two}
        for s, mk in masks.items():
            for t in np.where(dedup(mk))[0]:
                if idx[t] < START or t + 20 >= n:
                    continue
                evt = (code, idx[t]) in ev or (t >= 1 and (code, idx[t - 1]) in ev)
                sig_rows.append({"sig": s, "code": code, "date": idx[t], "entry_date": idx[t + 1], "event": evt,
                                 **{k: R[k][t] for k in R}})
    A = pd.concat(alld)
    A = A[A.date >= START]
    mean = A.groupby("date")[["oc", "r5", "r20"]].mean()
    d = pd.DataFrame(sig_rows)
    for k in ("oc", "r5", "r20"):
        d[f"x{k}"] = d[k] - mean[k].reindex(d.date).to_numpy()
    d["reg"] = reg.reindex(pd.DatetimeIndex(d.date), method="pad").to_numpy()
    ns = lambda s: [int((s.entry_date < m.SPLIT).sum()), int((s.entry_date >= m.SPLIT).sum())]
    mm = lambda s, k: [round(float(s[s.entry_date < m.SPLIT][k].mean()), 3), round(float(s[s.entry_date >= m.SPLIT][k].mean()), 3)]
    cells = []
    for s in SIGS[:6]:
        g = d[d.sig == s]
        for k in ("xr5", "xr20"):
            j = judge(g.assign(R=g[k])[["code", "entry_date", "R"]], rng)
            cells.append({"칸": f"{s} · {k[1:]} 초과", "n 앞/최근": ns(g), "초과 평균% 앞/최근": mm(g, k), "원 수익(비용 뺀)% 앞/최근": [round(v - COST, 3) for v in mm(g, k[1:])],
                          "이긴 비율 최근": round(float((g[g.entry_date >= m.SPLIT][k] > 0).mean()), 3),
                          **{kk: j.get(kk) for kk in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근")},
                          "판정": j["판정"], "p": None})
            r = g[g.entry_date >= m.SPLIT].assign(R=g[k])
            if len(r) >= 30:
                blk = np.busday_count(np.datetime64("2000-01-03"), r.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
                agg = np.array([(y.R.sum(), len(y)) for _, y in r.assign(b=blk).groupby("b")], float)
                sm = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
                mu = sm[:, 0] / sm[:, 1]
                cells[-1]["p"] = float(max(2 * min((mu <= 0).mean(), (mu >= 0).mean()), 1 / vb.N_BOOT))
    a, b2 = d[d.sig == SIGS[0]], d[d.sig == SIGS[6]]
    for k in ("xr5", "xr20"):
        A_, B_ = a.assign(R=a[k]), b2.assign(R=b2[k])
        j = judge_diff(A_[["code", "entry_date", "R"]], B_[["code", "entry_date", "R"]], rng)
        cells.append({"칸": f"① 3자 − 2자 동반 · {k[1:]} 초과", "n 앞/최근": [ns(a), ns(b2)], "초과 평균% 앞/최근": [mm(a, k), mm(b2, k)],
                      **{f"차이 {kk}": v for kk, v in j.items() if kk != "판정"}, "판정": j["판정"],
                      "p": diff_p(A_[["entry_date", "R"]], B_[["entry_date", "R"]], rng)})
    for r, q in zip(cells, bh([c_["p"] for c_ in cells])):
        r["q"] = q
    aux = {}
    for s in SIGS[:2]:
        g = d[d.sig == s]
        aux[s] = {"공시 뺀": {"n": ns(g[~g.event]), "xr5": mm(g[~g.event], "xr5"), "xr20": mm(g[~g.event], "xr20")},
                  "공시 있는 날": {"n": ns(g[g.event]), "xr5": mm(g[g.event], "xr5"), "xr20": mm(g[g.event], "xr20")},
                  "장세별 xr20 앞/최근": {rg: mm(g[g.reg == rg], "xr20") for rg in ("상승장", "횡보·전환", "하락장")},
                  "다음 날 시가→종가 초과 앞/최근": mm(g, "xoc")}
    summary = {s: {"n 앞/최근": ns(d[d.sig == s]), "xoc": mm(d[d.sig == s], "xoc"), "xr5": mm(d[d.sig == s], "xr5"), "xr20": mm(d[d.sig == s], "xr20"),
                   "이긴 비율 xr20 최근": round(float((d[(d.sig == s) & (d.entry_date >= m.SPLIT)].xr20 > 0).mean()), 3)} for s in SIGS}
    res = {"종목 수": int(A.code.nunique()), "요약": summary, "칸": cells, "보조": aux}
    out = results_dir()
    (out / "three_way_flow.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "three_way_flow_cells.csv", index=False, encoding="utf-8-sig")
    print(res["종목 수"])
    print(json.dumps(summary, ensure_ascii=False, indent=0))
    for r in cells:
        print({k: v for k, v in r.items() if k != "p"})
    print(json.dumps(aux, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
