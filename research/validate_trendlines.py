"""9.310 코스피 지수 지지선 · 추세선 · 9.311 종목 장기 추세선 — docs/검증/05_장세.md · 02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_trendlines.py   → results/trendlines.json · trendlines_cells.csv

선 정의는 차트 참고 선(scenario/render_risk.py)과 같은 scenario/trend_lines.py를 쓴다.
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
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from trend_lines import long_line, pivots, supports, two_point
from trend_lines import line_val as _val, unbroken as _unbroken

vb.BLOCK = 63            # 겹치는 20 · 60일 결과 — 블록 3개월(이 스크립트에서만)
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
IDX_SIGS = ("A", "B", "C", "D", "E")
IDX_NAME = {"A": "상승 추세선 이탈", "B": "장기 상승 추세선 이탈", "C": "수평 지지 이탈", "D": "수평 지지 지킴", "E": "하락 추세선 상향 돌파"}
BEAR = {"A", "B", "C", "이탈"}          # 약세 방향(부호를 뒤집어 판정)
DEDUP = 20
CTRL = 0.03


# ── 신호 ──────────────────────────────────────────────────────────────

def index_signals(h, l, c) -> dict:
    n = len(c)
    sig = {s: np.zeros(n, bool) for s in IDX_SIGS}
    pl5, ph5, pl10 = pivots(l, 5, False), pivots(h, 5, True), pivots(l, 10, False)
    for t in range(1, n):
        ln = two_point(pl5, l, 5, t, True)
        if ln and c[t] < _val(*ln, t) and _unbroken(c, ln, ln[2], t - 1, 1.0):
            sig["A"][t] = True
        ln = two_point(ph5, h, 5, t, False)
        if ln and c[t] > _val(*ln, t) and bool((c[ln[2]:t] <= _val(*ln, np.arange(ln[2], t))).all()):
            sig["E"][t] = True
        ln = long_line(pl10, l, t)
        if ln and c[t] < _val(*ln, t) * 0.99 and _unbroken(c, ln, ln[2], t - 1, 0.99):
            sig["B"][t] = True
        lv = [s for s in supports(pl5, l, t) if s < c[t - 1]]
        if lv:
            S = lv[-1]
            if c[t] < S * 0.99 <= c[t - 1]:
                sig["C"][t] = True
            if c[t - 1] > S * 1.01 and l[t] <= S * 1.01 and c[t] >= S:
                sig["D"][t] = True
    return sig


def stock_signals(l, c) -> dict:
    n = len(c)
    sig = {"이탈": np.zeros(n, bool), "지지 확인": np.zeros(n, bool)}
    pl10 = pivots(l, 10, False)
    for t in range(1, n):
        ln = long_line(pl10, l, t)
        if not ln or not _unbroken(c, ln, ln[2], t - 1, 0.99):
            continue
        v, v1 = _val(*ln, t), _val(*ln, t - 1)
        if c[t] < v * 0.99:
            sig["이탈"][t] = True
        elif c[t - 1] > v1 * 1.02 and l[t] <= v * 1.01 and c[t] >= v:
            sig["지지 확인"][t] = True
    return sig


def dedup(mask: np.ndarray) -> np.ndarray:
    out, last = np.zeros_like(mask), -99
    for t in np.where(mask)[0]:
        if t - last >= DEDUP:
            out[t], last = True, t
    return out


# ── 판정 보조 ────────────────────────────────────────────────────────────

def diff_p(a: pd.DataFrame, b: pd.DataFrame, rng) -> float | None:
    """최근(2021-06 –) 신호 − 대조 차이의 블록 부트스트랩 양측 p."""
    x = pd.concat([a.assign(hi=True), b.assign(hi=False)]).dropna(subset=["R"])
    x = x[x.entry_date >= m.SPLIT]
    if x.hi.sum() < 10:
        return None
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.loc[y.hi, "R"].sum(), y.hi.sum(), y.loc[~y.hi, "R"].sum(), (~y.hi).sum())
                    for _, y in x.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    with np.errstate(all="ignore"):
        bs = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    bs = bs[np.isfinite(bs)]
    return float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / vb.N_BOOT))


def _mean(x, late):
    y = x[x.entry_date >= m.SPLIT] if late else x[x.entry_date < m.SPLIT]
    return round(float(y.ret.mean()), 2) if len(y) else None


# ── 9.310 지수 ───────────────────────────────────────────────────────────

def run_index(code: str, reg: pd.Series, rng) -> tuple[dict, list]:
    b = m.clean(load_bars(LONG_HISTORY, code))
    h, l, c = (b[k].to_numpy(float) for k in ("high", "low", "close"))
    idx, n = b.index, len(c)
    sig = index_signals(h, l, c)
    rows = []
    for H in (5, 20):
        fwd = np.full(n, np.nan)
        fwd[:n - H] = (c[H:] / c[:n - H] - 1) * 100
        base = pd.DataFrame({"code": code, "entry_date": idx, "ret": fwd, "reg": reg.reindex(idx, method="pad").to_numpy()})
        base = base[(base.entry_date >= START) & base.ret.notna()]
        for s in IDX_SIGS:
            ev = dedup(sig[s])
            on = pd.Series(ev, index=idx).reindex(base.entry_date).to_numpy()
            e, ct = base[on], base[~pd.Series(sig[s], index=idx).reindex(base.entry_date).to_numpy()]
            sgn = -1 if s in BEAR else 1
            a, bb = e.assign(R=sgn * e.ret), ct.assign(R=sgn * ct.ret)
            n_e, n_r = int((e.entry_date < m.SPLIT).sum()), int((e.entry_date >= m.SPLIT).sum())
            cell = {"지수": code, "신호": s, "이름": IDX_NAME[s], "기간": H, "n 앞/최근": [n_e, n_r],
                    "신호 평균% 앞/최근": [_mean(e, 0), _mean(e, 1)], "대조 평균% 앞/최근": [_mean(ct, 0), _mean(ct, 1)],
                    "오른 비율 신호/대조(최근)": [round(float((e[e.entry_date >= m.SPLIT].ret > 0).mean()), 2) if n_r else None,
                                            round(float((ct[ct.entry_date >= m.SPLIT].ret > 0).mean()), 2)],
                    "장세별 건수": e.reg.value_counts().to_dict()}
            if n_e + n_r < 20 or n_r < 10:
                cell["판정"], cell["p"] = "판단 불가", None
            else:
                j = judge_diff(a[["code", "entry_date", "R"]], bb[["code", "entry_date", "R"]], rng)
                cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
                cell["판정"], cell["p"] = j["판정"], diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng)
            # 보조: 같은 장세 안 대조와(장세 판단에 더하는가) — 신호 수익 − 같은 장세 대조 평균
            adj = []
            for rg in REGS:
                er, cr = e[e.reg == rg], ct[ct.reg == rg]
                if len(er):
                    adj.append(er.assign(d=er.ret - cr.ret.mean()))
            if adj:
                ad = pd.concat(adj)
                cell["같은 장세 대조 대비 %p 앞/최근"] = [round(float(ad[ad.entry_date < m.SPLIT].d.mean()), 2) if n_e else None,
                                                round(float(ad[ad.entry_date >= m.SPLIT].d.mean()), 2) if n_r else None]
            rows.append(cell)
    dates = {s: [str(d.date()) for d in idx[dedup(sig[s])] if d >= START] for s in IDX_SIGS}
    return {"신호 날짜": dates}, rows


# ── 9.311 종목 ───────────────────────────────────────────────────────────

def run_stocks(reg: pd.Series, rng) -> list:
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, l, c = (b[k].to_numpy(float) for k in ("open", "low", "close"))
        idx, n = b.index, len(c)
        sig = stock_signals(l, c)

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
    cells = []
    for s in ("이탈", "지지 확인"):
        sgn = -1 if s in BEAR else 1
        for rg in REGS:
            e, ct = d[(d.sig == s) & (d.reg == rg)], d[(d.sig == "ct") & (d.reg == rg)]
            for H in (20, 60):
                e2, c2 = e.assign(ret=e[f"r{H}"]), ct.assign(ret=ct[f"r{H}"])
                cell = {"신호": s, "장세": rg, "기간": H, "n 앞/최근": [int((e.entry_date < m.SPLIT).sum()), int((e.entry_date >= m.SPLIT).sum())],
                        "신호 평균% 앞/최근": [_mean(e2, 0), _mean(e2, 1)], "대조 평균% 앞/최근": [_mean(c2, 0), _mean(c2, 1)]}
                if cell["n 앞/최근"][1] < 30:
                    cell["판정"], cell["p"] = "표본 부족", None
                else:
                    a, bb = e2.assign(R=sgn * e2.ret), c2.assign(R=sgn * c2.ret)
                    j = judge_diff(a[["code", "entry_date", "R"]], bb[["code", "entry_date", "R"]], rng)
                    cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
                    cell["판정"], cell["p"] = j["판정"], diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng)
                cells.append(cell)
    return cells


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    res = {}
    ix_rows = []
    for code in ("069500", "229200"):
        info, rows = run_index(code, reg, rng)
        res[f"지수 {code}"] = info
        ix_rows += rows
    main_rows = [r for r in ix_rows if r["지수"] == "069500"]
    for r, q in zip(main_rows, bh([r["p"] for r in main_rows])):
        r["q"] = q
    st = run_stocks(reg, rng)
    for r, q in zip(st, bh([x["p"] for x in st])):
        r["q"] = q
    res["9.310"], res["9.311"] = ix_rows, st
    out = results_dir()
    (out / "trendlines.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(ix_rows + st).to_csv(out / "trendlines_cells.csv", index=False, encoding="utf-8-sig")
    for r in ix_rows:
        print(r["지수"], r["신호"], r["이름"], r["기간"], r["n 앞/최근"], r["신호 평균% 앞/최근"], r["대조 평균% 앞/최근"],
              r.get("차이 앞"), r.get("차이 최근"), r.get("차이 최근 CI"), r["판정"], r.get("q"), r.get("같은 장세 대조 대비 %p 앞/최근"))
    for r in st:
        print(r["신호"], r["장세"], r["기간"], r["n 앞/최근"], r["신호 평균% 앞/최근"], r["대조 평균% 앞/최근"],
              r.get("차이 앞"), r.get("차이 최근"), r.get("차이 최근 CI"), r["판정"], r.get("q"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
