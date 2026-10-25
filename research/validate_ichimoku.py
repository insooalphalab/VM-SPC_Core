"""9.312 일목균형표 단독 신호 — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_ichimoku.py   → results/ichimoku.json · ichimoku_cells.csv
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
from rejudge_top_rules import judge_diff, pf
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_trendlines import _mean, dedup, diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
SIGS = {"S1": "전환 · 기준 골든크로스(구름 위)", "S2": "구름 상향 돌파", "S3": "후행스팬 상향 돌파", "S4": "삼역호전",
        "W1": "삼역역전", "W2": "구름 하향 이탈"}
CTRL, COST, MAX_HOLD = 0.03, 0.3, 120


def ichimoku(h, l, c) -> dict:
    hs, ls = pd.Series(h), pd.Series(l)
    mid = lambda n: ((hs.rolling(n).max() + ls.rolling(n).min()) / 2).to_numpy()
    tk, kj, b52 = mid(9), mid(26), mid(52)
    a = (tk + kj) / 2
    A, B = np.r_[np.full(26, np.nan), a[:-26]], np.r_[np.full(26, np.nan), b52[:-26]]
    top, bot = np.fmax(A, B), np.fmin(A, B)
    top[np.isnan(A) | np.isnan(B)] = np.nan
    bot[np.isnan(A) | np.isnan(B)] = np.nan
    c26 = np.r_[np.full(26, np.nan), c[:-26]]
    return {"tk": tk, "kj": kj, "top": top, "bot": bot, "c26": c26}


def signals(h, l, c) -> dict:
    x = ichimoku(h, l, c)
    tk, kj, top, bot, c26 = x["tk"], x["kj"], x["top"], x["bot"], x["c26"]
    ok = ~(np.isnan(tk) | np.isnan(kj) | np.isnan(top) | np.isnan(c26))
    with np.errstate(invalid="ignore"):
        tkup, above, chik = tk > kj, c > top, c > c26
        tkdn, below, chid = tk < kj, c < bot, c < c26
    first = lambda cond: ok & cond & np.r_[False, ~(cond[:-1] & ok[:-1])] & np.r_[False, ok[:-1]]
    sig = {"S1": first(tkup) & above, "S2": first(above), "S3": first(chik),
           "S4": first(tkup & above & chik), "W1": first(tkdn & below & chid), "W2": first(below)}
    return sig, kj


def trade(o, c, kj, t, n):
    """t 신호 → t+1 시가 진입, 종가 < 기준선인 날 다음 시가 청산, 최대 120일. 비용 뺀 %."""
    e = t + 1
    if e >= n - 1 or not o[e] > 0:
        return None
    for j in range(e, e + MAX_HOLD):
        if j >= n - 1:
            return None                                  # 아직 안 끝난 거래
        if c[j] < kj[j]:
            return (o[j + 1] / o[e] - 1) * 100 - COST
    return (c[e + MAX_HOLD - 1] / o[e] - 1) * 100 - COST


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows, trades = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        sig, kj = signals(h, l, c)

        def meas(t):
            if t + 61 >= n or not o[t + 1] > 0:
                return None
            return {f"r{H}": (c[t + H] / o[t + 1] - 1) * 100 for H in (20, 60)}
        for s, mk in sig.items():
            for t in np.where(dedup(mk))[0]:
                if idx[t] < START:
                    continue
                if r := meas(t):
                    rows.append({"sig": s, "code": code, "entry_date": idx[t + 1], **r})
                if s == "S4" and (tr := trade(o, c, kj, t, n)) is not None:
                    trades.append({"sig": "S4", "code": code, "entry_date": idx[t + 1], "ret": tr})
        for t in np.where(rng.random(n) < CTRL)[0]:
            if idx[t] < START:
                continue
            if r := meas(t):
                rows.append({"sig": "ct", "code": code, "entry_date": idx[t + 1], **r})
            if (tr := trade(o, c, kj, t, n)) is not None:
                trades.append({"sig": "ct", "code": code, "entry_date": idx[t + 1], "ret": tr})
    d, tdf = pd.DataFrame(rows), pd.DataFrame(trades)
    for x in (d, tdf):
        x["reg"] = reg.reindex(pd.DatetimeIndex(x.entry_date), method="pad").to_numpy()

    def judged(e, ct, sgn, cell):
        if cell["n 앞/최근"][1] < 30:
            cell["판정"], cell["p"] = "표본 부족", None
            return cell
        a, bb = e.assign(R=sgn * e.ret), ct.assign(R=sgn * ct.ret)
        j = judge_diff(a[["code", "entry_date", "R"]], bb[["code", "entry_date", "R"]], rng)
        cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
        cell["판정"], cell["p"] = j["판정"], diff_p(a[["entry_date", "R"]], bb[["entry_date", "R"]], rng)
        return cell

    nsplit = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    cells = []
    for s, name in SIGS.items():
        sgn = -1 if s.startswith("W") else 1
        for rg in REGS:
            e0, c0 = d[(d.sig == s) & (d.reg == rg)], d[(d.sig == "ct") & (d.reg == rg)]
            for H in (20, 60):
                e, ct = e0.assign(ret=e0[f"r{H}"]), c0.assign(ret=c0[f"r{H}"])
                cells.append(judged(e, ct, sgn, {"신호": s, "이름": name, "장세": rg, "기간": H, "n 앞/최근": nsplit(e),
                                                "신호 평균% 앞/최근": [_mean(e, 0), _mean(e, 1)], "대조 평균% 앞/최근": [_mean(ct, 0), _mean(ct, 1)]}))
    for rg in REGS:
        e, ct = tdf[(tdf.sig == "S4") & (tdf.reg == rg)], tdf[(tdf.sig == "ct") & (tdf.reg == rg)]
        late = lambda x: x[x.entry_date >= m.SPLIT].ret
        cell = {"신호": "S4 매매형", "이름": "삼역호전 → 기준선 이탈 청산", "장세": rg, "기간": "기준선", "n 앞/최근": nsplit(e),
                "신호 평균% 앞/최근": [_mean(e, 0), _mean(e, 1)], "대조 평균% 앞/최근": [_mean(ct, 0), _mean(ct, 1)],
                "승률 최근 신호/대조": [round(float((late(e) > 0).mean()), 2), round(float((late(ct) > 0).mean()), 2)],
                "수익 배수 최근 신호/대조": [pf(late(e)), pf(late(ct))]}
        cells.append(judged(e, ct, 1, cell))
    for r, q in zip(cells, bh([x["p"] for x in cells])):
        r["q"] = q
    out = results_dir()
    res = {"건수": d.groupby("sig").size().to_dict(), "매매형 건수": tdf.groupby("sig").size().to_dict(), "칸": cells}
    (out / "ichimoku.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "ichimoku_cells.csv", index=False, encoding="utf-8-sig")
    print(res["건수"], res["매매형 건수"])
    for r in cells:
        print(r["신호"], r["장세"], r["기간"], r["n 앞/최근"], r["신호 평균% 앞/최근"], r["대조 평균% 앞/최근"], r.get("차이 앞"), r.get("차이 최근"),
              r.get("차이 최근 CI"), r.get("차이 최근1"), r.get("차이 최근2"), r["판정"], r.get("q"), r.get("승률 최근 신호/대조", ""), r.get("수익 배수 최근 신호/대조", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
