"""9.313 일목균형표 신호 겹침(합치) — docs/검증/02_패턴_레벨.md 사전 등록 그대로.

  python research/validate_ichimoku_confluence.py   → results/ichimoku_confluence.json · ichimoku_confluence_cells.csv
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
from universe_all import validation_codes
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh
from validate_trendlines import dedup, diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
REGS = ("상승장", "횡보·전환", "하락장")
HS = (20, 60)
CTRL = 0.03


def parts(h, l, c):
    """일목 요소(9 · 26 · 52) — 전환 · 기준 · 오늘 구름 상단 · 오늘 계산한 선행 A · B · 26일 전 종가."""
    hs, ls = pd.Series(h), pd.Series(l)
    mid = lambda n: ((hs.rolling(n).max() + ls.rolling(n).min()) / 2).to_numpy()
    tk, kj, b52 = mid(9), mid(26), mid(52)
    a = (tk + kj) / 2
    sh = lambda x: np.r_[np.full(26, np.nan), x[:-26]]
    A, B = sh(a), sh(b52)
    top = np.where(np.isnan(A) | np.isnan(B), np.nan, np.fmax(A, B))
    return tk, kj, top, a, b52, sh(c)


def weekly_ok(b: pd.DataFrame) -> np.ndarray:
    """⑤ 직전 완료 주의 주봉 종가 > 주봉 구름 상단 — 일봉 날짜에 맞춤(이번 주는 안 씀)."""
    w = b.resample("W-FRI").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    _, _, top, _, _, _ = parts(w.high.to_numpy(float), w.low.to_numpy(float), w.close.to_numpy(float))
    ok = pd.Series(np.where(np.isnan(top), np.nan, (w.close.to_numpy(float) > top).astype(float)), index=w.index).shift(1)
    lab = b.index + pd.to_timedelta((4 - b.index.weekday) % 7, unit="D")
    return ok.reindex(lab).to_numpy()


def first(cond, ok):
    return ok & cond & np.r_[False, ~(cond[:-1] & ok[:-1])] & np.r_[False, ok[:-1]]


def boot1(x: pd.DataFrame, rng) -> float | None:
    r = x[x.entry_date >= m.SPLIT].dropna(subset=["R"])
    if len(r) < 30:
        return None
    blk = np.busday_count(np.datetime64("2000-01-03"), r.entry_date.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = np.array([(y.R.sum(), len(y)) for _, y in r.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    mm = s[:, 0] / s[:, 1]
    return float(max(2 * min((mm <= 0).mean(), (mm >= 0).mean()), 1 / vb.N_BOOT))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    rows, pairs = [], []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = m.clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx, n = b.index, len(c)
        tk, kj, top, a, b52, c26 = parts(h, l, c)
        wk = weekly_ok(b)
        ok = ~(np.isnan(tk) | np.isnan(kj) | np.isnan(top) | np.isnan(b52) | np.isnan(c26) | np.isnan(wk))
        with np.errstate(invalid="ignore"):
            c1, c2, c3, c4, c5 = tk > kj, c > top, a > b52, c > c26, wk == 1

        def ret(e):                                       # e = 진입일(시가) → e + H − 1 종가
            if e >= n or not o[e] > 0 or e + max(HS) - 1 >= n:
                return None
            return {f"r{H}": (c[e + H - 1] / o[e] - 1) * 100 for H in HS}

        def add(kind, sub, t, e):
            if idx[t] >= START and (r := ret(e)):
                rows.append({"kind": kind, "sub": sub, "code": code, "date": idx[t], "entry_date": idx[e], **r})

        for t in np.where(dedup(first(c1 & c2 & c3 & c4 & c5, ok)))[0]:
            add("H1", "완전 일치", t, t + 1)
        tkx = dedup(first(c1, ok))
        for t in np.where(tkx)[0]:
            add("H2", int(c2[t]) + int(c3[t]) + int(c4[t]) + int(c5[t]), t, t + 1)
        for t in np.where(dedup(first(c2, ok)))[0]:
            add("S2", "일반", t, t + 1)
            add("H6", "주봉 위" if c5[t] else "주봉 아님", t, t + 1)
            if t >= 30 and t + 2 < n and (c[t - 30:t] <= top[t - 30:t]).sum() >= 20 and c[t + 1] > top[t + 1] and c[t + 2] > top[t + 2]:
                add("H3", "안착", t, t + 3)
        for t in np.where(dedup(first(c3, ok)))[0]:
            add("H4", "양운 전환", t, t + 1)
        for t in np.where(tkx & c2 & ~c4 & ok)[0]:
            if idx[t] < START:
                continue
            ri = ret(t + 1)
            u = next((u for u in range(t + 1, min(t + 21, n)) if c4[u]), None)
            rw = ret(u + 1) if u is not None else None
            pairs.append({"code": code, "entry_date": idx[min(t + 1, n - 1)], "confirmed": u is not None,
                          "wait_days": None if u is None else u - t, **({f"i{H}": ri[f"r{H}"] for H in HS} if ri else {}),
                          **({f"w{H}": rw[f"r{H}"] for H in HS} if rw else {})})
        for t in np.where(rng.random(n) < CTRL)[0]:
            add("ct", "대조", t, t + 1)
    d, p = pd.DataFrame(rows), pd.DataFrame(pairs)
    for x in (d, p):
        x["reg"] = reg.reindex(pd.DatetimeIndex(x.entry_date), method="pad").to_numpy()

    ns = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    mean2 = lambda x, col: [round(float(x[x.entry_date < m.SPLIT][col].mean()), 2) if len(x) else None,
                            round(float(x[x.entry_date >= m.SPLIT][col].mean()), 2) if len(x) else None]
    cells = []

    def dcell(hyp, rg, H, a, bb, la, lb):
        a2, b2 = a.assign(R=a[f"r{H}"]), bb.assign(R=bb[f"r{H}"])
        cell = {"가설": hyp, "장세": rg, "기간": H, f"n {la} 앞/최근": ns(a), f"n {lb} 앞/최근": ns(bb),
                f"{la} 평균% 앞/최근": mean2(a, f"r{H}"), f"{lb} 평균% 앞/최근": mean2(bb, f"r{H}")}
        if ns(a)[1] < 30 or ns(bb)[1] < 30:
            cell.update({"판정": "표본 부족", "p": None})
        else:
            j = judge_diff(a2[["code", "entry_date", "R"]], b2[["code", "entry_date", "R"]], rng)
            cell.update({f"차이 {k}": v for k, v in j.items() if k != "판정"})
            cell.update({"판정": j["판정"], "p": diff_p(a2[["entry_date", "R"]], b2[["entry_date", "R"]], rng)})
        cells.append(cell)

    for rg in REGS:
        R = d[d.reg == rg]
        ct = R[R.kind == "ct"]
        for H in HS:
            dcell("H1 완전 일치 − 대조", rg, H, R[R.kind == "H1"], ct, "신호", "대조")
            h2 = R[R.kind == "H2"]
            dcell("H2 T-K 골든: 나머지 4개 모두 − 2개 이하", rg, H, h2[h2["sub"] == 4], h2[h2["sub"].astype(int) <= 2], "4개", "2개 이하")
            dcell("H3 횡보 끝 구름 돌파 안착 − 일반 구름 돌파", rg, H, R[R.kind == "H3"], R[R.kind == "S2"], "안착", "일반")
            dcell("H4 구름 양운 전환 − 대조", rg, H, R[R.kind == "H4"], ct, "신호", "대조")
            h6 = R[R.kind == "H6"]
            dcell("H6 구름 돌파: 주봉 위 − 주봉 아님", rg, H, h6[h6["sub"] == "주봉 위"], h6[h6["sub"] == "주봉 아님"], "주봉 위", "주봉 아님")
            # H5 짝 비교
            pp = p[(p.reg == rg) & p.confirmed].dropna(subset=[f"i{H}", f"w{H}"])
            x = pp.assign(R=pp[f"w{H}"] - pp[f"i{H}"])[["code", "entry_date", "R"]]
            cell = {"가설": "H5 후행스팬 확인 대기 − 바로 매수(짝)", "장세": rg, "기간": H, "n 짝 앞/최근": ns(x),
                    "바로 평균% 앞/최근": mean2(pp, f"i{H}"), "기다림 평균% 앞/최근": mean2(pp, f"w{H}")}
            j = judge(x, rng)
            cell.update({f"차이 {k}": v for k, v in j.items() if k in ("R 앞", "R 최근", "최근 CI", "R 최근1", "R 최근2", "상위1% 뺀 최근", "상위1주 뺀 최근")})
            cell.update({"판정": j["판정"], "p": boot1(x, rng)})
            cells.append(cell)
    for r, q in zip(cells, bh([x["p"] for x in cells])):
        r["q"] = q

    # 서술: H2 계단, H5 확인 안 된 사건
    stair = {}
    for rg in REGS:
        h2 = d[(d.kind == "H2") & (d.reg == rg)]
        stair[rg] = {str(k): {"n": ns(g), "20일 앞/최근": mean2(g, "r20"), "60일 앞/최근": mean2(g, "r60")}
                     for k, g in h2.groupby(h2["sub"].astype(int))}
        ct = d[(d.kind == "ct") & (d.reg == rg)]
        stair[rg]["대조"] = {"n": ns(ct), "20일 앞/최근": mean2(ct, "r20"), "60일 앞/최근": mean2(ct, "r60")}
    unconf = {rg: {"사건": int((p.reg == rg).sum()), "20일 안 확인 비율": round(float(p[p.reg == rg].confirmed.mean()), 3),
                   "평균 대기일": round(float(p[(p.reg == rg) & p.confirmed].wait_days.mean()), 1),
                   "확인 안 된 사건 바로 산 20일 앞/최근": mean2(p[(p.reg == rg) & ~p.confirmed], "i20")} for rg in REGS}
    res = {"건수": d.groupby("kind").size().to_dict(), "H5 짝": int(len(p)), "칸": cells, "H2 계단": stair, "H5 확인 안 됨": unconf}
    out = results_dir()
    (out / "ichimoku_confluence.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "ichimoku_confluence_cells.csv", index=False, encoding="utf-8-sig")
    print(res["건수"], res["H5 짝"])
    for r in cells:
        print({k: v for k, v in r.items() if k not in ("p",) and not k.startswith("차이 최근1") and not k.startswith("차이 상위")})
    print(json.dumps(stair, ensure_ascii=False))
    print(json.dumps(unconf, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
