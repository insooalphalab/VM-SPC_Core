"""9.323 연기금 · 기관 연속 매수 되돌림은 왜 생기나 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_pension_why.py   → results/pension_why.json · pension_why_cells.csv

9.321(validate_flow_scan2.py)의 base · 주체별 저장(flow_scan2_parts)을 다시 읽는다 — 수급 원자료를 새로 읽는 것은 4번(일별 신호)뿐.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track", _ROOT / "dart_events"):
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
from fundamentals import quarterly
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_flow_scan import SUBJ, subject_flow, wait_hub_window
from validate_flow_scan2 import CTRL, PARTS
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
rng = np.random.default_rng(0)


def keep(subj: str) -> dict:
    return pickle.load(open(PARTS / f"subj_{SUBJ.index(subj):02d}.pkl", "rb"))["keep"]


def fm(P, sel, val, H, cond, ctrl) -> pd.Series:
    d = pd.DataFrame({"date": P.date, "ind": P.ind, "y": P[f"x{H}"], "v": val, **{k: P[k] for k in ctrl}})[sel].dropna()
    if not cond:
        d["v"] = d.groupby("date").v.rank(pct=True) - 0.5
    cnt = d.groupby("date").v.transform("sum" if cond else "size")
    d = d[cnt >= (10 if cond else 100)]
    cols = ["y", "v"] + ctrl
    d[cols] = d[cols] - d.groupby(["date", "ind"], observed=True)[cols].transform("mean")
    d = d.sort_values("date")
    dates, starts = np.unique(d.date.to_numpy(), return_index=True)
    Y, X = d.y.to_numpy(float), d[["v"] + ctrl].to_numpy(float)
    out = []
    for a, b in zip(starts, list(starts[1:]) + [len(d)]):
        xs, ys = X[a:b], Y[a:b]
        out.append(np.nan if len(ys) < 50 or np.allclose(xs[:, 0], 0) else np.linalg.lstsq(xs, ys, rcond=None)[0][0])
    return pd.Series(out, index=pd.DatetimeIndex(dates)).dropna()


def series_cell(name, s: pd.Series, expect: str) -> dict:
    """계수 · 차이의 날짜 계열을 judge_diff 대신 judge로(0과 비교) — expect 방향(+ / −)."""
    from rejudge_top_rules import judge
    sgn = 1 if expect == "+" else -1
    df = pd.DataFrame({"code": "X", "entry_date": s.index, "R": sgn * s.to_numpy(float)})
    j = judge(df, rng)
    e, r = s[s.index < m.SPLIT], s[s.index >= m.SPLIT]
    from validate_flow_scan import boot_p
    return {"칸": name, "기대 방향": expect, "날 수 앞/최근": [len(e), len(r)], "값 앞/최근": [round(float(e.mean()), 3), round(float(r.mean()), 3)],
            "최근 CI(기대 방향 기준)": j.get("최근 CI"), "최근1/최근2(기대 방향)": [j.get("R 최근1"), j.get("R 최근2")], "판정": j["판정"], "p": boot_p(s, rng)}


def diff_cell(name, a: pd.DataFrame, b: pd.DataFrame, expect: str) -> dict:
    sgn = 1 if expect == "+" else -1
    A, B = a.assign(R=sgn * a.R), b.assign(R=sgn * b.R)
    ns = lambda x: [int((x.entry_date < m.SPLIT).sum()), int((x.entry_date >= m.SPLIT).sum())]
    mm = lambda x: [round(float(x[x.entry_date < m.SPLIT].R.mean()), 3), round(float(x[x.entry_date >= m.SPLIT].R.mean()), 3)]
    c = {"칸": name, "기대 방향": expect, "n 신호 · 비교": [ns(a), ns(b)], "평균 신호 · 비교 앞/최근": [mm(a), mm(b)]}
    if ns(a)[1] < 30 or ns(b)[1] < 30:
        return {**c, "판정": "표본 부족", "p": None}
    j = judge_diff(A[["code", "entry_date", "R"]], B[["code", "entry_date", "R"]], rng)
    return {**c, **{f"차이 {k}(기대 방향)": v for k, v in j.items() if k != "판정"}, "판정": j["판정"],
            "p": diff_p(A[["entry_date", "R"]], B[["entry_date", "R"]], rng)}


def part1(P) -> list:
    pen, fo, ins, ind = keep("연기금"), keep("외국인"), keep("기관합계"), keep("개인")
    adv = P.adv.to_numpy(float)
    with np.errstate(all="ignore"):
        extra = {"f5": fo["sum5"] / adv, "f20": fo["m4"], "i5": (ins["sum5"] - pen["sum5"]) / adv, "i20": ins["m4"] - pen["m4"],
                 "p5": ind["sum5"] / adv, "p20": ind["m4"]}
    for k, v in extra.items():
        P[f"q_{k}"] = (pd.Series(v, index=P.index).groupby(P.date).rank(pct=True) - 0.5).astype(np.float32)
    base = [f"q_{k}" for k in CTRL]
    full = base + [f"q_{k}" for k in extra]
    m6 = pd.Series(pen["m6"], index=P.index)
    f5 = pd.Series(fo["sum5"], index=P.index)
    rb = pd.Series(np.where(m6.isna() | f5.isna(), np.nan, ((m6 > 0.5) & (f5 < 0)).astype(float)), index=P.index)
    rc = pd.Series(np.where(m6.isna() | f5.isna(), np.nan, ((m6 > 0.5) & (f5 > 0)).astype(float)), index=P.index)
    cells = []
    for H in (20, 60):
        cells.append(series_cell(f"1a 연기금 연속 5일+ · 반대편까지 통제 · {H}일", fm(P, P.mo, m6, H, True, full), "−"))
    for H in (20, 60):
        cells.append(series_cell(f"1b 연기금 연속 5일+ ∧ 외국인 5일 순매도(받아 주기) · {H}일", fm(P, P.mo, rb, H, True, base), "−"))
        cells.append(series_cell(f"1c 연기금 연속 5일+ ∧ 외국인 5일 순매수(같이 삼) · {H}일", fm(P, P.mo, rc, H, True, base), "−"))
    for H in (20, 60):
        a = P[P.mo & (rb > 0.5)].assign(R=lambda z: z[f"x{H}"].astype(float))
        b = P[P.mo & (rc > 0.5)].assign(R=lambda z: z[f"x{H}"].astype(float))
        a, b = a.rename(columns={"date": "entry_date"}), b.rename(columns={"date": "entry_date"})
        cells.append(diff_cell(f"1d 원 초과 차이: 받아 주기 − 같이 삼 · {H}일", a.dropna(subset=["R"]), b.dropna(subset=["R"]), "−"))
    return cells


def part2() -> tuple[list, dict]:
    d = pd.read_csv(data_dir() / "_market" / "investor_kospi.csv", usecols=["date", "pension_amt"], dtype={"date": str})
    d.index = pd.to_datetime(d.date)
    k = load_bars(LONG_HISTORY, "069500")["close"]
    x = pd.DataFrame({"pen": d.pension_amt.astype(float)}).join(k.rename("k"), how="inner")
    pct = lambda s: s.rolling(250).apply(lambda w: (w[-1] >= w).mean(), raw=True)
    pos = x.pen > 0
    st = pos.groupby((~pos).cumsum()).cumsum()
    sig = {"하루 순매수 상위 20%": pct(x.pen) >= 0.8, "5일 누적 상위 20%": pct(x.pen.rolling(5).sum()) >= 0.8,
           "20일 누적 상위 20%": pct(x.pen.rolling(20).sum()) >= 0.8, "연속 순매수 5일째": st == 5}
    reg = regime().reindex(x.index, method="pad")
    dd = x.k / x.k.shift(20) - 1
    cells, aux = [], {}
    for H in (5, 20, 60):
        fwd = (x.k.shift(-H) / x.k - 1) * 100
        base = pd.DataFrame({"code": "K", "entry_date": x.index, "R": fwd}).dropna()
        base = base[base.entry_date >= START]
        for nm, s in sig.items():
            on = s.reindex(base.entry_date).fillna(False).to_numpy()
            cells.append(diff_cell(f"2 지수 · {nm} → 코스피 {H}일", base[on], base[~on], "+"))
            for lab, cond in (("하락장", reg == "하락장"), ("직전 20일 −5% 이하", dd <= -0.05)):
                c2 = cond.reindex(base.entry_date).fillna(False).to_numpy()
                aux.setdefault(f"{nm} · {H}일", {})[lab] = {"n": int((on & c2).sum()), "신호 평균%": round(float(base[on & c2].R.mean()), 3) if (on & c2).any() else None,
                                                           "같은 조건 평소%": round(float(base[c2].R.mean()), 3)}
    return cells, aux


def part3(P) -> tuple[list, dict]:
    fin = pd.read_csv(data_dir() / "_dart" / "financials.csv", dtype={"stock_code": str, "rcept_dt": str})
    fin["amount"] = pd.to_numeric(fin["amount"], errors="coerce")
    fin["add_amount"] = pd.to_numeric(fin["add_amount"], errors="coerce")
    op, rv = quarterly(fin, "op"), quarterly(fin, "rev")
    df = op.merge(rv[["stock_code", "year", "q", "value"]].rename(columns={"value": "rev"}), on=["stock_code", "year", "q"])
    df["year"], df["q"] = df.year.astype(int), df.q.astype(int)
    prev = df[["stock_code", "year", "q", "value"]].assign(year=lambda z: z.year + 1).rename(columns={"value": "op_prev"})
    df = df.merge(prev, on=["stock_code", "year", "q"])
    df = df[df.rev > 0]
    df["sue"] = (df.value - df.op_prev) / df.rev
    df = df.dropna(subset=["sue"])
    qend = pd.to_datetime(df.year.astype(str) + df.q.map({1: "0331", 2: "0630", 3: "0930", 4: "1231"}), format="%Y%m%d")
    df["qend"], df["rep"] = qend.to_numpy(), pd.to_datetime(df.rcept_dt, format="%Y%m%d")
    pre = pd.read_csv(data_dir() / "_dart" / "prelim.csv", dtype={"stock_code": str, "rcept_dt": str})
    pre["d"] = pd.to_datetime(pre.rcept_dt, format="%Y%m%d")
    pre = pre.groupby("stock_code").d.apply(lambda s: np.sort(s.to_numpy()))
    ann = []
    for qe, rp, sc in zip(df.qend, df.rep, df.stock_code):
        ds = pre.get(sc)
        a = rp
        if ds is not None:
            mm_ = ds[(ds > np.datetime64(qe)) & (ds <= np.datetime64(rp))]
            if len(mm_):
                a = pd.Timestamp(mm_[0])
        ann.append(a)
    df["ann"] = ann
    df["pct"] = df.groupby(df.ann.dt.to_period("Q")).sue.rank(pct=True)
    look = {sc: (g.ann.to_numpy(), g.pct.to_numpy()) for sc, g in df.sort_values("ann").groupby("stock_code")}
    pen, fo = keep("연기금"), keep("외국인")
    rows = P.mo.to_numpy()
    out = []
    for i in np.where(rows)[0]:
        sc, dt = str(P.code.iat[i]), P.date.iat[i]
        if sc not in look:
            continue
        a, p = look[sc]
        j = np.searchsorted(a, np.datetime64(dt), side="right")
        if j < len(a) and (a[j] - np.datetime64(dt)) <= np.timedelta64(120, "D"):
            out.append({"code": sc, "entry_date": dt, "R": p[j], "pen": pen["m6"][i], "fo": fo["m6"][i]})
    e = pd.DataFrame(out).dropna(subset=["pen"])
    cells = [diff_cell("3 연기금 연속 5일+ 종목의 다음 발표 분기 실적 서프라이즈 순위 − 나머지", e[e.pen > 0.5], e[e.pen < 0.5], "+")]
    ef = e.dropna(subset=["fo"])
    d_ = diff_cell("서술 · 외국인 연속 5일+ 종목 실적 순위 − 나머지", ef[ef.fo > 0.5], ef[ef.fo < 0.5], "+")
    return cells, {"외국인 비교(서술)": {k: v for k, v in d_.items() if k != "p"}, "실적 매칭 행": int(len(e))}


def part4() -> tuple[list, dict]:
    kb = load_bars(LONG_HISTORY, "069500")
    cal = kb.index[kb.index >= START]
    s = pd.Series(np.arange(len(cal)), index=cal)
    last5 = set(s.groupby(cal.to_period("M")).apply(lambda z: list(z.index[-5:])).sum())
    reb = set()
    for y in range(2016, 2027):
        for mth in (6, 12):
            fr = pd.date_range(f"{y}-{mth:02d}-01", periods=21, freq="D")
            fr = fr[fr.weekday == 4]
            if len(fr) < 2:
                continue
            t = cal.searchsorted(fr[1])
            reb |= set(cal[max(t - 10, 0):t + 11])
    ko, kc = kb.open.reindex(cal), kb.close.reindex(cal)
    rows = []
    for code in sorted(p.stem for p in (data_dir() / "_investor_detail").glob("*.csv")):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)
        sfl = subject_flow(code, "연기금")
        if sfl is None:
            continue
        x = b[["open", "close"]].join(sfl.rename("pen"), how="inner")
        x = x[x.index >= START]
        pos = x.pen > 0
        st = (pos.groupby((~pos).cumsum()).cumsum()).to_numpy()
        o, c, idx, n = x.open.to_numpy(float), x.close.to_numpy(float), x.index, len(x)
        last = -99
        for t in np.where(st == 5)[0]:
            if t - last < 20 or t + 60 >= n:
                continue
            last = t
            e, z = idx[t + 1], idx[t + 60]
            if e not in ko.index or z not in kc.index:
                continue
            ex = (c[t + 60] / o[t + 1] - 1) * 100 - (kc[z] / ko[e] - 1) * 100
            rows.append({"code": code, "entry_date": e, "R": ex, "win1": idx[t] in last5, "win2": idx[t] in reb})
    d = pd.DataFrame(rows)
    cells = [diff_cell("4① 월말 · 분기말 5거래일 신호 − 나머지 (60일 초과, 기대 = 차이 있음 → 음)", d[d.win1], d[~d.win1], "−"),
             diff_cell("4② 정기변경(6 · 12월 둘째 금요일 ±10거래일) 신호 − 나머지", d[d.win2], d[~d.win2], "−")]
    aux = {"신호 수": int(len(d)), "월말 5거래일 비율 신호 / 평소 날": [round(float(d.win1.mean()), 3), round(len(last5) / len(cal), 3)],
           "정기변경 창 비율 신호 / 평소 날": [round(float(d.win2.mean()), 3), round(len(reb) / len(cal), 3)],
           "60일 초과(코스피 대비) 전체 앞/최근": [round(float(d[d.entry_date < m.SPLIT].R.mean()), 3), round(float(d[d.entry_date >= m.SPLIT].R.mean()), 3)]}
    return cells, aux


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    wait_hub_window()
    P = pd.read_pickle(PARTS / "base.pkl")
    c1 = part1(P)
    print("part1", flush=True)
    wait_hub_window()
    c2, a2 = part2()
    print("part2", flush=True)
    wait_hub_window()
    c3, a3 = part3(P)
    print("part3", flush=True)
    del P
    wait_hub_window()
    c4, a4 = part4()
    print("part4", flush=True)
    cells = c1 + c2 + c3 + c4
    for c_, q in zip(cells, bh([c_.get("p") for c_ in cells])):
        c_["q"] = q
    res = {"칸": cells, "지수 보조": a2, "실적 보조": a3, "리밸런싱 보조": a4}
    out = results_dir()
    (out / "pension_why.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(cells).to_csv(out / "pension_why_cells.csv", index=False, encoding="utf-8-sig")
    for c_ in cells:
        print({k: v for k, v in c_.items() if k != "p"})
    print(json.dumps({"지수 보조": a2, "실적 보조": a3, "리밸런싱 보조": a4}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
