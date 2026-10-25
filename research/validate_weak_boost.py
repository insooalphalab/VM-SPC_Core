"""9.306 – 9.309 약하지만 일관된 결과에 이유 있는 조건 붙이기 — docs/검증/05_장세.md 사전 등록 그대로.

  9.306 외국인 + 기관 20일 순매수 상위 숏 · 하위 롱: 극단 5% · 가격 동반 · 3개월 보유 (+ 칩용 숏 다리)
  9.307 삼성 · 하이닉스 큰 갭 되돌림: 과한 갭(갭 ÷ |SOXX|) · 이미 달린 상태
  9.308 20일 하위 테마 ETF 지속 약세: 약한 장세 · 미국 연관 섹터 동반 약세
  9.309 미국 급등락 · 국내 반대 상태 따라잡기: |σ| ≥ 2 (당일 · 3일)
  채택 = 변형 칸 q ≤ 0.10 · 검증됨(최근경향) 그리고 변형 − 원래(나머지) 차이 검증됨(최근경향), 조건 뒤 표본 30% 이상.

  python research/validate_weak_boost.py   → results/weak_boost.json · weak_boost_cells.csv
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

import validate_box as vb
import validate_cross_section2 as cs2
import validate_hub_hypo as hh
import validate_hub_themes2 as v2
from rejudge_top_rules import judge, judge_diff
from validate_compression_regime import regime
from validate_factor_shape import panel
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars

from themes import GROUPS, _watchlist    # noqa: E402
from us_themes import KR_LINK            # noqa: E402

START = pd.Timestamp("2016-01-01")
KEYS = ["code", "entry_date", "R"]
CELLS: list[dict] = []
DIFFS: list[dict] = []
RNG = np.random.default_rng(0)


def cell(name: str, x: pd.DataFrame, item: str, share: float | None = None) -> dict:
    x = x.dropna(subset=["R"])
    if share is not None and share < 0.30:
        c = {"칸": name, "항목": item, "n": int(len(x)), "표본 비율": round(share, 3), "판정": "판단 불가(표본 30% 미만)", "p": None}
    else:
        j = judge(x[KEYS], RNG)
        c = {"칸": name, "항목": item, "n": int(len(x)), "표본 비율": None if share is None else round(share, 3),
             "평균": round(float(x.R.mean()), 3) if len(x) else None, "R 앞": j.get("R 앞"), "R 최근1": j.get("R 최근1"),
             "R 최근2": j.get("R 최근2"), "R 최근": j.get("R 최근"), "최근 CI": j.get("최근 CI"), "상위1% 뺀": j.get("상위1% 뺀 최근"),
             "상위1주 뺀": j.get("상위1주 뺀 최근"), "승률": j.get("승률(R>0)"), "수익 배수": j.get("수익 배수"), "판정": j.get("판정"),
             "p": v2.boot_p(x, False)}
    CELLS.append(c)
    print(name, c["n"], c.get("평균"), c.get("R 앞"), c.get("R 최근1"), c.get("R 최근2"), c.get("최근 CI"), c["판정"], flush=True)
    return c


def dif(name: str, a: pd.DataFrame, b: pd.DataFrame, paired: bool = False) -> dict:
    if paired:                                   # 같은 달 짝 — 차이 시계열에 judge
        j = judge(a.assign(R=a.R.to_numpy() - b.set_index("entry_date").R.reindex(a.entry_date).to_numpy()).dropna(subset=["R"])[KEYS], RNG)
        d = {"칸": name, "앞": j.get("R 앞"), "최근1": j.get("R 최근1"), "최근2": j.get("R 최근2"), "최근": j.get("R 최근"),
             "최근 CI": j.get("최근 CI"), "판정": j.get("판정")}
    else:
        a, b = a.dropna(subset=["R"]), b.dropna(subset=["R"])
        if len(a) < 10 or len(b) < 10:
            d = {"칸": name, "판정": "표본 부족"}
        else:
            j = judge_diff(a[KEYS], b[KEYS], RNG)
            d = {"칸": name, "앞": j["앞"], "최근1": j["최근1"], "최근2": j["최근2"], "최근": j["최근"], "최근 CI": j["최근 CI"], "판정": j["판정"]}
    DIFFS.append(d)
    print("  차이", name, d.get("앞"), d.get("최근"), d.get("최근 CI"), d["판정"], flush=True)
    return d


# ── 9.306 ─────────────────────────────────────────────────
def ls(sig, fwd, frac, lag=1, short_extra=None):
    rows, hist = [], []
    for t in sig.index:
        s = sig.loc[t].dropna()
        f = fwd.loc[t].reindex(s.index)
        s, f = s[f.notna()], f[f.notna()]
        if len(s) < 100:
            hist.append((pd.Index([]), pd.Index([])))
            continue
        k = max(1, int(len(s) * frac))
        order = s.sort_values()
        lo, hi = order.index[:k], order.index[-k:]                     # 롱 = 순매수 하위, 숏 = 상위
        if short_extra is not None:
            hi = hi[short_extra.loc[t].reindex(hi).fillna(False).to_numpy(bool)]
        if len(hi) < 5:
            hist.append((lo, hi))
            continue
        prev = hist[-lag] if len(hist) >= lag else (pd.Index([]), pd.Index([]))
        turn = sum(len(cur.symmetric_difference(p)) / max(len(cur), 1) for cur, p in ((lo, prev[0]), (hi, prev[1])))
        gross = (f[lo].mean() - f[hi].mean()) * 100
        rows.append({"code": "ls", "entry_date": t, "gross": gross, "R": gross - 0.15 * turn, "turn": turn,
                     "warn": (f.mean() - f[hi].mean()) * 100})
        hist.append((lo, hi))
    return pd.DataFrame(rows)


def item306(reg) -> dict:
    vb.BLOCK = 63
    P = panel()
    c = P["close"]
    sh = pd.read_csv(data_dir() / "_dart" / "shares_validation.csv", dtype={"stock_code": str}).set_index("stock_code")["shares"]
    c = c[[x for x in c.columns if x in sh.index]]
    mcap = c * sh.reindex(c.columns)
    s = pd.Series(range(len(c.index)), index=c.index)
    me = c.index[s.groupby(c.index.to_period("M")).max().to_numpy()]
    idx = me[me >= START][:-3]
    F = cs2.flow_panel(list(c.columns), c.index)
    S3 = ((F["외국인"] + F["기관합계"]).rolling(20, min_periods=15).sum() * 1e6 / mcap).reindex(idx)
    cm = c.reindex(me)
    fwd1 = (cm.shift(-1) / cm - 1).reindex(idx)
    fwd3 = (cm.shift(-3) / cm - 1).reindex(idx)
    r20 = (c / c.shift(20) - 1).reindex(idx)
    hot = r20.ge(r20.quantile(0.7, axis=1), axis=0)
    base = ls(S3, fwd1, 0.10)
    va = ls(S3, fwd1, 0.05)
    vbp = ls(S3, fwd1, 0.10, short_extra=hot)
    vc = ls(S3, fwd3, 0.10, lag=3)
    vc_m = vc.assign(R=vc.R / 3)                                     # 월 환산
    res = {"원래": cell("9.306 원래 · 상위 10% 숏 · 하위 10% 롱(비용 뒤)", base, "9.306"),
           "(a)": cell("9.306 (a) 극단 5%", va, "9.306"),
           "(b)": cell("9.306 (b) 숏 = 상위 10% ∧ 20일 수익 상위 30%", vbp, "9.306", float((vbp.entry_date.size and 1) and 1.0)),
           "(c)": cell("9.306 (c) 3개월 보유(월 환산)", vc_m, "9.306")}
    # (b) 표본 비율: 숏 다리 종목 수 비교(원래 숏 다리 대비)
    for nm, v in (("(a)", va), ("(b)", vbp), ("(c)", vc_m)):
        dif(f"9.306 {nm} − 원래", v, base, paired=True)
    for nm, v in (("원래", base), ("(a)", va), ("(b)", vbp)):
        res[f"칩 {nm}"] = cell(f"9.306 칩용 숏 다리 경고 {nm}(790 평균 − 그 종목, 비용 없음)", v.assign(R=v.warn), "9.306 칩")
    return res


# ── 9.307 ─────────────────────────────────────────────────
def item307(reg) -> dict:
    vb.BLOCK = 20
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    q = hh.us_bars("QQQ").close.pct_change() * 100
    sx = hh.us_bars("SOXX").close.pct_change() * 100
    us = pd.DataFrame({"q": q, "s": sx}).dropna(how="all")
    ld = [hh.kr(cd, cal) for cd in ("005930", "000660")]
    gap = sum(b.open / b.close.shift(1) - 1 for b in ld) / 2 * 100
    oc = sum(b.close / b.open - 1 for b in ld) / 2 * 100
    p5 = sum(b.close.shift(1) / b.close.shift(6) - 1 for b in ld) / 2 * 100
    rows = []
    for D in us.index:
        up, dn = us.loc[D].max() >= 2.5, us.loc[D].min() <= -2.5
        if not (up or dn):
            continue
        k = hh.next_k(cal, D)
        if k is None:
            continue
        g = gap.iloc[k]
        if pd.isna(g) or not ((up and g >= 1.5) or (dn and g <= -1.5)):
            continue
        sg = -1 if g > 0 else 1
        rows.append({"code": "lead", "entry_date": cal[k], "R": sg * oc.iloc[k] - 0.25, "ratio": abs(g) / max(abs(sx.get(D, np.nan)), 0.5),
                     "ran": np.sign(g) * p5.iloc[k] > 0, "reg": reg.get(cal[k - 1])})
    ev = pd.DataFrame(rows).drop_duplicates("entry_date")
    ev = ev[ev.entry_date >= START].reset_index(drop=True)
    med = ev.ratio.expanding().median().shift(1)
    ev["over"] = (ev.ratio > med) & (ev.index >= 20)
    ev.loc[ev.index < 20, "over"] = np.nan
    res = {"원래": cell("9.307 원래 · 대장주 큰 갭 반대 매매(비용 0.25)", ev, "9.307")}
    a = ev[ev.over == True]                                          # noqa: E712
    rest_a = ev[ev.over == False]                                    # noqa: E712
    res["(a)"] = cell("9.307 (a) 과한 갭(갭 ÷ |SOXX| 그때까지 중앙값 위)", a, "9.307", len(a) / len(ev))
    dif("9.307 (a) − 나머지", a, rest_a)
    b = ev[ev.ran]
    res["(b)"] = cell("9.307 (b) 직전 5일 같은 방향으로 이미 달림", b, "9.307", len(b) / len(ev))
    dif("9.307 (b) − 나머지", b, ev[~ev.ran])
    return res


# ── 9.308 ─────────────────────────────────────────────────
def item308(reg) -> dict:
    vb.BLOCK = 20
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    wl = _watchlist()
    tgt = {t["basket_name"]: t["target"]["code"] for t in wl["themes"].values()}
    cc, FO = {}, {}
    for g, baskets, _ in GROUPS:
        codes = [tgt[b] for b in baskets if b.endswith("_to_etf") and b in tgt]
        bars = [b for b in (load_bars(LONG_HISTORY, cd) for cd in codes) if b is not None and b.index[0] <= pd.Timestamp("2018-12-31")]
        if not bars:
            continue
        C = pd.DataFrame({i: b.close for i, b in enumerate(bars)}).reindex(cal)
        O = pd.DataFrame({i: b.open for i, b in enumerate(bars)}).reindex(cal)
        O = O.where(O > 0)
        cc[g] = (C / C.shift(1) - 1).mean(1) * 100
        FO[g] = (C.shift(-19) / O - 1).mean(1) * 100
    cc, FO = pd.DataFrame(cc), pd.DataFrame(FO)
    R = v2.rel(FO)
    n = cc.shape[1]
    okd = cc.notna().sum(1) >= n - 2
    lv = np.log1p(cc.fillna(0) / 100).cumsum()
    m = (lv - lv.shift(20))[okd].loc[START:]
    low = m.rank(axis=1, ascending=True) <= 3
    # 미국 연관 섹터 20일 수익(미국 날짜 < 국내 날짜)
    US = v2.us_sectors()
    u20 = pd.DataFrame({th: s["close"] / s["close"].shift(20) - 1 for th, s in US.items()})
    inv = {}
    for us_th, kr_th in KR_LINK.items():
        inv.setdefault(kr_th, []).append(us_th)
    rows = []
    for t in low.index:
        nxt = cal.searchsorted(t, side="right")
        if nxt >= len(cal):
            continue
        prev_us = u20.loc[:t - pd.Timedelta(days=1)].tail(1)
        med = float(prev_us.median(axis=1).iloc[0]) if len(prev_us) else np.nan
        for th in low.columns[low.loc[t].fillna(False).to_numpy(bool)]:
            r = R.at[cal[nxt], th] if cal[nxt] in R.index else np.nan
            links = [u for u in inv.get(th, []) if u in prev_us.columns]
            uw = (float(prev_us[links].mean(axis=1).iloc[0]) < med) if links and len(prev_us) else None
            rows.append({"code": th, "entry_date": t, "R": -r, "reg": reg.get(t), "us_weak": uw})
    ev = pd.DataFrame(rows)
    res = {"원래": cell("9.308 원래 · 테마 ETF 20일 하위 3 → 20일 더 약함(약할수록 +)", ev, "9.308")}
    a = ev[ev.reg.isin(["하락장", "횡보·전환"])]
    res["(a)"] = cell("9.308 (a) 하락장 · 횡보·전환에서만", a, "9.308", len(a) / len(ev))
    dif("9.308 (a) − 나머지", a, ev[~ev.reg.isin(["하락장", "횡보·전환"])])
    b = ev[ev.us_weak == True]                                       # noqa: E712
    res["(b)"] = cell("9.308 (b) 연관 미국 섹터 20일도 중앙값 아래", b, "9.308", len(b) / len(ev))
    dif("9.308 (b) − 나머지", b, ev[ev.us_weak != True])            # noqa: E712
    return res


# ── 9.309 ─────────────────────────────────────────────────
def item309(reg) -> dict:
    vb.BLOCK = 20
    cal = reg.index[reg.index >= pd.Timestamp("2015-01-01")]
    K = v2.kr_panels(cal)
    US = v2.us_sectors()
    ev = v2.us_events(US, cal, "1.5σ")
    ev = ev[ev.entry_date >= START].copy()
    ev["oc"] = v2.pick(v2.rel(K["oc"]), ev.entry_date, ev.theme)
    ev["fo3"] = v2.pick(v2.rel(K["FO"][3]), ev.entry_date, ev.theme)
    prev = cal[cal.searchsorted(ev.entry_date) - 1]
    hi, lo = v2.pick(K["rank"], prev, ev.theme), v2.pick(K["rank_lo"], prev, ev.theme)
    conf = (((ev.dir > 0) & (lo <= 5)) | ((ev.dir < 0) & (hi <= 5))).to_numpy()
    c = ev[conf].copy()
    big = c.z.abs() >= 2
    res = {}
    for m, mn in (("oc", "당일 시가→종가"), ("fo3", "K 시가→3일")):
        x = c.assign(R=c.dir * c[m])
        res[f"원래 {mn}"] = cell(f"9.309 원래 · 국내 반대 상태 1.5σ 이상 · {mn}", x, "9.309")
        res[f"(a) {mn}"] = cell(f"9.309 2σ 이상 · {mn}", x[big.to_numpy()], "9.309", float(big.mean()))
        dif(f"9.309 2σ − 1.5 – 2σ · {mn}", x[big.to_numpy()], x[~big.to_numpy()])
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg = regime()
    res = {"9.306": item306(reg), "9.307": item307(reg), "9.308": item308(reg), "9.309": item309(reg)}
    qs = v2.bh([c["p"] for c in CELLS])
    for c, q in zip(CELLS, qs):
        c["q"] = q
    pd.DataFrame(CELLS).to_csv(results_dir() / "weak_boost_cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(DIFFS).to_csv(results_dir() / "weak_boost_diffs.csv", index=False, encoding="utf-8-sig")
    res["칸"], res["차이"] = CELLS, DIFFS
    (results_dir() / "weak_boost.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for c in CELLS:
        print("Q", c["칸"], c.get("q"), c["판정"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
