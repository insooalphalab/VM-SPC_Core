"""9.334 매크로 체크리스트를 흐름 · 추세 단위로 — 체크별 방향 · 형태(앞에서 고르고 최근 확인), 앞서기 · 뒤따르기, 흐름 부담 vs 수준 부담
— docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_macro_flow.py   → results/macro_flow.json · macro_flow_checks.csv

판정 표본 2016 – (앞 2016-01 – 2021-05, 최근 2021-06 – ). 2000 – 2015는 순위 창 기준선, 2006 – 2015 결과는 서술만.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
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
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_macro_checklist import HUB, OAS, STALE, burden, checks, positions, series
from validate_trendlines import diff_p

import checklist as ck

START, OLD0, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2006-01-01"), pd.Timestamp("2015-12-31")
FORMS = ("L1", "L3", "L5", "L10", "F3", "F6", "F12", "Q")
HZ = {3: 63, 6: 126, 12: 252}
BLK = {3: 63, 6: 126, 12: 252}


def underlying(df, c) -> pd.Series | None:
    """한 달 · 3개월 가격 변화 체크 → 원래 가격(비율) 시리즈."""
    q = getattr(c["fn"], "__qualname__", "")
    cl = [x.cell_contents for x in (c["fn"].__closure__ or [])]
    if q.startswith("chg_pct"):
        s = ck.S(df, cl[0])
    elif q.startswith("rel_pct"):
        s = (ck.S(df, cl[0]) / ck.S(df, cl[1])).dropna()
    else:
        return None
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def monthly(s: pd.Series, fq: str, months) -> pd.Series:
    idx, v = s.index, s.to_numpy(float)
    out = np.full(len(months), np.nan)
    for i, t in enumerate(months):
        j = idx.searchsorted(t, side="right")
        if j and (t - idx[j - 1]).days <= STALE[fq]:
            out[i] = v[j - 1]
    return pd.Series(out, index=months)


def zchg(x: pd.Series, k: int, pct: bool) -> pd.Series:
    ch = (x / x.shift(k) - 1) * 100 if pct else x - x.shift(k)
    sd = ch.expanding(36).std()
    return ch / sd


def spear(a, b) -> float:
    z = pd.DataFrame({"a": a, "b": b}).dropna()
    return float(z.a.rank().corr(z.b.rank())) if len(z) >= 24 else np.nan


def tert_judge(val: pd.Series, y: pd.Series, sel, H, rng) -> dict:
    """val이 클수록 부담(약함 기대). 하위 1/3 − 상위 1/3."""
    z = pd.DataFrame({"v": val, "y": y})[sel].dropna()
    if len(z) < 24:
        return {"판정": "표본 부족", "p": None}
    lo, hi = z.v.quantile(1 / 3), z.v.quantile(2 / 3)
    A = pd.DataFrame({"code": "K", "entry_date": z.index[z.v <= lo], "R": z.y[z.v <= lo].to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": z.index[z.v >= hi], "R": z.y[z.v >= hi].to_numpy()})
    if min(len(A), len(B)) < 6:
        return {"판정": "표본 부족", "p": None}
    vb.BLOCK = BLK[H]
    j = judge_diff(A, B, rng)
    return {"하위 − 상위 1/3": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    months = pd.DatetimeIndex(pd.Series(k.index, index=k.index).groupby(k.index.to_period("M")).max().to_numpy())
    months = months[months >= OLD0]
    c_ = k.to_numpy(float)
    pos = k.index.searchsorted(months, side="right") - 1
    Y, DD = {}, {}
    for h, n in HZ.items():
        r, dd = np.full(len(months), np.nan), np.full(len(months), np.nan)
        ok = pos + n < len(c_)
        r[ok] = (c_[pos[ok] + n] / c_[pos[ok]] - 1) * 100
        for i in np.where(ok)[0]:
            dd[i] = (c_[pos[i] + 1:pos[i] + n + 1].min() / c_[pos[i]] - 1) * 100
        Y[h], DD[h] = pd.Series(r, index=months), pd.Series(dd, index=months)
    back6 = pd.Series(np.where(pos >= 126, c_[pos] / c_[np.maximum(pos - 126, 0)] - 1, np.nan) * 100, index=months)
    mret = pd.Series(c_[pos], index=months).pct_change() * 100
    judge_m = months >= START
    pre, rec, old = (months >= START) & (months < m.SPLIT), months >= m.SPLIT, (months >= OLD0) & (months <= OLD1)
    cs = checks()
    rows, forms_all = [], {}
    for i, c in enumerate(cs):
        s = series(df, c)
        base = {"카드": c["card"], "체크": c["label"], "주기": c["fq"], "지금 방향": c["d"], "보조": c["aux"]}
        if s.empty:
            rows.append({**base, "권고": "값 없음"})
            continue
        mv = monthly(s, c["fq"], months)
        u = underlying(df, c)
        flowsrc, pct = (monthly(u, "d", months), True) if u is not None else (mv, False)
        F = {f"L{w}": positions(s, c["fq"], months, w, True, c["d"]) for w in (1, 3, 5, 10)}
        for kk in (3, 6, 12):
            F[f"F{kk}"] = zchg(flowsrc, kk, pct)
        ch6 = (flowsrc / flowsrc.shift(6) - 1) if pct else flowsrc - flowsrc.shift(6)
        F["Q"] = ((F["L5"] >= 0.5).astype(float) + (ch6 > 0).astype(float)).where(F["L5"].notna() & ch6.notna())
        forms_all[i] = F
        rho_pre = {f: spear(F[f][pre], Y[6][pre]) if F[f][pre].notna().sum() >= 36 else np.nan for f in FORMS}
        rho_rec = {f: spear(F[f][rec], Y[6][rec]) for f in FORMS}
        valid = {f: v for f, v in rho_pre.items() if np.isfinite(v)}
        if not valid:
            rows.append({**base, "권고": "앞 표본 부족", "첫 값": str(s.index.min().date())})
            continue
        best = max(valid, key=lambda f: abs(valid[f]))
        dr = 1 if valid[best] < 0 else -1          # 부담 방향
        conf = tert_judge(dr * F[best], Y[6], rec, 6, rng)
        same = bool(np.sign(rho_rec[best]) == np.sign(valid[best])) if np.isfinite(rho_rec[best]) else None
        if conf["판정"] in ("검증됨", "최근경향", "약함"):
            rec_ = f"{'+' if dr > 0 else '−'} · {best}"
        elif conf["판정"] == "표본 부족":
            rec_ = f"판단 불가({best})"
        elif same is False:
            rec_ = "빼기"
        else:
            rec_ = f"참고 {'+' if dr > 0 else '−'} · {best}"
        # 앞서기 · 뒤따르기(2016 – )
        d6 = ch6 * (100 if pct else 1)
        xc = {}
        for lag in range(-12, 13):
            xc[lag] = spear(d6[judge_m], back6.shift(-lag)[judge_m])
        xcv = {kk: v for kk, v in xc.items() if np.isfinite(v)}
        bk = max(xcv, key=lambda kk: abs(xcv[kk])) if xcv else None
        # 서술: 국면 동시 · 전환
        q = F["Q"]
        quad = {}
        lv, up = (F["L5"] >= 0.5), (ch6 > 0)
        for nm, msk in (("수준 상 · 상승", lv & up), ("수준 상 · 하락", lv & ~up), ("수준 하 · 상승", ~lv & up), ("수준 하 · 하락", ~lv & ~up)):
            msk = msk & q.notna() & judge_m
            quad[nm] = {"달 수": int(msk.sum()), "동시 월수익%": round(float(mret.shift(-1)[msk].mean()), 2) if msk.sum() else None,
                        "다음 6개월%": round(float(Y[6][msk].mean()), 2) if msk.sum() else None}
        ma12 = flowsrc.rolling(12).mean()
        sl = np.sign(ma12.diff())
        turn_up = (sl > 0) & (sl.shift(1) <= 0)
        turn_dn = (sl < 0) & (sl.shift(1) >= 0)
        tu = turn_up.astype(float).rolling(7, min_periods=1).max() > 0
        td = turn_dn.astype(float).rolling(7, min_periods=1).max() > 0
        rows.append({**base, "첫 값": str(s.index.min().date()), "흐름 기준": "원래 가격(비율) % 변화" if pct else "값 변화",
                     "앞 ρ(6개월)": {f: round(v, 3) for f, v in rho_pre.items() if np.isfinite(v)}, "최근 ρ(6개월)": {f: round(v, 3) for f, v in rho_rec.items() if np.isfinite(v)},
                     "고른 형태": best, "권하는 방향": "+" if dr > 0 else "−", "고른 형태 앞 · 최근 ρ": [round(valid[best], 3), round(rho_rec[best], 3) if np.isfinite(rho_rec[best]) else None],
                     "최근 부호 일치": same, "최근 확인": conf, "판정": conf["판정"], "p": conf.get("p"), "권고": rec_,
                     "무작위 형태 부호 일치 비율": round(float(np.mean([np.sign(rho_rec[f]) == np.sign(rho_pre[f]) for f in FORMS if np.isfinite(rho_pre[f]) and np.isfinite(rho_rec[f])])), 3)
                     if any(np.isfinite(rho_pre[f]) and np.isfinite(rho_rec[f]) for f in FORMS) else None,
                     "앞서기(체크 6개월 변화 ↔ KODEX 6개월 수익) 최대 k · ρ": [bk, round(xcv[bk], 3) if bk is not None else None],
                     "k = 0 · +6 · −6 ρ": [round(xc[0], 3) if np.isfinite(xc[0]) else None, round(xc[6], 3) if np.isfinite(xc[6]) else None, round(xc[-6], 3) if np.isfinite(xc[-6]) else None],
                     "국면(2016 – )": quad,
                     "전환 뒤 0 – 6개월 다음 6개월% (상향 · 하향 · 나머지)": [round(float(Y[6][tu & judge_m].mean()), 2), round(float(Y[6][td & judge_m].mean()), 2),
                                                                    round(float(Y[6][~tu & ~td & judge_m].mean()), 2)],
                     "2006 – 2015 고른 형태 ρ(서술)": round(spear(F[best][old], Y[6][old]), 3) if F[best][old].notna().sum() >= 24 else None,
                     "_dr": dr})
    cand = [r for r in rows if r.get("p") is not None]
    for r_, qv in zip(cand, bh([r["p"] for r in cand])):
        r_["q"] = qv
    print("checks done", flush=True)
    # D 묶음
    def sig(i, f, dr):
        x = forms_all[i][f]
        v = 2 * x - 1 if f.startswith("L") else (x / 2).clip(-1, 1) if f.startswith("F") else x - 1
        return dr * v
    use = {i: r for i, r in enumerate(rows) if not cs[i]["aux"] and "_dr" in r and r["권고"] not in ("빼기",) and not r["권고"].startswith("판단 불가")}
    S_all = pd.DataFrame({i: sig(i, r["고른 형태"], r["_dr"]) for i, r in use.items()})
    flow = S_all.mean(1) * 50 + 50
    P5 = {(i, 5): positions(series(df, c), c["fq"], months, 5, False, c["d"]) if not series(df, c).empty else pd.Series(np.nan, index=months)
          for i, c in enumerate(cs) if not c["aux"]}
    level = burden(P5, cs, 5, 0.90, 0.55, "A", False)
    D = []
    for nm, b in (("흐름 부담(전체)", flow), ("수준 부담(9.333 설정)", level)):
        for h in (3, 6, 12):
            D.append({"칸": f"{nm} · {h}개월", **tert_judge(b, Y[h], rec, h, rng),
                      "앞 하위 − 상위 1/3": round(float(Y[h][pre & (b <= b[pre].quantile(1 / 3))].mean() - Y[h][pre & (b >= b[pre].quantile(2 / 3))].mean()), 3),
                      "낙폭 차이(하위 − 상위) 최근": round(float(DD[h][rec & (b <= b[rec].quantile(1 / 3))].mean() - DD[h][rec & (b >= b[rec].quantile(2 / 3))].mean()), 3),
                      "스피어만 앞 · 최근": [round(spear(b[pre], Y[h][pre]), 3), round(spear(b[rec], Y[h][rec]), 3)],
                      "2006 – 2015 하위 − 상위 1/3(서술)": round(float(Y[h][old & (b <= b[old].quantile(1 / 3))].mean() - Y[h][old & (b >= b[old].quantile(2 / 3))].mean()), 3) if b[old].notna().sum() >= 24 else None})
    cardD = []
    for no, title, _, _cs in ck.CARDS:
        ids = [i for i in use if cs[i]["card"] == no]
        if not ids:
            cardD.append({"칸": f"카드 {no} {title} 흐름 부담 · 6개월", "판정": "체크 없음", "p": None})
            continue
        b = S_all[ids].mean(1) * 50 + 50
        cardD.append({"칸": f"카드 {no} {title} 흐름 부담 · 6개월", "체크 수": len(ids), **tert_judge(b, Y[6], rec, 6, rng),
                      "앞 하위 − 상위 1/3": round(float(Y[6][pre & (b <= b[pre].quantile(1 / 3))].mean() - Y[6][pre & (b >= b[pre].quantile(2 / 3))].mean()), 3),
                      "2006 – 2015 하위 − 상위(서술)": round(float(Y[6][old & (b <= b[old].quantile(1 / 3))].mean() - Y[6][old & (b >= b[old].quantile(2 / 3))].mean()), 3) if b[old].notna().sum() >= 24 else None})
    fam = D + cardD
    for r_, qv in zip(fam, bh([r.get("p") for r in fam])):
        r_["q"] = qv
    pairdiff = (flow - level)
    chance = {"고른 형태 앞 · 최근 ρ 부호 일치 비율": round(float(np.mean([r["최근 부호 일치"] for r in rows if r.get("최근 부호 일치") is not None])), 3),
              "무작위 형태 부호 일치 비율(체크 평균)": round(float(np.nanmean([r["무작위 형태 부호 일치 비율"] for r in rows if r.get("무작위 형태 부호 일치 비율") is not None])), 3),
              "C 판정 칸 수": len(cand), "D 칸 수": len(fam)}
    for r in rows:
        r.pop("_dr", None)
    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "macro_flow_checks.csv", index=False, encoding="utf-8-sig")
    res = {"월말 판정 표본(앞 · 최근)": [int(pre.sum()), int(rec.sum())], "C 체크별": rows, "D 묶음": fam, "우연 기대": chance,
           "흐름 · 수준 부담 상관(2016 – )": round(spear(flow[judge_m], level[judge_m]), 3)}
    (out / "macro_flow.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"D": fam, "우연": chance}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
