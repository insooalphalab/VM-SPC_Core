"""9.337 허브 매크로 새 23체크 흐름 방식 검증 + 지금 점수에 더하기 — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_macro_new23.py   → results/macro_new23.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
HUB = _Path(r"C:\Users\USER\Desktop\New toy\VM-Hub\4_macro")
_sys.path.insert(0, str(HUB))

import json
import sys
import warnings

import numpy as np
import pandas as pd

import checklist as ck
import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge_diff
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars
from validate_hub_themes2 import bh
from validate_trendlines import diff_p

START, OLD1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2015-12-31")
FORMS = ("L1", "L3", "L5", "L10", "F3", "F6", "F12", "Q")

STALE = {"d": 10, "w": 21, "m": 100, "q": 140}          # 9.333 허브 기준(오래됨 일수) — 허브 checklist.py가 바뀌어도 그대로 쓰려고 여기 둠
OBS = {"d": 252, "w": 52, "m": 12, "q": 4}


def positions(s, fq, months, years, raw, d):
    n = OBS[fq] * years
    vals, idx = s.to_numpy(float), s.index
    out = np.full(len(months), np.nan)
    for i, t in enumerate(months):
        j = idx.searchsorted(t, side="right")
        if j == 0 or (t - idx[j - 1]).days > STALE[fq] + 31 * 4:
            continue
        w = vals[max(0, j - n):j]
        if len(w) < n * 0.5:
            continue
        out[i] = (w <= w[-1]).mean() if (raw or d > 0) else (w >= w[-1]).mean()
    return pd.Series(out, index=months)


def monthly(s, fq, months):
    idx, v = s.index, s.to_numpy(float)
    out = np.full(len(months), np.nan)
    for i, t in enumerate(months):
        j = idx.searchsorted(t, side="right")
        if j and (t - idx[j - 1]).days <= STALE[fq]:
            out[i] = v[j - 1]
    return pd.Series(out, index=months)


def zchg(x, k, pct):
    ch = (x / x.shift(k) - 1) * 100 if pct else x - x.shift(k)
    return ch / ch.expanding(36).std()


def spear(a, b):
    z = pd.DataFrame({"a": a, "b": b}).dropna()
    return float(z.a.rank().corr(z.b.rank())) if len(z) >= 24 else np.nan


def tert_judge(val, y, sel, H, rng):
    z = pd.DataFrame({"v": val, "y": y})[sel].dropna()
    if len(z) < 24:
        return {"판정": "표본 부족", "p": None}
    lo, hi = z.v.quantile(1 / 3), z.v.quantile(2 / 3)
    A = pd.DataFrame({"code": "K", "entry_date": z.index[z.v <= lo], "R": z.y[z.v <= lo].to_numpy()})
    B = pd.DataFrame({"code": "K", "entry_date": z.index[z.v >= hi], "R": z.y[z.v >= hi].to_numpy()})
    if min(len(A), len(B)) < 6:
        return {"판정": "표본 부족", "p": None}
    vb.BLOCK = 126 if H == 6 else 252
    j = judge_diff(A, B, rng)
    return {"하위 − 상위 1/3": j["최근"], "최근 CI": j["최근 CI"], "최근1/최근2": [j["최근1"], j["최근2"]], "판정": j["판정"], "p": diff_p(A, B, rng)}

LAG = {"중국 수입 3개월 전년비": 4, "중국 수출 3개월 전년비": 4, "한국 실업률": 2, "미 침체 확률": 2, "글로벌 경제정책 불확실성": 3, "미 신용카드 연체율": 5}


def lagged_fn(fn, months: int):
    def f(df):
        s = fn(df).dropna()
        s.index = pd.to_datetime(s.index) + pd.DateOffset(months=months)
        return s
    return f


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    df = pd.read_csv(HUB / "data" / "macro_ext.csv", index_col=0, parse_dates=True)
    k = load_bars(LONG_HISTORY, "069500")["close"].dropna()
    ms = pd.date_range("2006-01-01", k.index.max(), freq="ME")
    c = k.to_numpy(float)
    pos = k.index.searchsorted(ms, side="right") - 1
    Y = {}
    for h, n in {6: 126, 12: 252}.items():
        r = np.full(len(ms), np.nan)
        for i, p in enumerate(pos):
            if p >= 0 and p + n < len(c):
                r[i] = (c[p + n] / c[p] - 1) * 100
        Y[h] = pd.Series(r, index=ms)
    back6 = pd.Series([(c[p] / c[p - 126] - 1) * 100 if p >= 126 else np.nan for p in pos], index=ms)
    j16 = ms >= START
    pre, rec, old = j16 & (ms < m.SPLIT), ms >= m.SPLIT, ms <= OLD1
    y6 = Y[6]
    rows, new_specs = [], []
    for card, title, _, cs in ck.PENDING:
        for label, fn, fq, d0, unit in cs:
            L = LAG.get(label, 1 if fq in ("m", "q") else 0)
            s = fn(df).dropna()
            s.index = pd.to_datetime(s.index) + pd.DateOffset(months=L)
            s = s[~s.index.duplicated()].sort_index()
            base = {"카드": card, "체크": label, "주기": fq, "사전 짐작 방향": d0, "지연 개월": L}
            if s.empty:
                rows.append({**base, "권고": "값 없음"})
                continue
            stale = {**STALE, "m": 100 + 31 * max(0, L - 1), "q": 140 + 31 * max(0, L - 1)}
            mv = monthly(s, fq, ms) if fq != "d" else monthly(s, "d", ms)
            if fq in ("m", "q") and L > 1:
                idx, v = s.index, s.to_numpy(float)
                mv = pd.Series([v[j - 1] if (j := idx.searchsorted(t, side="right")) and (t - idx[j - 1]).days <= stale[fq] else np.nan for t in ms], index=ms)
            F = {f"L{w}": positions(s, fq, ms, w, True, 1) for w in (1, 3, 5, 10)}
            for kk in (3, 6, 12):
                F[f"F{kk}"] = zchg(mv, kk, False)
            ch6 = mv - mv.shift(6)
            F["Q"] = ((F["L5"] >= 0.5).astype(float) + (ch6 > 0).astype(float)).where(F["L5"].notna() & ch6.notna())
            rp = {f: spear(F[f][pre], y6[pre]) if F[f][pre].notna().sum() >= 36 else np.nan for f in FORMS}
            rr = {f: spear(F[f][rec], y6[rec]) for f in FORMS}
            valid = {f: v for f, v in rp.items() if np.isfinite(v)}
            xc = {kk: spear(ch6[j16], back6.shift(-kk)[j16]) for kk in range(-12, 13)}
            xv = {kk: v for kk, v in xc.items() if np.isfinite(v)}
            bk = max(xv, key=lambda kk: abs(xv[kk])) if xv else None
            lead = {"최대 k": bk, "최대 ρ": round(xv[bk], 3) if bk is not None else None, "k0": round(xc[0], 3) if np.isfinite(xc[0]) else None,
                    "k+6": round(xc[6], 3) if np.isfinite(xc[6]) else None}
            kind = None
            if lead["k0"] is not None and abs(lead["k0"]) >= 0.4 and (lead["k+6"] is None or abs(lead["k+6"]) < 0.2):
                kind = "동시 지표"
            elif bk is not None and bk < 0 and abs(xv[bk]) >= 0.3 and abs(xv[bk]) > abs(lead["k0"] or 0):
                kind = "역인과(시장이 앞섬)"
            elif bk is not None and bk > 0 and abs(xv[bk]) >= 0.3 and lead["k+6"] is not None and abs(lead["k+6"]) >= 0.2:
                kind = f"앞섬(k {bk})"
            if not valid:
                rows.append({**base, "권고": "판단 불가(앞 표본)", "첫 값": str(s.index.min().date()), "앞서기": lead, "성격": kind})
                continue
            best = max(valid, key=lambda f: abs(valid[f]))
            dr = 1 if valid[best] < 0 else -1
            conf = tert_judge(dr * F[best], y6, rec, 6, rng)
            same = bool(np.sign(rr[best]) == np.sign(valid[best])) if np.isfinite(rr[best]) else None
            if conf["판정"] in ("검증됨", "최근경향", "약함"):
                rec_ = "확인"
            elif conf["판정"] == "표본 부족":
                rec_ = "판단 불가"
            elif same is False:
                rec_ = "빼기"
            else:
                rec_ = "참고"
            rows.append({**base, "첫 값": str(s.index.min().date()), "고른 형태": best, "권하는 방향": "+" if dr > 0 else "−",
                         "사전 짐작과 같음": (dr == d0) if d0 != 0 else None, "앞 · 최근 ρ": [round(valid[best], 3), round(rr[best], 3) if np.isfinite(rr[best]) else None],
                         "모든 형태 앞 ρ": {f: round(v, 3) for f, v in valid.items()}, "최근 확인": conf, "판정": conf["판정"], "p": conf.get("p"), "권고": rec_,
                         "앞서기": lead, "성격": kind,
                         "2006 – 2015 ρ(서술)": spear(F[best][old], y6[old]) if F[best][old].notna().sum() >= 24 else None})
            if rec_ in ("확인", "참고"):
                new_specs.append((label, lagged_fn(fn, L - 1) if fq in ("m", "q") else fn, fq, dr, best))
    print("checks done", flush=True)
    # 묶음
    cur = pd.Series([ck.burden_at(df, t, lag=True) for t in ms], index=ms, dtype=float)
    sigs = []
    for t in ms:
        sg = []
        for _, _, _, cs in ck.CARDS:
            for label, fn, fq, d, unit in cs:
                form, role, src, _ = ck.SPEC[label]
                if role == "score":
                    s_, _ = ck.signal(df, fn, fq, d, form, src, t, lag=True)
                    if s_ is not None:
                        sg.append(s_)
        nn = []
        for label, fn, fq, dr, form in new_specs:
            s_, _ = ck.signal(df, fn, fq, dr, form, None, t, lag=True)
            if s_ is not None:
                nn.append(s_)
        sigs.append((np.mean(sg) * 50 + 50 if len(sg) >= 10 else np.nan, np.mean(sg + nn) * 50 + 50 if len(sg) >= 10 else np.nan, len(nn)))
    chk = pd.Series([a for a, _, _ in sigs], index=ms)
    add = pd.Series([b for _, b, _ in sigs], index=ms)
    D = []
    for nm, b in (("지금 점수", cur), ("더한 점수", add)):
        for H in (6, 12):
            z = pd.DataFrame({"b": b, "y": Y[H]})
            jj = tert_judge(b, Y[H], rec, H, rng)
            D.append({"칸": f"{nm} 낮음 − 높음 1/3 · {H}개월", **jj, "스피어만 앞 · 최근 · 2006 – 2015": [spear(b[pre], Y[H][pre]), spear(b[rec], Y[H][rec]), spear(b[old], Y[H][old])],
                      "앞 낮음 − 높음": round(float(Y[H][pre & (b <= b[pre].quantile(1 / 3))].mean() - Y[H][pre & (b >= b[pre].quantile(2 / 3))].mean()), 3),
                      "2006 – 2015 낮음 − 높음(서술)": round(float(Y[H][old & (b <= b[old].quantile(1 / 3))].mean() - Y[H][old & (b >= b[old].quantile(2 / 3))].mean()), 3) if b[old].notna().sum() >= 24 else None})
    fam = [r for r in rows if r.get("p") is not None] + D
    for r_, q in zip(fam, bh([r.get("p") for r in fam])):
        r_["q"] = q
    res = {"체크": rows, "묶음": D, "더한 체크": [x[0] for x in new_specs], "지금 점수 재현 차이(최대 절댓값)": round(float((chk - cur).abs().max()), 4),
           "더한 체크 수 월평균(2016 – )": round(float(np.mean([n for (_, _, n), t in zip(sigs, ms) if t >= START])), 1),
           "우연 기대": {"칸 수": len(fam), "기대": round(len(fam) * 0.05, 2), "실제 p < 0.05": int(sum(1 for r in fam if r.get("p") is not None and r["p"] < 0.05)),
                     "q ≤ 0.10": int(sum(1 for r in fam if r.get("q") is not None and r["q"] <= 0.10))}}
    (results_dir() / "macro_new23.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in rows:
        print(r["카드"], r["체크"], "|", r.get("고른 형태"), r.get("권하는 방향"), r.get("앞 · 최근 ρ"), r.get("판정"), r.get("q") and round(r["q"], 3), "→", r["권고"], "|", r.get("성격"), r.get("앞서기"), "| old", r.get("2006 – 2015 ρ(서술)"))
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "체크"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
