"""9.183 60일선 위치 상위 50% 보유 청산 규칙 24개 비교 — docs/검증/06_보유판단.md 사전 등록 그대로.

  python research/validate_exit_rules.py   → results/exit_rules.json  (holding_factors_panel.csv 필요)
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

import validate_fail_doe_market as m
from v2_config import LONG_HISTORY, Params, results_dir
from v2_datastore import load_bars
from v2_signals import kalman_features

SPLIT = pd.Timestamp("2021-06-01")
COST, H, BLOCK, NB = 0.003, 120, 12, 2000
GROUPS = {"상위 0–5%": (0, 0.05), "5–10%": (0.05, 0.10), "10–20%": (0.10, 0.20), "20–50%": (0.20, 0.50), "합친 전체(상위 50%)": (0, 0.50)}
BASE = "60일선 이탈"
RULES = ([f"{n}일선 이탈" for n in (5, 10, 20, 60, 120)]
         + [f"고점 대비 −{x}%" for x in (10, 15, 20, 25)]
         + [f"익절 +{x}% {w}" for x in (20, 30, 50) for w in ("전량", "50%")]
         + [f"관리선 {k}σ {w}" for k in (1.5, 2, 3) for w in ("전량", "50%")]
         + ["BB 상단 전량", "BB 상단 50%", "BB 상단 이탈 전량"])


def first(sig):
    f = np.flatnonzero(sig)
    return int(f[0]) + 1 if len(f) else None


def sim_event(p, o, hi, lo, c, below, bz, up):
    """규칙마다 (순수익, 보유일(일부 익절은 비중 가중), 마지막 청산일)."""
    e = o[p + 1]
    sl = slice(p + 1, p + H + 1)

    def at(k):
        if k is None or k >= H:
            return c[p + H], H
        return o[p + k + 1], k + 1

    out = {}

    def full(name, k):
        px, d = at(k)
        out[name] = (px / e - 1 - COST, d, d)

    for n, b in below.items():
        full(f"{n}일선 이탈", first(b[sl]))
    kb = first(below[60][sl])
    bpx, bday = at(kb)
    peak = np.maximum.accumulate(np.r_[e, c[sl]])[1:]
    for x in (10, 15, 20, 25):
        full(f"고점 대비 −{x}%", first(c[sl] <= peak * (1 - x / 100)))

    def partial(name, tpx, tday, w):
        if tpx is None:
            out[name] = (bpx / e - 1 - COST, bday, bday)
        else:
            out[name] = (w * (tpx / e - 1) + (1 - w) * (bpx / e - 1) - COST, w * tday + (1 - w) * bday,
                         tday if w == 1.0 else max(tday, bday))

    last = bday - 1 if (kb is not None and kb < H) else H
    hh, oo = hi[sl][:last], o[sl]
    for x in (20, 30, 50):
        lv = e * (1 + x / 100)
        hit = np.flatnonzero(hh >= lv)
        tpx, tday = (max(lv, oo[hit[0]]), int(hit[0]) + 1) if len(hit) else (None, None)
        for w, wn in ((1.0, "전량"), (0.5, "50%")):
            partial(f"익절 +{x}% {wn}", tpx, tday, w)

    def sig_tp(sig):
        k = first(sig)
        if k is None or (kb is not None and k > kb):
            return None, None
        return at(k)

    for k in (1.5, 2, 3):
        tpx, tday = sig_tp(bz[k][sl])
        for w, wn in ((1.0, "전량"), (0.5, "50%")):
            partial(f"관리선 {k}σ {wn}", tpx, tday, w)
    tpx, tday = sig_tp(up[sl])
    partial("BB 상단 전량", tpx, tday, 1.0)
    partial("BB 상단 50%", tpx, tday, 0.5)
    seg = up[p:p + H + 1]
    a = np.flatnonzero(seg)
    kk = None
    if len(a):
        bl = np.flatnonzero(~seg[a[0] + 1:])
        kk = int(a[0] + 1 + bl[0]) if len(bl) else None
    if kk is None or (kb is not None and kk > kb):
        partial("BB 상단 이탈 전량", None, None, 1.0)
    else:
        tpx, tday = at(kk)
        partial("BB 상단 이탈 전량", tpx, tday, 1.0)
    res = np.empty((len(RULES), 3))
    for i, r in enumerate(RULES):
        ret, dd, lastd = out[r]
        res[i] = (ret, dd, lo[p + 1:p + int(lastd) + 1].min() / e - 1)
    return res


def collect():
    pnl = pd.read_csv(results_dir() / "holding_factors_panel.csv", parse_dates=["date"], dtype={"code": str})
    pnl["code"] = pnl.code.str.zfill(6)
    pnl["top"] = 1 - pnl.groupby("date").ma60.rank(pct=True)
    pnl = pnl[pnl.top <= 0.5]
    keep, mats = [], []
    P = Params()
    for code, g in pnl.groupby("code"):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 200:
            continue
        b = m.clean(b)
        o, hi, lo, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        cs = b["close"]
        ma = {n: cs.rolling(n).mean().to_numpy() for n in (5, 10, 20, 60, 120)}
        below = {n: np.isfinite(ma[n]) & (c < ma[n]) for n in ma}
        z = kalman_features(b, P)["band_z"].to_numpy()
        bz = {k: np.isfinite(z) & (z >= k) for k in (1.5, 2, 3)}
        upper = (cs.rolling(20).mean() + 2 * cs.rolling(20).std(ddof=0)).to_numpy()
        up = np.isfinite(upper) & (c >= upper)
        n = len(c)
        pos = b.index.searchsorted(g.date)
        for i, p, dt in zip(g.index, pos, g.date):
            if p + H + 1 >= n or b.index[p] != dt or not np.isfinite(ma[60][p]) or c[p] <= ma[60][p]:
                continue
            keep.append(i)
            mats.append(sim_event(p, o, hi, lo, c, below, bz, up))
    d = pnl.loc[keep, ["date", "code", "top"]].reset_index(drop=True)
    return d, np.stack(mats)


def stat(r, dd, mae):
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(len(r)), "평균%": round(float(r.mean() * 100), 2), "승률": round(float((r > 0).mean()), 3),
            "수익 배수": round(float(pos / neg), 2) if neg > 0 else None, "보유일 중앙": float(np.median(dd)),
            "보유일당 bp": round(float(r.sum() / dd.sum() * 1e4), 1), "최대 역행 중앙%": round(float(np.median(mae) * 100), 1)}


def boot(dates, r1, d1, r0, d0, rng, perday=False):
    s = pd.DataFrame({"d": dates, "r1": r1, "d1": d1, "r0": r0, "d0": d0, "n": 1}).groupby("d").sum().sort_index()
    A = s.to_numpy()
    nb = int(np.ceil(len(A) / BLOCK))
    est = []
    for _ in range(NB):
        st = rng.integers(0, len(A), nb)
        idx = ((st[:, None] + np.arange(BLOCK)[None, :]) % len(A)).ravel()
        t = A[idx].sum(0)
        est.append(t[0] / t[1] - t[2] / t[3] if perday else (t[0] - t[2]) / t[4])
    mul = 1e4 if perday else 100
    return [round(float(np.percentile(est, q) * mul), 2) for q in (2.5, 97.5)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d, M = collect()
    np.save(results_dir() / "exit_rules_mat.npy", M)
    d.to_csv(results_dir() / "exit_rules_events.csv", index=False)
    bi = RULES.index(BASE)
    res = {"사건": int(len(d)), "규칙": RULES}
    for gname, (lo_, hi_) in GROUPS.items():
        gm = ((d.top > lo_) if lo_ > 0 else (d.top >= 0)) & (d.top <= hi_)
        out = {"규칙별": {}}
        for per, pm in (("앞", d.date < SPLIT), ("최근", d.date >= SPLIT)):
            sel = (gm & pm).to_numpy()
            for j, r in enumerate(RULES):
                out["규칙별"].setdefault(r, {})[per] = stat(M[sel, j, 0], M[sel, j, 1], M[sel, j, 2])
        sr = (gm & (d.date >= SPLIT)).to_numpy()
        for crit, perday in (("건당 평균", False), ("보유일당", True)):
            key = "보유일당 bp" if perday else "평균%"
            best = max(RULES, key=lambda r: out["규칙별"][r]["앞"][key])
            j = RULES.index(best)
            ci = boot(d.date[sr].to_numpy(), M[sr, j, 0], M[sr, j, 1], M[sr, bi, 0], M[sr, bi, 1], rng, perday)
            diff_r = out["규칙별"][best]["최근"][key] - out["규칙별"][BASE]["최근"][key]
            diff_a = out["규칙별"][best]["앞"][key] - out["규칙별"][BASE]["앞"][key]
            ok = best != BASE and ci[0] > 0 and diff_a > 0
            out[f"앞 최선({crit})"] = {"규칙": best, "앞 차이": round(diff_a, 2), "최근 차이": round(diff_r, 2), "최근 차이 CI": ci,
                                     "판정": "기준과 같음" if best == BASE else ("개선 확인" if ok else "확인 불가")}
            print(gname, crit, json.dumps(out[f"앞 최선({crit})"], ensure_ascii=False))
        res[gname] = out
    (results_dir() / "exit_rules.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
