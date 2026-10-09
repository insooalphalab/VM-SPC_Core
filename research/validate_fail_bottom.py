"""9.197 가짜 이탈 바닥 다지기 조건 3가지 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_fail_bottom.py   → results/fail_bottom.json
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
from box_rules import BOX
from rejudge_top_rules import judge, judge_diff, pf
from universe_all import validation_codes
from validate_compression_regime import regime
from validate_fail_doe_market import HOLD, MAX_STAY, MIN_DEPTH, RECOVER, REGS, SPLIT, START, clean
from validate_fail_stop_hold import sim_hold
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

CONFIRM, TOUCH_BAND, TOUCH_GAP = 5, 0.02, 3


def higher_low(o, h, l, c, r, stop, floor, n):
    for t in range(r + 2, min(r + 1 + CONFIRM, n - 1)):
        seg = slice(r + 1, t)
        if not (c[r + 1:t] < c[r:t - 1]).any():
            continue
        if l[r + 1:t + 1].min() <= stop:
            return None
        p = r + 1 + int(np.argmin(l[seg]))
        if c[t] > h[p] and c[t] > floor:
            return t
    return None


def touches(l, bb, floor):
    w = np.flatnonzero(l[bb - BOX:bb] <= floor * (1 + TOUCH_BAND))
    return int(1 + (np.diff(w) >= TOUCH_GAP).sum()) if len(w) else 0


def collect(reg):
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = clean(b)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, idx = len(c), b.index
        ma60, ma120 = (b["close"].rolling(w).mean().to_numpy() for w in (60, 120))
        h60 = b["high"].rolling(60).max().to_numpy()
        H, L = b["high"].rolling(BOX).max().shift(1).to_numpy(), b["low"].rolling(BOX).min().shift(1).to_numpy()
        busy, bb = -1, max(int(idx.searchsorted(START)), BOX + 1)
        while bb < n - 2:
            if bb <= busy or not np.isfinite(L[bb]) or not (c[bb] < L[bb] and c[bb - 1] >= L[bb - 1]):
                bb += 1
                continue
            Lb, Hb = L[bb], H[bb]
            r = next((k for k in range(bb + 1, min(bb + 1 + RECOVER, n - 1)) if c[k] > Lb), None)
            if r is None:
                bb += 1
                continue
            e = r + 1
            stop, tgt = l[bb:r + 1].min(), Hb
            if not stop < o[e] < tgt:
                bb = r + 1
                continue
            base = sim_hold(o, h, l, c, e, stop, tgt, None)
            busy, depth, stay = e + HOLD, 1 - stop / Lb, r - bb
            rg = reg.get(idx[r])
            if rg in REGS and depth >= MIN_DEPTH and stay <= MAX_STAY and base[1] > e - 1:
                p = bb - 1
                row = {"code": code, "rec_date": idx[r], "entry_date": idx[e], "reg": rg, "sp": max(1 - stop / o[e], 0.01),
                       "net": base[0] - vb.COST, "exit": base[2], "touch": touches(l, bb, Lb),
                       "ma_pos": int((c[p] > ma60[p]) + (c[p] > ma120[p])) if np.isfinite(ma120[p]) else np.nan,
                       "dd60": c[p] / h60[p] - 1 if np.isfinite(h60[p]) else np.nan}
                t = higher_low(o, h, l, c, r, stop, Lb, n)
                if t is not None and stop < o[t + 1] < tgt:
                    lr = sim_hold(o, h, l, c, t + 1, stop, tgt, None)
                    row.update({"hl": True, "hl_date": idx[t + 1], "hl_sp": max(1 - stop / o[t + 1], 0.01), "hl_net": lr[0] - vb.COST, "hl_exit": lr[2]})
                else:
                    row["hl"] = False
                rows.append(row)
            bb = r + 1
    return pd.DataFrame(rows)


def stat(x: pd.DataFrame, dcol="entry_date", ncol="net", scol="sp", ecol="exit") -> dict:
    out = {}
    for pn, d in (("앞", x[x[dcol] < SPLIT]), ("최근", x[x[dcol] >= SPLIT])):
        if not len(d):
            out[pn] = {"n": 0}
            continue
        r = d[ncol] / d[scol]
        out[pn] = {"n": int(len(d)), "순수익%": round(float(d[ncol].mean() * 100), 2), "R": round(float(r.mean()), 2),
                   "승률": round(float((r > 0).mean()), 3), "PF": pf(r), "손절률": round(float(d[ecol].str.contains("손절").mean()), 3)}
    return out


def frame(x, late=False):
    if late:
        return pd.DataFrame({"code": x.code, "entry_date": x.hl_date, "sp": x.hl_sp, "R": x.hl_net / x.hl_sp})
    return pd.DataFrame({"code": x.code, "entry_date": x.entry_date, "sp": x.sp, "R": x.net / x.sp})


def groups(x, col, bins):
    return {nm: x[f(x[col])] for nm, f in bins}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    ev = collect(regime())
    ref = pd.read_csv(results_dir() / "break_recover_events.csv", dtype={"code": str}, parse_dates=["rec_date", "entry_date"])
    m = ev.merge(ref[["code", "rec_date", "net"]], on=["code", "rec_date"], suffixes=("", "_ref"))
    diff = float((m.net - m.net_ref).abs().max())
    print("사건", len(ev), "참조", len(ref), "일치", len(m), "최대 차이", round(diff, 6), flush=True)
    ns = load_events()[["code", "rec_date", "ns"]].drop_duplicates(["code", "rec_date"])
    ev = ev.merge(ns, on=["code", "rec_date"], how="left")
    sets = {"주: 횡보·전환 비대량": ev[(ev.reg == "횡보·전환") & (ev.ns < 20)], "참고: 하락장 비대량": ev[(ev.reg == "하락장") & (ev.ns < 20)]}
    specs = {
        "2 지지선 터치": ("touch", [("1회", lambda s: s == 1), ("2회", lambda s: s == 2), ("3회 이상", lambda s: s >= 3)], ("3회 이상", "1회")),
        "3a 60·120일선": ("ma_pos", [("모두 위", lambda s: s == 2), ("하나만 위", lambda s: s == 1), ("모두 아래", lambda s: s == 0)], ("모두 위", "모두 아래")),
        "3b 60일 고점 대비": ("dd60", [("> −10%", lambda s: s > -0.10), ("−10 ~ −20%", lambda s: (s <= -0.10) & (s >= -0.20)), ("< −20%", lambda s: s < -0.20)], ("> −10%", "< −20%")),
    }
    res = {"사건": int(len(ev)), "참조 일치": [len(m), len(ref), round(diff, 6)], "집합": {}}
    for sn, x in sets.items():
        x = x.reset_index(drop=True)
        d = {"n": int(len(x)), "전체 현행": {"통계": stat(x), "판정": judge(frame(x), rng)}}
        y, z = x[x.hl], x[~x.hl]
        d["1 저점 상승"] = {"확인 비율": round(float(x.hl.mean()), 3),
                         "늦은 진입(확인 사건)": {"통계": stat(y, "hl_date", "hl_net", "hl_sp", "hl_exit"), "판정": judge(frame(y, True), rng)},
                         "같은 사건 현행 진입(참고)": {"통계": stat(y), "판정": judge(frame(y), rng)},
                         "미확인 사건 현행": {"통계": stat(z), "판정": judge(frame(z), rng)},
                         "차이: 늦은 진입 − 전체 현행": judge_diff(frame(y, True), frame(x), rng)}
        print(sn, "1", d["1 저점 상승"]["확인 비율"], d["1 저점 상승"]["늦은 진입(확인 사건)"]["판정"]["판정"], d["1 저점 상승"]["차이: 늦은 진입 − 전체 현행"]["판정"], flush=True)
        for nm, (col, bins, (a, bnm)) in specs.items():
            g = groups(x, col, bins)
            d[nm] = {k: {"통계": stat(v), "판정": judge(frame(v), rng)} for k, v in g.items()}
            d[nm][f"차이: {a} − {bnm}"] = judge_diff(frame(g[a]), frame(g[bnm]), rng)
            print(sn, nm, {k: (v["통계"]["최근"].get("n"), v["판정"].get("판정")) for k, v in d[nm].items() if "통계" in v}, d[nm][f"차이: {a} − {bnm}"]["판정"], flush=True)
        res["집합"][sn] = d
    (results_dir() / "fail_bottom.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
