"""9.147 서술: 2022년 횡보·전환 장세 날짜(약 3개월)에 현행 가짜 이탈 룰을 그대로 돌리면 어떤 거래 이력이 나오는가."""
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
import validate_position_sizing as vps
from box_rules import BOX
from universe_all import validation_codes
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

LO, HI = pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")
RECOVER, HOLD = 5, 20
MIN_DEPTH, MAX_STAY = 0.035, 3


def sim(o, h, l, c, e, stop, tgt):
    entry = o[e]
    for j in range(e, min(e + HOLD, len(c))):
        if j > e and o[j] <= stop:
            return o[j] / entry - 1, j, "시가 갭 손절"
        if j > e and o[j] >= tgt:
            return o[j] / entry - 1, j, "시가 갭 목표"
        if l[j] <= stop:
            return stop / entry - 1, j, "손절"
        if h[j] >= tgt:
            return tgt / entry - 1, j, "목표"
    j = min(e + HOLD, len(c)) - 1
    return c[j] / entry - 1, j, "20일 만기"


def names() -> dict:
    out = {}
    for f in ("kospi_code_master.txt", "kosdaq_code_master.txt"):
        for ln in (_ROOT / "state" / f).read_bytes().split(b"\n"):
            s = ln.decode("utf-8", "ignore")
            out[s[:9].strip()] = s[21:61].strip()
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    reg, nm = regime(), names()
    days = reg[(reg.index >= LO) & (reg.index <= HI)]
    rows = []
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 400:
            continue
        b = b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(c)
        H, L = b["high"].rolling(BOX).max().shift(1).to_numpy(), b["low"].rolling(BOX).min().shift(1).to_numpy()
        busy, bb = -1, max(int(b.index.searchsorted(pd.Timestamp("2016-01-01"))), BOX + 1)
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
            ret, j, why = sim(o, h, l, c, e, stop, tgt)
            busy, depth, stay = e + HOLD, 1 - stop / Lb, r - bb
            if LO <= b.index[e] <= HI and reg.get(b.index[bb]) == "횡보·전환" and depth >= MIN_DEPTH and stay <= MAX_STAY:
                sp = max(1 - stop / o[e], 0.01)
                rows.append({"code": code, "이름": nm.get(code, ""), "이탈일": b.index[bb].date(), "복귀일": b.index[r].date(), "entry_date": b.index[e],
                             "진입가": o[e], "손절가": stop, "목표가": tgt, "청산일": b.index[j].date(), "청산": why, "hold": j - e + 1,
                             "net": ret - vb.COST, "R": (ret - vb.COST) / sp, "sp": sp, "depth": depth, "체류": stay})
            bb = r + 1
    ev = pd.DataFrame(rows).sort_values(["entry_date", "depth"], ascending=[True, False]).reset_index(drop=True)
    ev.to_csv(results_dir() / "sim2022_sideways_events.csv", index=False)
    cal, pth = vps.paths(ev)
    order = np.lexsort((-ev.depth.to_numpy(), ev.entry_date.to_numpy().astype("int64")))
    res = {"횡보·전환 날짜 수(2022)": int((days == "횡보·전환").sum()), "후보 사건": len(ev),
           "전체 사건 평균 R": round(float(ev.R.mean()), 3), "전체 사건 승률": round(float((ev.net > 0).mean()), 3)}
    k = 0.0387
    for tag, mult in (("같은 금액", np.ones(len(ev))), ("S1 칸 축소", np.minimum(1, k / ev.sp.to_numpy()))):
        a = vps.account(cal, pth, mult, order, detail=True)
        if tag == "같은 금액":
            ev.assign(진입=ev.index.isin(a["진입 목록"])).to_csv(results_dir() / "sim2022_sideways_events.csv", index=False)
        res[tag] = {kk: round(v, 4) if isinstance(v, float) else v for kk, v in a.items() if kk != "진입 목록"}
    (results_dir() / "sim2022_sideways.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(ev.groupby(ev.entry_date.dt.to_period("M")).agg(n=("R", "size"), R=("R", "mean"), 승률=("net", lambda x: (x > 0).mean())).round(3))
    print(ev["청산"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
