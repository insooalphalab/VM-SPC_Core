"""9.154 PEAD · 9.155 신용 급감 반등 · 9.156 내부자 장내매수 · 9.157 볼린저 하단 복귀 — docs/검증/08_새전략_후보.md 사전 등록 그대로.

  python research/validate_new_swing.py pead credit insider bb   → results/new_swing_<이름>.json · _events.csv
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

from client import dart_dir
from growth import table
from universe_all import validation_codes
from validate_compression_regime import regime
from v2_config import LONG_HISTORY, data_dir, results_dir
from robust_eval import guard, robust_stats
from v2_datastore import load_bars

START, SPLIT, HALF = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-06-01"), pd.Timestamp("2024-01-01")
COST, BLOCK, N_BOOT = 0.003, 20, 2000
REGS = ("횡보·전환", "하락장", "상승장")


def clean(b):
    return b[(b[["open", "high", "low", "close", "volume"]] > 0).all(1)]


def all_bars() -> dict:
    out = {}
    for code in validation_codes():
        b = load_bars(LONG_HISTORY, code)
        if b is not None and len(b) >= 300:
            out[code] = clean(b)
    return out


def sim(o, h, l, c, e, stop, tgt=np.inf, hold=20, ma=None):
    """e일 시가 진입 → (총수익, 청산 인덱스, 사유). ma: 종가 < ma면 다음 날 시가 청산."""
    entry, n = o[e], len(c)
    last = min(e + hold, n) - 1
    for j in range(e, last + 1):
        if j > e and o[j] <= stop:
            return o[j] / entry - 1, j, "손절(갭)"
        if j > e and o[j] >= tgt:
            return o[j] / entry - 1, j, "목표(갭)"
        if l[j] <= stop:
            return stop / entry - 1, j, "손절"
        if h[j] >= tgt:
            return tgt / entry - 1, j, "목표"
        if ma is not None and j < last and c[j] < ma[j]:
            return o[j + 1] / entry - 1, j + 1, "20일선"
    return c[last] / entry - 1, last, "만기"


def trade(b, code, sig, stop, tgt=np.inf, hold=20, ma=None, cost=COST, **kw):
    """sig = 신호일 인덱스. 다음 날 시가 진입이 불가능하거나 창이 모자라면 None."""
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    e = sig + 1
    if e + 1 >= len(c) or not (stop < o[e] < tgt):
        return None
    ret, j, why = sim(o, h, l, c, e, stop, tgt, hold, ma)
    sp = max(1 - stop / o[e], 0.01)
    return {"code": code, "sig_date": b.index[sig], "entry_date": b.index[e], "net": ret - cost, "R": (ret - cost) / sp,
            "sp": 1 - stop / o[e], "hold": j - e + 1, "exit": why, **kw}


def mass_near(dates: pd.Series) -> np.ndarray:
    m = pd.to_datetime(json.loads((results_dir() / "scenario" / "mass_days.json").read_text(encoding="utf-8")))
    bd = np.busday_count(m.values.astype("datetime64[D]")[None, :], dates.values.astype("datetime64[D]")[:, None])
    return ((bd >= 1) & (bd <= 5)).any(1)


def level_ci(x: pd.DataFrame, rng) -> list[float]:
    blk = np.busday_count(np.datetime64("2000-01-03"), x.entry_date.to_numpy().astype("datetime64[D]")) // BLOCK
    agg = np.array([(y.R.sum(), len(y)) for _, y in x.assign(b=blk).groupby("b")], float)
    s = agg[rng.integers(0, len(agg), (N_BOOT, len(agg)))].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def pf(r: pd.Series):
    loss = -r[r < 0].sum()
    return round(float(r[r > 0].sum() / loss), 2) if loss > 0 else None


def level(x: pd.DataFrame, rng) -> dict:
    if x.empty:
        return {"건수": 0, "판정": "표본 부족"}
    per = {"앞": x[x.entry_date < SPLIT], "최근": x[x.entry_date >= SPLIT],
           "최근1": x[(x.entry_date >= SPLIT) & (x.entry_date < HALF)], "최근2": x[x.entry_date >= HALF]}
    R = {k: round(float(v.R.mean()), 2) if len(v) else None for k, v in per.items()}
    cut = x.R.quantile(0.99)
    rt = per["최근"][per["최근"].R <= cut]
    out = {"건수 앞/최근": [len(per["앞"]), len(per["최근"])], "R": R,
           "앞 CI": level_ci(per["앞"], rng) if len(per["앞"]) >= 30 else None,
           "최근 CI": level_ci(per["최근"], rng) if len(per["최근"]) >= 30 else None,
           "상위1% 뺀 최근": round(float(rt.R.mean()), 2) if len(rt) else None,
           "승률": round(float((x.net > 0).mean()), 3), "수익 배수": pf(x.R), "손절 폭 중앙": f"{x.sp.median():.1%}",
           "보유 중앙": int(x.hold.median()), "청산": x.exit.value_counts(normalize=True).round(2).to_dict()}
    nm = x[~x.mass]
    out["주 몰림 앞"] = robust_stats(per["앞"]) if len(per["앞"]) >= 30 else None
    out["주 몰림 최근"] = robust_stats(per["최근"]) if len(per["최근"]) >= 30 else None
    out["대량일 뒤 5일 뺀 R 앞/최근"] = [round(float(nm[nm.entry_date < SPLIT].R.mean()), 2), round(float(nm[nm.entry_date >= SPLIT].R.mean()), 2)]
    if len(per["앞"]) < 30 or len(per["최근"]) < 30:
        v = "표본 부족"
    elif R["앞"] >= 0.2 and R["최근"] >= 0.2 and out["앞 CI"][0] > 0 and out["최근 CI"][0] > 0:
        v = "검증됨"
    elif all(R[k] is not None and R[k] > 0 for k in R) and (out["상위1% 뺀 최근"] or 0) > 0:
        v = "약함"
    else:
        v = "아님"
    v, out["상위1주 뺀 최근"] = guard(v, per["최근"])
    out["판정"] = v
    return out


def report(name: str, variants: dict[str, pd.DataFrame], reg: pd.Series, rng, extra: dict | None = None) -> dict:
    res = {}
    for vn, ev in variants.items():
        if ev.empty:
            res[vn] = {"건수": 0}
            continue
        ev = ev.assign(reg=ev.sig_date.map(reg), mass=mass_near(ev.entry_date)).sort_values("entry_date").reset_index(drop=True)
        r = {"전체": level(ev, rng), **{rg: level(ev[ev.reg == rg], rng) for rg in REGS}}
        if vn == "주":
            r["연도 R(횡보·전환)"] = ev[ev.reg == "횡보·전환"].groupby(ev.entry_date.dt.year).R.agg(["size", "mean"]).round(2).T.to_dict()
            r["연도 R(전체)"] = ev.groupby(ev.entry_date.dt.year).R.mean().round(2).to_dict()
            ev.to_csv(results_dir() / f"new_swing_{name}_events.csv", index=False, encoding="utf-8-sig")
        res[vn] = r
    if extra:
        res.update(extra)
    (results_dir() / f"new_swing_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return res


# ---------- 9.154 PEAD ----------
def pead(bars: dict, gap=0.02, vol=2.0, stop_open=False, good=True) -> pd.DataFrame:
    pr = pd.read_csv(dart_dir() / "prelim.csv", dtype=str)
    nm = pr.report_nm.str.replace(r"\s+", "", regex=True)
    pr = pr[~nm.str.contains("자회사|월별")].assign(dt=lambda z: pd.to_datetime(z.rcept_dt, format="%Y%m%d"))
    pr = pr.assign(k=pr.dt.dt.year * 4 + (pr.dt.dt.month - 1) // 3).sort_values("dt").drop_duplicates(["stock_code", "k"])
    op = table(pd.read_csv(dart_dir() / "financials.csv", dtype={"stock_code": str, "rcept_dt": str}), "op")
    rows = []
    for code, g in pr[pr.dt >= START].groupby("stock_code"):
        b, ot = bars.get(code), op.get(code)
        if b is None or ot is None:
            continue
        o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        amt = pd.Series(c * v)
        avg = amt.rolling(20).mean().shift(1).to_numpy()
        ma20 = pd.Series(c).rolling(20).mean().to_numpy()
        busy = -1
        for x in g.itertuples():
            cur, prev = ot["value"].get(x.k), ot["value"].get(x.k - 4)
            if cur is None or prev is None or pd.isna(cur) or pd.isna(prev):
                continue
            is_good = bool(cur > 0 and (prev <= 0 or cur / prev - 1 >= 0.20))
            if is_good != good or (not good and not (prev > 0 and cur < prev)):
                continue
            d0 = int(b.index.searchsorted(x.dt))
            for t in (d0, d0 + 1):
                if t <= busy or t < 21 or t >= len(c) - 2:
                    continue
                if o[t] >= c[t - 1] * (1 + gap) and c[t] > o[t] and amt.iloc[t] >= vol * avg[t]:
                    r = trade(b, code, t, o[t] if stop_open else l[t], ma=ma20)
                    if r:
                        rows.append(r)
                        busy = t + r["hold"]
                    break
    return pd.DataFrame(rows)


# ---------- 9.155 신용 급감 ----------
def credit(bars: dict, drop_pp=1.5, rel=None) -> pd.DataFrame:
    rows = []
    for code, b in bars.items():
        p = data_dir() / "_credit" / f"{code}.csv"
        if not p.exists():
            continue
        cr = pd.read_csv(p, usecols=["date", "loan_rate", "loan_shares"])
        cr.index = pd.to_datetime(cr.date.astype(str))
        col = "loan_shares" if rel else "loan_rate"
        s = cr[col].reindex(b.index).ffill().to_numpy(float)
        prior = pd.Series(s).rolling(10).max().shift(1).to_numpy()
        hit = (s <= prior * (1 - rel)) if rel else (s <= prior - drop_pp)
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        ma5 = pd.Series(c).rolling(5).mean().to_numpy()
        ma20 = pd.Series(c).rolling(20).mean().to_numpy()
        n, busy, last_s = len(c), -1, -99
        start = int(b.index.searchsorted(START))
        for s_ in range(max(start, 30), n - 2):
            if not hit[s_] or s_ - last_s <= 10:
                continue
            last_s = s_
            for t in range(s_ + 1, min(s_ + 11, n - 2)):
                if c[t] > ma5[t] and c[t - 1] <= ma5[t - 1] and c[t] > o[t]:
                    if t > busy:
                        r = trade(b, code, t, l[s_ - 9:t + 1].min(), tgt=ma20[t], hold=15)
                        if r:
                            rows.append(r)
                            busy = t + r["hold"]
                    break
    return pd.DataFrame(rows)


# ---------- 9.156 내부자 장내매수 ----------
def insider(bars: dict, size=True, pure=False) -> pd.DataFrame:
    d = pd.read_csv(dart_dir() / "insider.csv", dtype=str)
    why = pd.read_csv(dart_dir() / "insider_reason.csv", dtype=str)
    d = d.merge(why, on="rcept_no")
    d = d[(d.market_buy == "True") & d.isu_exctv_ofcps.fillna("").str.contains("대표") | (d.market_buy == "True") & d.isu_main_shrholdr.fillna("").str.contains("사실상지배")]
    if pure:
        d = d[d.other_inc != "True"]
    num = lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce")
    d = d.assign(dt=pd.to_datetime(d.rcept_dt), inc=num(d.sp_stock_lmp_irds_cnt), inc_rate=num(d.sp_stock_lmp_irds_rate))
    rows = []
    for code, g in d[d.dt >= START].sort_values("dt").groupby("stock_code"):
        b = bars.get(code)
        if b is None:
            continue
        l, c = b["low"].to_numpy(float), b["close"].to_numpy(float)
        busy, last = -1, -99
        for x in g.itertuples():
            t = int(b.index.searchsorted(x.dt))
            if t >= len(c) - 2:
                continue
            if size and not (x.inc_rate >= 0.3 or x.inc * c[t] >= 5e8):
                continue
            if t - last <= 5:
                continue
            last = t
            if t <= busy:
                continue
            stop = l[t] * 0.97
            e_open = b["open"].iloc[t + 1]
            r = trade(b, code, t, stop, tgt=e_open + 1.5 * (e_open - stop))
            if r:
                rows.append(r)
                busy = t + r["hold"]
    return pd.DataFrame(rows)


# ---------- 9.157 볼린저 하단 ----------
def bollinger(bars: dict) -> pd.DataFrame:
    rows = []
    for code, b in bars.items():
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        cs = pd.Series(c)
        ma, sd = cs.rolling(20).mean().to_numpy(), cs.rolling(20).std().to_numpy()
        lo = ma - 2 * sd
        busy = -1
        for t in range(max(int(b.index.searchsorted(START)), 21), len(c) - 2):
            if t > busy and l[t] <= lo[t] < c[t]:
                r = trade(b, code, t, l[t], tgt=ma[t])
                if r:
                    rows.append(r)
                    busy = t + r["hold"]
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    which = sys.argv[1:] or ["pead", "credit", "bb"]
    reg, bars = regime(), all_bars()
    out = {}
    if "pead" in which:
        out["pead"] = report("pead", {"주": pead(bars), "DOE 갭 없음": pead(bars, gap=-9), "DOE 거래대금 1.5배": pead(bars, vol=1.5),
                                      "DOE 거래대금 3배": pead(bars, vol=3.0), "DOE 손절 반응일 시가": pead(bars, stop_open=True),
                                      "서술: 실적 나쁨 + 같은 반응": pead(bars, good=False)}, reg, rng)
    if "credit" in which:
        out["credit"] = report("credit", {"주": credit(bars), "DOE 1.0%p": credit(bars, 1.0), "DOE 2.0%p": credit(bars, 2.0),
                                          "DOE 잔고 주수 −25%": credit(bars, rel=0.25)}, reg, rng)
    if "insider" in which:
        out["insider"] = report("insider", {"주": insider(bars), "DOE 규모 조건 없음": insider(bars, size=False),
                                            "DOE 다른 증가 사유 없는 보고만": insider(bars, pure=True)}, reg, rng)
    if "bb" in which:
        out["bb"] = report("bb", {"주": bollinger(bars)}, reg, rng)
    for k, v in out.items():
        print("=====", k)
        for vn, r in v.items():
            if isinstance(r, dict) and "횡보·전환" in r:
                f = lambda z: f"{z.get('건수 앞/최근')} R{z.get('R')} CI{z.get('앞 CI')}/{z.get('최근 CI')} 승{z.get('승률')} ×{z.get('수익 배수')} 손절{z.get('손절 폭 중앙')} 대량뺀{z.get('대량일 뒤 5일 뺀 R 앞/최근')} {z.get('판정')}"
                print(f"[{vn}]")
                for rg in ("횡보·전환", "하락장", "상승장", "전체"):
                    print("  ", rg, f(r[rg]))
        if "주" in v and "연도 R(횡보·전환)" in v["주"]:
            print("  연도(횡보):", v["주"]["연도 R(횡보·전환)"])
            print("  연도(전체):", v["주"]["연도 R(전체)"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
