"""9.144 돌파 칸 크기를 손절 거리에 맞추면 계좌 낙폭이 줄고 수익은 지키는가."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_sideways_breakout import LONG_HISTORY, load_bars, results_dir  # noqa: E402

SPLIT = pd.Timestamp("2021-06-01")
SLOTS, N_SHUF = 15, 30


def paths(ev: pd.DataFrame) -> tuple[pd.DatetimeIndex, list]:
    """사건별 (진입 위치, 청산 위치, 날짜별 가치 배수 배열) — 공통 달력 기준."""
    bars = {c: load_bars(LONG_HISTORY, c) for c in ev.code.unique()}
    bars = {c: b[(b[["open", "high", "low", "close"]] > 0).all(1)] for c, b in bars.items()}
    cal = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    cal = cal[cal >= ev.entry_date.min()]
    out = []
    for x in ev.itertuples():
        b = bars[x.code]
        e = int(b.index.searchsorted(x.entry_date))
        days = b.index[e:e + int(x.hold)]
        v = b.close.to_numpy(float)[e:e + int(x.hold)] / b.open.to_numpy(float)[e]
        v[-1] = 1 + x.net
        s = cal.searchsorted(days)
        dense = pd.Series(v, index=s - s[0]).reindex(range(s[-1] - s[0] + 1)).ffill().to_numpy()
        out.append((int(s[0]), int(s[-1]), dense))
    return cal, out


def account(cal, pth, mult, order, detail=False) -> dict:
    n = len(cal)
    start = {}
    for i in order:
        start.setdefault(pth[i][0], []).append(i)
    cash, eq, pos = 1.0, np.empty(n), {}
    prev_eq, taken, hits, expo = 1.0, 0, [], np.empty(n)
    full_skip, full_days, npos, tk = 0, 0, np.empty(n), []
    last = max(p[1] for p in pth)
    for t in range(n):
        for i in start.get(t, []):
            if mult[i] <= 0:
                continue
            if len(pos) >= SLOTS or cash <= 1e-9:
                full_skip += 1
                continue
            amt = min(prev_eq / SLOTS * mult[i], cash)
            cash -= amt
            pos[i] = (amt, pth[i][2], pth[i][0], pth[i][1])
            taken += 1
            tk.append(i)
        mv = 0.0
        for i in list(pos):
            amt, val, s0, ex = pos[i]
            cur = val[t - s0]
            if t >= ex:
                cash += amt * cur
                hits.append(amt * (cur - 1) / prev_eq)
                del pos[i]
            else:
                mv += amt * cur
        full_days += len(pos) >= SLOTS
        npos[t] = len(pos)
        eq[t] = cash + mv
        expo[t] = mv / eq[t]
        prev_eq = eq[t]
        if t >= last and not pos:
            eq, expo, npos = eq[:t + 1], expo[:t + 1], npos[:t + 1]
            break
    idx = cal[:len(eq)]
    yrs = (idx[-1] - idx[0]).days / 365.25
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    h = np.array(hits)
    extra = {"총수익": float(eq[-1] - 1), "진입 목록": tk} if detail else {}
    return {**extra, "연수익": float(cagr), "낙폭": mdd, "연수익÷낙폭": float(cagr / -mdd), "평균 노출": float(expo.mean()),
            "진입": taken, "평균 보유 종목 수": float(npos.mean()), "보유 종목 수 95%": float(np.quantile(npos, .95)), "최대 보유 종목 수": float(npos.max()), "슬롯 부족으로 못 산 사건": full_skip, "슬롯 가득 일수 비율": float(full_days / len(eq)), "한 종목 최대 손실": float(h.min()), "하위1% 평균 손실": float(h[h <= np.quantile(h, .01)].mean())}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "loss_tail_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    k = float(d.loc[d.entry_date < SPLIT, "sp"].median())
    res = {"기준 손절 거리 k": round(k, 4)}
    r = lambda z: {a: round(b, 4) if isinstance(b, float) else b for a, b in z.items()}
    for per, ev in (("앞", d[d.entry_date < SPLIT]), ("최근", d[d.entry_date >= SPLIT])):
        ev = ev.reset_index(drop=True)
        cal, pth = paths(ev)
        order = rng.permutation(len(ev))
        m = {"S0 같은 금액": np.ones(len(ev)), "S1 넓은 손절만 줄임": np.minimum(1, k / ev.sp.to_numpy()),
             "S2 위험 같게(0.5~2)": np.clip(k / ev.sp.to_numpy(), 0.5, 2)}
        out = {}
        for name, mu in m.items():
            a = account(cal, pth, mu, order)
            out[name] = {"계좌": r(a), "평균 배율": round(float(mu.mean()), 3)}
            if name != "S0 같은 금액":
                sh = [account(cal, pth, rng.permutation(mu), order) for _ in range(N_SHUF)]
                md, cg = np.array([s["낙폭"] for s in sh]), np.array([s["연수익"] for s in sh])
                out[name]["섞은 배율"] = {"연수익 중앙 [5, 95]": [round(float(np.median(cg)), 4), round(float(np.quantile(cg, .05)), 4), round(float(np.quantile(cg, .95)), 4)],
                                       "낙폭 중앙 [5, 95]": [round(float(np.median(md)), 4), round(float(np.quantile(md, .05)), 4), round(float(np.quantile(md, .95)), 4)],
                                       "낙폭이 더 얕은 비율(본 계좌보다)": round(float((md > a["낙폭"]).mean()), 3),
                                       "연수익이 더 높은 비율": round(float((cg > a["연수익"]).mean()), 3),
                                       "평균 노출 중앙": round(float(np.median([s["평균 노출"] for s in sh])), 3)}
        res[per] = out
    for name in ("S1 넓은 손절만 줄임", "S2 위험 같게(0.5~2)"):
        sh = [res[p][name]["섞은 배율"] for p in ("앞", "최근")]
        full = all(s["낙폭이 더 얕은 비율(본 계좌보다)"] <= 0.05 and s["연수익이 더 높은 비율"] <= 0.5 for s in sh)
        half = all(s["낙폭이 더 얕은 비율(본 계좌보다)"] < 0.5 and s["연수익이 더 높은 비율"] <= 0.5 for s in sh)
        res[name + " 판정"] = "검증됨" if full else "약함" if half else "아님"
    (results_dir() / "position_sizing.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
