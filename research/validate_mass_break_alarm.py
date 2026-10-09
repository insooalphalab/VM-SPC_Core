"""9.162 대량 이탈 알림 → 다음 날부터 5영업일 안 복귀하는 가짜 이탈 매수 — docs/검증/03_가짜이탈.md 사전 등록 그대로.

  python research/validate_mass_break_alarm.py   → results/mass_break_alarm.json · results/mass_break_alarm_events.csv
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

from robust_eval import drop_top_weeks, robust_stats
from validate_fail_doe_market import HALF, SPLIT, acct, ci, diff, st
from validate_recover_sector import load_events
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

T_MAIN, L_MAIN, MASS_SEC = 88, 5, 20
DOE = [(52, 5), (128, 5), (88, 3), (88, 10)]


def calendar() -> tuple[pd.DatetimeIndex, pd.Series]:
    cal = load_bars(LONG_HISTORY, "069500").index
    cal = cal[cal >= "2015-06-01"]
    nb = pd.read_csv(results_dir() / "break_recover_breadth.csv", index_col=0, parse_dates=True).nb
    return cal, nb.reindex(cal).fillna(0)


def window(cal, nb, t: int, n: int) -> tuple[set, list]:
    pos = np.flatnonzero(nb.to_numpy() >= t)
    days, groups = set(), []
    for p in pos:
        days.update(cal[p + 1:p + 1 + n])
        if groups and p - groups[-1][-1] <= n:
            groups[-1].append(p)
        else:
            groups.append([p])
    return days, groups


def hit_rate(cal, groups, mass_days: set, n: int) -> dict:
    def hit(p0, p1):
        return any(d in mass_days for d in cal[p0 + 1:p1 + 1 + n])
    g = [hit(x[0], x[-1]) for x in groups if cal[x[0]] >= pd.Timestamp("2016-01-01")]
    base = [hit(p, p) for p in range(int(cal.searchsorted(pd.Timestamp("2016-01-01"))), len(cal) - n)]
    return {"알림 묶음": len(g), f"{n}영업일 안 대량 복귀일": round(float(np.mean(g)), 2), "아무 날 기저율": round(float(np.mean(base)), 2)}


def judge(ev: pd.DataFrame, rng) -> dict:
    early = ev.period == "앞"
    xe, xr = ev[early], ev[~early]
    j = {"앞": diff(xe), "최근": diff(xr), "최근 CI": ci(xr, rng), "최근1": diff(ev[ev.period == "최근1"]),
         "최근2": diff(ev[ev.period == "최근2"]), "상위1% 뺀 최근": diff(xr, True), "상위1주 뺀 최근": diff(drop_top_weeks(xr, 1))}
    allpos = all(j[k] > 0 for k in ("최근", "최근1", "최근2", "상위1% 뺀 최근", "상위1주 뺀 최근"))
    j["판정"] = "검증됨" if allpos and j["최근 CI"][0] > 0 else ("약함" if allpos else "아님")
    return j


def groups_stats(ev: pd.DataFrame) -> dict:
    out = {}
    for name, sel in (("W 알림 창", ev.hi), ("O 창 밖", ~ev.hi), ("M 대량 복귀일", ev.mass), ("W∖M", ev.hi & ~ev.mass)):
        x = ev[sel]
        out[name] = {p: {**st(x[x.period.str.startswith(p)]), **robust_stats(x[x.period.str.startswith(p)])}
                     for p in ("앞", "최근")}
        out[name]["복귀일 수"] = int(x.rec_date.nunique())
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    cal, nb = calendar()
    ev = load_events()
    ev["mass"] = ev.ns >= MASS_SEC
    mass_days = set(ev.loc[ev.mass, "rec_date"])
    res = {"사건": len(ev), "알림 기준": f"nb ≥ {T_MAIN}", "창": f"A+1 … A+{L_MAIN}"}

    days, groups = window(cal, nb, T_MAIN, L_MAIN)
    ev["hi"] = ev.rec_date.isin(days)
    res["알림"] = hit_rate(cal, groups, mass_days, L_MAIN)
    res["알림"]["알림일 수(2016–)"] = int(((nb >= T_MAIN) & (nb.index >= "2016-01-01")).sum())
    res["주 판정 W − O"] = judge(ev, rng)
    res["묶음별"] = groups_stats(ev)
    wm = ev[ev.hi & ~ev.mass]
    res["W∖M 연도별 R"] = wm.groupby(wm.entry_date.dt.year).R.agg(["size", "mean"]).round(2).T.to_dict()
    res["W∖M 장세별"] = {rg: {p: st(wm[(wm.reg == rg) & wm.period.str.startswith(p)]) for p in ("앞", "최근")} for rg in ("횡보·전환", "하락장")}
    res["W∖M 복귀일까지(알림 뒤 영업일)"] = {}
    alarm_pos = np.flatnonzero(nb.to_numpy() >= T_MAIN)
    rec_pos = cal.get_indexer(wm.rec_date)
    lag = np.array([int(r - alarm_pos[alarm_pos < r].max()) if (alarm_pos < r).any() else -1 for r in rec_pos])
    res["W∖M 복귀일까지(알림 뒤 영업일)"] = {int(k): st(wm[lag == k]) for k in sorted(set(lag)) if k > 0}

    early = ev.period == "앞"
    res["계좌(15칸 · 깊이 순)"] = {}
    for name, sel in (("W 알림 창", ev.hi), ("M 대량 복귀일", ev.mass), ("W∖M", ev.hi & ~ev.mass), ("O 창 밖", ~ev.hi),
                      ("W ∪ M", ev.hi | ev.mass)):
        res["계좌(15칸 · 깊이 순)"][name] = {"앞": acct(ev[sel & early]), "최근": acct(ev[sel & ~early]),
                                         "최근 상위1주 제외": acct(drop_top_weeks(ev[sel & ~early], 1)),
                                         "최근 상위3주 제외": acct(drop_top_weeks(ev[sel & ~early], 3))}

    doe = []
    for t, n in DOE:
        d, g = window(cal, nb, t, n)
        x = ev.assign(hi=ev.rec_date.isin(d))
        wmx = x[x.hi & ~x.mass]
        doe.append({"임계값": t, "창": n, "W 건수 앞/최근": [int((x.hi & early).sum()), int((x.hi & ~early).sum())],
                    "W − O 앞 / 최근": [diff(x[early]), diff(x[~early])], "상위1주 뺀 최근": diff(drop_top_weeks(x[~early], 1)),
                    "W∖M R 앞 / 최근": [st(wmx[wmx.period == "앞"])["R"], st(wmx[wmx.period != "앞"])["R"]],
                    "W∖M 상위1주 뺀 최근": robust_stats(wmx[wmx.period != "앞"]).get("상위1주 뺀 R"),
                    **{k: v for k, v in hit_rate(cal, g, mass_days, n).items() if k != "알림 묶음"}})
    res["DOE"] = doe

    ev.to_csv(results_dir() / "mass_break_alarm_events.csv", index=False, encoding="utf-8-sig")
    (results_dir() / "mass_break_alarm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
