"""9.227 섹터 순환 전체 검토 — 분산비 · 기간별 반전 · 확인 단위 주기 — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_sector_cycle.py   → results/sector_cycle.json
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
from scipy.signal import find_peaks

import sector_map
import universe_all
from rejudge_top_rules import judge
from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT
from validate_industry_action import sectors
from validate_sector_rotation import sector_index
from v2_config import LONG_HISTORY, results_dir
from v2_datastore import load_bars

QS = (21, 63, 126, 252)
N_NULL = 1000
START = pd.Timestamp("2016-03-01")


def etf_index() -> tuple[pd.DataFrame, dict]:
    m = sector_map.load()
    lab = {v["key"]: v["label"] for v in m.values() if v["basis"] == "ETF"}
    cl = {}
    for k in lab:
        b = load_bars(LONG_HISTORY, k)
        if b is None or not len(b) or b.index[0] > pd.Timestamp("2016-06-30"):
            continue
        s = b["close"][b["close"] > 0]
        cl[k] = s
    return pd.DataFrame(cl).sort_index().ffill(), {k: lab[k] for k in cl}


def rel(levels: pd.DataFrame) -> pd.DataFrame:
    lv = np.log(levels[levels.index >= START - pd.Timedelta(days=400)])
    r = lv.diff()
    return r.sub(r.mean(axis=1), axis=0)


def vr(x: np.ndarray, q: int) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 * q:
        return np.nan
    cs = np.concatenate([[0], np.cumsum(x)])
    rq = cs[q:] - cs[:-q]
    return float(rq.var() / (q * x.var()))


def part1(r: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for k in r.columns:
        row = {"단위": k}
        for pn, lo, hi in (("앞", START, SPLIT), ("최근", SPLIT, pd.Timestamp("2100-01-01"))):
            x = r[k][(r.index >= lo) & (r.index < hi)].dropna().to_numpy()
            null = {q: [] for q in QS}
            for _ in range(N_NULL):
                y = rng.permutation(x)
                for q in QS:
                    null[q].append(vr(y, q))
            for q in QS:
                v = vr(x, q)
                row[f"VR{q} {pn}"] = round(v, 3)
                row[f"백분위{q} {pn}"] = round(float((np.array(null[q]) <= v).mean()), 3)
        for q in QS:
            row[f"판정{q}"] = ("순환 확인" if row[f"백분위{q} 앞"] <= 0.05 and row[f"백분위{q} 최근"] <= 0.05 else
                             "추세 지속 확인" if row[f"백분위{q} 앞"] >= 0.95 and row[f"백분위{q} 최근"] >= 0.95 else "")
        rows.append(row)
    return pd.DataFrame(rows)


def part2(r: pd.DataFrame, reg) -> dict:
    lv = r.cumsum()
    out = {}
    dates = lv.index[lv.index >= START]
    for L in QS:
        rows = []
        for i in range(0, len(dates), 21):
            t = lv.index.get_loc(dates[i])
            if t < L or t + 1 + L >= len(lv):
                continue
            past = lv.iloc[t] - lv.iloc[t - L]
            fut = lv.iloc[t + 1 + L] - lv.iloc[t + 1]
            ok = past.notna() & fut.notna()
            past, fut = past[ok], fut[ok]
            if len(past) < 10:
                continue
            lo, hi = past <= past.quantile(0.2), past >= past.quantile(0.8)
            rows.append({"code": "b", "entry_date": lv.index[t + 1], "sp": 1.0, "R": float((fut[lo].mean() - fut[hi].mean()) * 100),
                         "reg": reg.get(lv.index[t])})
        d = pd.DataFrame(rows)
        rg = np.random.default_rng(0)
        out[f"L{L}"] = {"전체": {"n": int(len(d)), "앞 평균%": round(float(d[d.entry_date < SPLIT].R.mean()), 2), "최근 평균%": round(float(d[d.entry_date >= SPLIT].R.mean()), 2),
                                "판정(양 = 반전)": judge(d, rg)},
                        "횡보·전환 형성": {"n": int((d.reg == "횡보·전환").sum()), "앞 평균%": round(float(d[(d.reg == "횡보·전환") & (d.entry_date < SPLIT)].R.mean()), 2),
                                       "최근 평균%": round(float(d[(d.reg == "횡보·전환") & (d.entry_date >= SPLIT)].R.mean()), 2),
                                       "판정(양 = 반전)": judge(d[d.reg == "횡보·전환"], rg)}}
    return out


def part3(r: pd.DataFrame, units: list, rng) -> dict:
    out = {}
    for k in units:
        x = r[k][r.index >= START].dropna()
        lvl = x.cumsum()
        osc = (lvl - lvl.rolling(120, min_periods=60).mean()).rolling(10, min_periods=5).mean().dropna()
        sd = osc.std()
        pk, _ = find_peaks(osc.values, prominence=sd, distance=10)
        tr, _ = find_peaks(-osc.values, prominence=sd, distance=10)
        up = [min([p for p in pk if p > q], default=None) for q in tr]
        up = [p - q for p, q in zip(up, tr) if p is not None]
        fr = np.fft.rfftfreq(len(lvl))
        m = (fr > 1 / 500) & (fr < 1 / 20)
        det = lvl.values - np.polyval(np.polyfit(np.arange(len(lvl)), lvl.values, 1), np.arange(len(lvl)))
        pw = np.abs(np.fft.rfft(det)) ** 2
        best = int(np.argmax(pw[m]))
        null = []
        for _ in range(N_NULL):
            y = np.cumsum(rng.permutation(x.values))
            y = y - np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))
            null.append((np.abs(np.fft.rfft(y)) ** 2)[m].max())
        out[k] = {"고점→고점 중앙": float(np.median(np.diff(pk))) if len(pk) > 1 else None, "저점→고점 중앙": float(np.median(up)) if up else None,
                  "주파수 최대 파워 주기(일)": round(float(1 / fr[m][best]), 1), "파워 귀무 백분위": round(float((np.array(null) <= pw[m][best]).mean()), 3)}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    ind = sectors()
    names = {c: n for c, n, _ in universe_all.all_common_stocks()}
    ui, grp = sector_index(ind)
    ex = {k: ", ".join(names.get(c, c) for c in list(grp[grp == k].index)[:3]) for k in ui.columns}
    ue, elab = etf_index()
    res = {"단위 수": {"업종": int(ui.shape[1]), "ETF": int(ue.shape[1])}, "묶음": {}}
    for nm, lvls, lab in (("U1 업종", ui, ex), ("U2 섹터 ETF", ue, elab)):
        r = rel(lvls)
        p1 = part1(r, rng)
        p1.insert(1, "이름", p1["단위"].map(lab))
        conf = sorted({row["단위"] for _, row in p1.iterrows() for q in QS if row[f"판정{q}"] == "순환 확인"})
        res["묶음"][nm] = {"① 분산비": p1.to_dict(orient="records"), "순환 확인 단위": conf,
                          "추세 지속 확인 단위": sorted({row["단위"] for _, row in p1.iterrows() for q in QS if row[f"판정{q}"] == "추세 지속 확인"}),
                          "① 요약(q별 VR 중앙 앞 / 최근)": {q: [round(float(p1[f"VR{q} 앞"].median()), 3), round(float(p1[f"VR{q} 최근"].median()), 3)] for q in QS},
                          "② 기간별 반전": part2(r, reg), "③ 확인 단위 주기": part3(r, conf, rng)}
        print(nm, "순환 확인", conf, "추세 지속", res["묶음"][nm]["추세 지속 확인 단위"], res["묶음"][nm]["① 요약(q별 VR 중앙 앞 / 최근)"], flush=True)
        for L, v in res["묶음"][nm]["② 기간별 반전"].items():
            print("  ", L, v["전체"]["앞 평균%"], v["전체"]["최근 평균%"], v["전체"]["판정(양 = 반전)"].get("판정"),
                  "| 횡보", v["횡보·전환 형성"]["앞 평균%"], v["횡보·전환 형성"]["최근 평균%"], v["횡보·전환 형성"]["판정(양 = 반전)"].get("판정"), flush=True)
    (results_dir() / "sector_cycle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
