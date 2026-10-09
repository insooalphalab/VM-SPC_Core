"""9.229 횡보·전환 섹터 시험의 검출력(MDE) — docs/검증/05_장세.md 사전 등록 그대로.

  python research/validate_sector_power.py   → results/sector_power.json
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

from validate_compression_regime import regime
from validate_fail_doe_market import SPLIT
from validate_industry_action import sectors
from validate_recover_sector import load_events
from validate_sector_cycle import START, rel
from validate_sector_momentum import tag
from validate_sector_rotation import sector_index
from v2_config import results_dir

N_BOOT, BLOCK_W = 2000, 12


def block_se(dates: pd.Series, vals: np.ndarray, rng) -> float:
    if len(vals) < 4:
        return np.nan
    wk = ((pd.to_datetime(dates) - pd.Timestamp("2016-01-04")).dt.days // 7 // BLOCK_W).to_numpy()
    keys, inv = np.unique(wk, return_inverse=True)
    s, c = np.bincount(inv, weights=vals), np.bincount(inv).astype(float)
    if len(keys) < 3:
        return np.nan
    idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(m.std())


def block_se_diff(da, va, db, vb, rng) -> float:
    wk = lambda d: ((pd.to_datetime(d) - pd.Timestamp("2016-01-04")).dt.days // 7 // BLOCK_W).to_numpy()
    keys = np.unique(np.concatenate([wk(da), wk(db)]))
    pos = {k: i for i, k in enumerate(keys)}
    ia, ib = np.array([pos[k] for k in wk(da)]), np.array([pos[k] for k in wk(db)])
    sa, ca = np.bincount(ia, weights=va, minlength=len(keys)), np.bincount(ia, minlength=len(keys)).astype(float)
    sb, cb = np.bincount(ib, weights=vb, minlength=len(keys)), np.bincount(ib, minlength=len(keys)).astype(float)
    idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    return float(np.nanstd(m))


def series(lv: pd.DataFrame, reg) -> dict:
    out = {}
    dates = lv.index[lv.index >= START]

    def form(step, L, H, kind):
        rows = []
        for i in range(0, len(dates), step):
            t = lv.index.get_loc(dates[i])
            if t < L or t + 1 + H >= len(lv):
                continue
            past = (lv.iloc[t] - lv.iloc[t - L]).dropna()
            fut = (lv.iloc[t + 1 + H] - lv.iloc[t + 1]).reindex(past.index).dropna()
            past = past[fut.index]
            lo, hi = past <= past.quantile(0.2), past >= past.quantile(0.8)
            ex = fut - fut.mean()
            v = {"weak": ex[lo].mean(), "ws": fut[lo].mean() - fut[hi].mean(), "strong": ex[hi].mean()}[kind]
            rows.append({"date": lv.index[t + 1], "reg": reg.get(lv.index[t]), "v": float(v) * 100})
        return pd.DataFrame(rows)

    out["S1 약세 바구니 초과(L20 · H20)"] = form(5, 20, 20, "weak")
    out["S2 약세 − 강세(L63 · H63)"] = form(21, 63, 63, "ws")
    out["S2 약세 − 강세(L126 · H126)"] = form(21, 126, 126, "ws")
    out["S3 강세 초과(L126 · H63)"] = form(21, 126, 63, "strong")
    out["S3 강세 초과(L126 · H126)"] = form(21, 126, 126, "strong")
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    reg = regime()
    ind = sectors()
    ui, grp = sector_index(ind)
    lv = rel(ui).cumsum()
    res = {"지표": {}}
    for nm, d in series(lv, reg).items():
        base = abs(float(d.v.mean()))
        row = {"기준 효과(전체 기간 |평균|, %)": round(base, 3)}
        for sn, x in (("전체 형성", d), ("횡보·전환 형성", d[d.reg == "횡보·전환"])):
            for pn, y in (("앞", x[x.date < SPLIT]), ("최근", x[x.date >= SPLIT])):
                se = block_se(y.date, y.v.to_numpy(), rng)
                row[f"{sn} {pn}"] = {"형성 수": int(len(y)), "평균%": round(float(y.v.mean()), 3) if len(y) else None,
                                     "SE%": round(se, 3) if np.isfinite(se) else None, "MDE%": round(2.8 * se, 3) if np.isfinite(se) else None,
                                     "MDE ÷ 기준 효과": round(2.8 * se / base, 2) if np.isfinite(se) and base > 0 else None}
        res["지표"][nm] = row
        print(nm, row["기준 효과(전체 기간 |평균|, %)"], {k: (v["형성 수"], v["MDE%"], v["MDE ÷ 기준 효과"]) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    fe = load_events()
    fe["R"] = fe.net / fe.sp
    fe = fe[fe.ns < 20]
    w = tag(fe, "entry_date", lv, grp)
    rk = (lv - lv.shift(20)).rank(axis=1, pct=True)
    pos = rk.index.searchsorted(fe.rec_date) - 1
    fe2 = fe.assign(ind=fe.code.map(grp))
    fe2["p20"] = [rk.iat[p, rk.columns.get_loc(k)] if p >= 0 and isinstance(k, str) and k in rk.columns else np.nan for p, k in zip(pos, fe2.ind)]
    fe2 = fe2.dropna(subset=["p20"])
    for nm, x, flag in (("E1 평소 날 가짜 이탈 · 약세 업종(20일 하위 20%) − 나머지 (R)", fe2, fe2.p20 <= 0.2),
                        ("E2 평소 날 가짜 이탈 · 강세 업종(126일 상위 20%) − 나머지 (R)", w, w.sec_pct >= 0.8)):
        base = abs(float(x[flag].R.mean() - x[~flag].R.mean()))
        row = {"기준 효과(전체 기간 |차이|, R)": round(base, 3)}
        for sn, m in (("전체", pd.Series(True, index=x.index)), ("횡보·전환", x.reg == "횡보·전환")):
            for pn, pm in (("앞", x.entry_date < SPLIT), ("최근", x.entry_date >= SPLIT)):
                a, b = x[m & pm & flag], x[m & pm & ~flag]
                se = block_se_diff(a.entry_date, a.R.to_numpy(), b.entry_date, b.R.to_numpy(), rng) if len(a) > 5 and len(b) > 5 else np.nan
                row[f"{sn} {pn}"] = {"해당 · 나머지 건수": [int(len(a)), int(len(b))], "차이": round(float(a.R.mean() - b.R.mean()), 3) if len(a) and len(b) else None,
                                     "SE": round(se, 3) if np.isfinite(se) else None, "MDE": round(2.8 * se, 3) if np.isfinite(se) else None,
                                     "MDE ÷ 기준 효과": round(2.8 * se / base, 2) if np.isfinite(se) and base > 0 else None}
        res["지표"][nm] = row
        print(nm, row["기준 효과(전체 기간 |차이|, R)"], {k: (v["해당 · 나머지 건수"], v["MDE"], v["MDE ÷ 기준 효과"]) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    (results_dir() / "sector_power.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
