"""9.145 손절 거리 13% 이상 돌파를 진입에서 제외하면 계좌가 좋아지는가."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_position_sizing import N_SHUF, SPLIT, account, paths  # noqa: E402
from validate_sideways_breakout import results_dir  # noqa: E402

CUT = 0.13


def rr(z: dict) -> dict:
    return {a: round(b, 4) if isinstance(b, float) else b for a, b in z.items()}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d = pd.read_csv(results_dir() / "loss_tail_events.csv", parse_dates=["entry_date"], dtype={"code": str})
    d["code"] = d.code.str.zfill(6)
    k = float(d.loc[d.entry_date < SPLIT, "sp"].median())
    res = {}
    for per, ev in (("앞", d[d.entry_date < SPLIT]), ("최근", d[d.entry_date >= SPLIT])):
        ev = ev.reset_index(drop=True)
        cal, pth = paths(ev)
        order = rng.permutation(len(ev))
        sp = ev.sp.to_numpy()
        cut = sp >= CUT
        out = {"제외 건수": int(cut.sum()), "제외 비율": round(float(cut.mean()), 4),
               "제외 사건 R · 칸 수익 · 큰 손실": [round(float(ev.R[cut].mean()), 3), round(float(ev.net[cut].mean()), 4), round(float(ev.big[cut].mean()), 3)]}
        for tag, base in (("S0", np.ones(len(ev))), ("S1", np.minimum(1, k / sp))):
            out[tag] = rr(account(cal, pth, base, order))
            out[tag + "X"] = rr(account(cal, pth, np.where(cut, 0, base), order))
            sh = []
            for _ in range(N_SHUF):
                drop = np.zeros(len(ev), bool)
                drop[rng.choice(len(ev), int(cut.sum()), replace=False)] = True
                sh.append(account(cal, pth, np.where(drop, 0, base), order))
            md, cg = np.array([s["낙폭"] for s in sh]), np.array([s["연수익"] for s in sh])
            x = out[tag + "X"]
            out[tag + " 무작위 제외"] = {"연수익 중앙 [5, 95]": [round(float(np.median(cg)), 4), round(float(np.quantile(cg, .05)), 4), round(float(np.quantile(cg, .95)), 4)],
                                    "낙폭 중앙 [5, 95]": [round(float(np.median(md)), 4), round(float(np.quantile(md, .05)), 4), round(float(np.quantile(md, .95)), 4)],
                                    "무작위가 더 얕은 비율": round(float((md > x["낙폭"]).mean()), 3), "무작위가 더 높은 수익 비율": round(float((cg > x["연수익"]).mean()), 3)}
        res[per] = out
    for tag in ("S0", "S1"):
        sh = [res[p][tag + " 무작위 제외"] for p in ("앞", "최근")]
        full = all(s["무작위가 더 얕은 비율"] <= 0.05 and s["무작위가 더 높은 수익 비율"] <= 0.5 for s in sh)
        half = all(s["무작위가 더 얕은 비율"] < 0.5 and s["무작위가 더 높은 수익 비율"] <= 0.5 for s in sh)
        res[tag + "X 판정"] = "검증됨" if full else "약함" if half else "아님"
    (results_dir() / "sizing_cut.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
