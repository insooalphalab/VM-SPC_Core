"""9.145 부록: 같은 날 사건 순서 20가지로 칸 크기 · 13% 제외 결과의 흔들림을 본다."""
import sys, json, warnings
sys.path.insert(0, "research")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from validate_position_sizing import SPLIT, account, paths
from validate_sideways_breakout import results_dir
d = pd.read_csv(results_dir() / "loss_tail_events.csv", parse_dates=["entry_date"], dtype={"code": str})
d["code"] = d.code.str.zfill(6)
k = float(d.loc[d.entry_date < SPLIT, "sp"].median())
res = {}
for per, ev in (("앞", d[d.entry_date < SPLIT]), ("최근", d[d.entry_date >= SPLIT])):
    ev = ev.reset_index(drop=True); cal, pth = paths(ev); sp = ev.sp.to_numpy(); cut = sp >= 0.13
    base = {"S0": np.ones(len(ev)), "S1": np.minimum(1, k / sp)}
    rows = []
    for sd in range(20):
        order = np.random.default_rng(100 + sd).permutation(len(ev))
        r = {}
        for t, b in base.items():
            r[t] = account(cal, pth, b, order); r[t + "X"] = account(cal, pth, np.where(cut, 0, b), order)
        rows.append(r)
    out = {}
    for t in ("S0", "S0X", "S1", "S1X"):
        cg = np.array([r[t]["연수익"] for r in rows]); md = np.array([r[t]["낙폭"] for r in rows])
        out[t] = {"연수익 중앙 [최소, 최대]": [round(float(np.median(cg)), 4), round(float(cg.min()), 4), round(float(cg.max()), 4)],
                  "낙폭 중앙 [최소, 최대]": [round(float(np.median(md)), 4), round(float(md.min()), 4), round(float(md.max()), 4)]}
    for a, b in (("S1", "S0"), ("S0X", "S0"), ("S1X", "S1")):
        dm = np.array([r[a]["낙폭"] - r[b]["낙폭"] for r in rows]); dc = np.array([r[a]["연수익"] - r[b]["연수익"] for r in rows])
        out[f"{a}−{b}"] = {"낙폭 차이 중앙 [최소, 최대] (+는 얕아짐)": [round(float(np.median(dm)), 4), round(float(dm.min()), 4), round(float(dm.max()), 4)],
                          "연수익 차이 중앙 [최소, 최대]": [round(float(np.median(dc)), 4), round(float(dc.min()), 4), round(float(dc.max()), 4)],
                          "낙폭이 얕아진 순서 수 / 20": int((dm > 0).sum()), "연수익이 오른 순서 수 / 20": int((dc > 0).sum())}
    res[per] = out
(results_dir() / "sizing_order_robust.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
