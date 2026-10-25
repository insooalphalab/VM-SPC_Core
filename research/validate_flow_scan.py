"""9.320 종목 수급 전수 탐색(주체 14 × 측정 8 × 기간 3) — docs/검증/07_수급_외부자료.md 사전 등록 그대로.

  python research/validate_flow_scan.py   → results/flow_scan.json · flow_scan_cells.csv
                                             (중간 결과 results/flow_scan_parts/ — 끊겨도 다시 실행하면 이어서)

메모리를 아끼려고 나눠 계산한다(2026-10-14 사용자: PC 정리 없이 "되는 대로 나눠서").
  1) base.pkl: 리밸런스일(주 · 월 마지막 거래일) 행의 거래대금 · 수익 · 초과만(float32)
  2) 주체마다 그 주체 열만 읽어 측정 8개 → 24칸 → subj_{j}.pkl 저장 후 메모리 비움
  3) 마지막에 336칸 전체로 BH 한 번
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "research", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import gc
import json
import time
from datetime import datetime
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import validate_box as vb
import validate_fail_doe_market as m
from rejudge_top_rules import judge
from v2_config import LONG_HISTORY, data_dir, results_dir
from v2_datastore import load_bars
from validate_compression_regime import regime
from validate_hub_themes2 import bh

vb.BLOCK = 63
START = pd.Timestamp("2016-01-01")
INV = ["개인", "외국인", "기관합계", "금융투자", "투신", "사모", "은행", "보험", "기타금융", "연기금", "기타법인"]
SUBJ = INV + ["프로그램", "외국인+기관", "외국인+연기금"]
CONT = {"② 하루 크기": "m2", "③ 5일 누적": "m3", "④ 20일 누적": "m4", "⑤ 60일 누적": "m5", "⑧ 누적 가속": "m8"}
COND = {"① 하루 부호": "m1", "⑥ 연속 5일+": "m6", "⑦ 엇갈린 매집": "m7"}
MEAS = {**{k: (v, False) for k, v in CONT.items()}, **{k: (v, True) for k, v in COND.items()}}
HS = (5, 20, 60)
SEEN = {("① 하루 부호", "외국인"), ("① 하루 부호", "기관합계"), ("① 하루 부호", "외국인+기관"),
        ("③ 5일 누적", "외국인"), ("④ 20일 누적", "외국인"), ("⑤ 60일 누적", "외국인"),
        ("③ 5일 누적", "기관합계"), ("④ 20일 누적", "기관합계"), ("⑤ 60일 누적", "기관합계"),
        ("③ 5일 누적", "연기금"), ("④ 20일 누적", "연기금"), ("⑤ 60일 누적", "연기금"),
        ("⑧ 누적 가속", "외국인"), ("⑧ 누적 가속", "기관합계"), ("⑧ 누적 가속", "연기금"), ("⑧ 누적 가속", "개인")}
PARTS = results_dir() / "flow_scan_parts"


def codes() -> list[str]:
    return sorted(p.stem for p in (data_dir() / "_investor_detail").glob("*.csv") if (data_dir() / "_program" / p.name).exists())


def rebalance_dates() -> tuple[set, set]:
    cal = load_bars(LONG_HISTORY, "069500").index
    cal = cal[cal >= START]
    s = pd.Series(cal, index=cal)
    return set(s.groupby(cal.to_period("W-FRI")).max()), set(s.groupby(cal.to_period("M")).max())


def build_base() -> pd.DataFrame:
    f = PARTS / "base.pkl"
    if f.exists():
        return pd.read_pickle(f)
    wk, mo = rebalance_dates()
    keep = wk | mo
    parts = []
    for i, code in enumerate(codes()):
        b = load_bars(LONG_HISTORY, code)
        if b is None or len(b) < 300:
            continue
        b = m.clean(b)[["open", "close", "volume"]]
        pg = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "value"], dtype={"date": str})
        pg.index = pd.to_datetime(pg.date)
        x = b.join(pg[["value"]], how="inner")
        x = x[~x.index.duplicated()]
        if len(x) < 300:
            continue
        o, c, n = x.open.to_numpy(float), x.close.to_numpy(float), len(x)
        adv = x.value.where(x.value > 0, x.close * x.volume).rolling(20).mean().shift(1).to_numpy()
        sel = x.index.isin(list(keep))
        if not sel.any():
            continue
        row = {"date": x.index[sel], "code": code, "adv": adv[sel].astype(np.float32),
               "pr20": (x.close / x.close.shift(20) - 1).to_numpy()[sel].astype(np.float32)}
        for H in HS:
            r = np.full(n, np.nan)
            r[:n - H] = (c[H:] / o[1:n - H + 1] - 1) * 100
            row[f"ret{H}"] = r[sel].astype(np.float32)
        parts.append(pd.DataFrame(row))
        if i % 200 == 0:
            print("base", i, flush=True)
    P = pd.concat(parts, ignore_index=True)
    P["code"] = P.code.astype("category")
    for H in HS:
        P[f"x{H}"] = (P[f"ret{H}"] - P.groupby("date")[f"ret{H}"].transform("mean")).astype(np.float32)
        del P[f"ret{H}"]
    P["wk"], P["mo"] = P.date.isin(wk), P.date.isin(mo)
    PARTS.mkdir(parents=True, exist_ok=True)
    P.to_pickle(f)
    return P


def subject_flow(code: str, subj: str) -> pd.Series | None:
    if subj == "프로그램":
        d = pd.read_csv(data_dir() / "_program" / f"{code}.csv", usecols=["date", "prog_net"], dtype={"date": str})
        s = d.prog_net.astype(float)
    else:
        cols = {"외국인+기관": ["외국인", "기관합계"], "외국인+연기금": ["외국인", "연기금"]}.get(subj, [subj])
        d = pd.read_csv(data_dir() / "_investor_detail" / f"{code}.csv", usecols=["date"] + cols, dtype={"date": str})
        s = d[cols].sum(axis=1).astype(float) * 1e6
    s.index = pd.to_datetime(d.date)
    s = s[~s.index.duplicated()]
    return s if len(s) >= 300 else None


def subject_measures(P: pd.DataFrame, subj: str) -> pd.DataFrame:
    """base 행 순서에 맞춘 측정 7개(m7은 뒤에서) — 종목마다 그 주체 열만 읽는다."""
    out = {k: np.full(len(P), np.nan, np.float32) for k in ("m1", "m2", "m3", "m4", "m5", "m6", "m8")}
    for code, g in P.groupby("code", observed=True):
        s = subject_flow(code, subj)
        if s is None:
            continue
        pos = s > 0
        st = pos.groupby((~pos).cumsum()).cumsum()
        s5 = s.rolling(5).sum()
        raw = {"m1": pos.astype(float), "m2": s, "m3": s5, "m4": s.rolling(20).sum(), "m5": s.rolling(60).sum(),
               "m6": (st >= 5).astype(float), "m8": s5 - s5.shift(5)}
        adv = g.adv.to_numpy(float)
        for k, v in raw.items():
            vv = v.reindex(g.date).to_numpy(float)
            if k not in ("m1", "m6"):
                with np.errstate(all="ignore"):
                    vv = np.where(adv > 0, vv / adv, np.nan)
            out[k][g.index.to_numpy()] = vv.astype(np.float32)
    M = pd.DataFrame(out, index=P.index)
    pct = M.m4.groupby(P.date).rank(pct=True)
    M["m7"] = ((pct > 0.9) & (P.pr20 <= 0)).astype(np.float32).where(M.m4.notna())
    return M


def cell_series(dates: pd.Series, val: pd.Series, xr: pd.Series, cond: bool) -> pd.Series:
    x = pd.DataFrame({"date": dates, "v": val, "x": xr}).dropna()
    if cond:
        x = x[x.v > 0.5]
        g = x.groupby("date").x
        return g.mean()[g.size() >= 10]
    x = x[x.groupby("date").v.transform("size") >= 100]
    pct = x.groupby("date").v.rank(pct=True)
    return (x[pct > 0.9].groupby("date").x.mean() - x[pct <= 0.1].groupby("date").x.mean()).dropna()


def boot_p(s: pd.Series, rng) -> float | None:
    r = s[s.index >= m.SPLIT]
    if len(r) < 30:
        return None
    blk = np.busday_count(np.datetime64("2000-01-03"), r.index.to_numpy().astype("datetime64[D]")) // vb.BLOCK
    agg = pd.DataFrame({"v": r.to_numpy(), "b": blk}).groupby("b").v.agg(["sum", "size"]).to_numpy(float)
    sm = agg[rng.integers(0, len(agg), (vb.N_BOOT, len(agg)))].sum(1)
    mu = sm[:, 0] / sm[:, 1]
    return float(max(2 * min((mu <= 0).mean(), (mu >= 0).mean()), 1 / vb.N_BOOT))


def run_subject(P: pd.DataFrame, j: int, rng) -> None:
    f = PARTS / f"subj_{j:02d}.pkl"
    if f.exists():
        return
    subj = SUBJ[j]
    M = subject_measures(P, subj)
    cells = []
    for mname, (mk, cond) in MEAS.items():
        for H in HS:
            sel = P.wk if H == 5 else P.mo
            s = cell_series(P.date[sel], M[mk][sel], P[f"x{H}"][sel], cond)
            if len(s) < 60:
                continue
            df = pd.DataFrame({"code": "X", "entry_date": s.index, "R": s.to_numpy(float)})
            jp, jn = judge(df, rng), judge(df.assign(R=-df.R), rng)
            cost = 0.25 if cond else 0.5
            e, r_ = s[s.index < m.SPLIT], s[s.index >= m.SPLIT]
            d = 1 if r_.mean() >= 0 else -1
            cells.append({"측정": mname, "주체": subj, "기간": H, "날 수 앞/최근": [len(e), len(r_)],
                          "평균 앞/최근": [round(float(e.mean()), 3), round(float(r_.mean()), 3)],
                          "최근 CI": jp.get("최근 CI"), "최근1/최근2": [jp.get("R 최근1"), jp.get("R 최근2")],
                          "상위1% · 1주 뺀 최근": [jp.get("상위1% 뺀 최근"), jp.get("상위1주 뺀 최근")],
                          "이긴 날 비율 최근(최근 방향)": round(float((d * r_ > 0).mean()), 3),
                          "따라가기 판정": jp["판정"], "되돌림 판정": jn["판정"],
                          "비용 뺀 앞/최근(최근 방향)": [round(float(d * e.mean() - cost), 3), round(float(d * r_.mean() - cost), 3)],
                          "이미 본 칸": (mname, subj) in SEEN, "p": boot_p(s, rng), "_s": s})
    with open(f, "wb") as fh:
        pickle.dump(cells, fh)
    del M
    gc.collect()


def finish(P: pd.DataFrame, rng) -> None:
    cells = []
    for j in range(len(SUBJ)):
        with open(PARTS / f"subj_{j:02d}.pkl", "rb") as fh:
            cells += pickle.load(fh)
    for c_, q in zip(cells, bh([c_["p"] for c_ in cells])):
        c_["q"] = q
        c_["방향"] = "따라가기" if c_["따라가기 판정"] == "검증됨" else "되돌림" if c_["되돌림 판정"] == "검증됨" else ""
        c_["살아남음"] = bool(c_["방향"] and q is not None and q <= 0.10)
    surv = [c_ for c_ in cells if c_["살아남음"]]
    reg = regime()
    for subj in sorted({c_["주체"] for c_ in surv}, key=SUBJ.index):
        M = subject_measures(P, subj)
        for c_ in [z for z in surv if z["주체"] == subj]:
            s = c_["_s"]
            rg = reg.reindex(s.index, method="pad")
            c_["장세별 평균 앞/최근"] = {g: [round(float(s[(rg == g) & (s.index < m.SPLIT)].mean()), 3),
                                        round(float(s[(rg == g) & (s.index >= m.SPLIT)].mean()), 3)] for g in ("상승장", "횡보·전환", "하락장")}
            mk, cond = MEAS[c_["측정"]]
            H = c_["기간"]
            sel = P.wk if H == 5 else P.mo
            med = P.adv.groupby(P.date).transform("median")
            halves = []
            for part in (sel & (P.adv >= med), sel & (P.adv < med)):
                z = cell_series(P.date[part], M[mk][part], P[f"x{H}"][part], cond)
                halves.append(round(float(z[z.index >= m.SPLIT].mean()), 3))
            c_["거래대금 상 · 하 절반 평균 최근"] = halves
        del M
        gc.collect()
    for c_ in cells:
        c_.pop("_s", None)
    out = results_dir()
    pd.DataFrame(cells).to_csv(out / "flow_scan_cells.csv", index=False, encoding="utf-8-sig")
    t = pd.DataFrame(cells)
    summ = {"칸 수": len(cells), "살아남은 칸": len(surv), "따라가기 검증됨(q 무관)": int((t["따라가기 판정"] == "검증됨").sum()),
            "되돌림 검증됨(q 무관)": int((t["되돌림 판정"] == "검증됨").sum()), "q ≤ 0.10 칸": int((t.q <= 0.10).sum())}
    (out / "flow_scan.json").write_text(json.dumps({"요약": summ, "살아남은 칸": surv, "칸": cells}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    for c_ in sorted(cells, key=lambda z: z["p"] if z["p"] is not None else 1)[:25]:
        print({k: v for k, v in c_.items() if k != "p"})


def wait_hub_window() -> None:
    """평일 15:55 – 16:35는 허브 마감 수집(hub_pm)과 겹치지 않게 주체 사이에서 쉰다(2026-10-14 허브 요청)."""
    while True:
        now = datetime.now()
        hm = now.hour * 60 + now.minute
        if now.weekday() < 5 and 15 * 60 + 55 <= hm < 16 * 60 + 35:
            print("hub_pm 시간 — 16:35까지 대기", flush=True)
            time.sleep(60)
            continue
        return


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    P = build_base()
    print("base", P.shape, round(P.memory_usage(deep=True).sum() / 1e6), "MB", flush=True)
    for j, subj in enumerate(SUBJ):
        wait_hub_window()
        run_subject(P, j, np.random.default_rng(j))
        print("subject done", j, subj, flush=True)
    finish(P, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
