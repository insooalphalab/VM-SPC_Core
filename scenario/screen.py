"""오늘의 후보 — 검증용 791종목(센서 · 코스피 1–400 · 코스닥 1–200 · 관심)에서 **현재 장세의 전략표(PLAYBOOK)** 에 맞는 규칙이 오늘 종가로 충족된 종목.

장세(render_risk.market_state: 상승장 / 횡보·전환 / 하락장, 검증이력 9.37~9.40)가 바뀌면 전략표의 해당 줄이 자동으로 쓰인다.
전략을 추가·교체할 때는 finder 함수 하나와 PLAYBOOK 한 줄만 고치면 된다. 목록마다 상위 PICK개를 관심 종목 페이지와
같은 양식으로 results/scenario/screen.html 에 만든다. 추천이 아니라 규칙 충족 목록이다.

  python scenario/screen.py            # 일봉 갱신 포함(첫 실행은 비센서 종목 5년치 수집으로 수 분)
  python scenario/screen.py --no-fetch
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "scenario", _ROOT / "dart_events", _ROOT / "stock_track", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
import sys

import numpy as np
import pandas as pd

import render_risk as rr

from risk_data import OWN_BASKET, _own_dir, _own_names, active_state, in_baskets, load_stock
from risk_judge import market_state, trend_components
from universe_all import screen_universe

from box_rules import BOX
from v2_config import results_dir

from finders import PLAYBOOK, RECENT, cup_handle, earnings_fresh, pbr_low, program_z, rate, rs_raw, winrate_table
from screen_watch import MASS_SECTORS, RECOVER_DAYS, dump_mult, observe, recoveries, recovery_breadth
from screen_view import lead_html

PICK = 5
RS_CUT = 0.70        # 돌파 목록은 RS 등급 70 이상만(9.62: 상승장 +0.27R vs 나머지 +0.06R, 2021 이후 차이 +0.32R)


def sector_cobreak(items: list[dict], closes: dict) -> None:
    """돌파 후보에 섹터 동반 여부를 붙인다(9.137, 약함): 돌파일 ±3거래일 안에 그 종목의 섹터 단위도 30일 박스 첫 돌파.
    섹터 단위 = state/sector_map.json — ETF 기준이면 그 ETF 일봉(고가 박스), 섹터 기준이면 같은 업종 종목 같은 비중 종가 지수(종가 박스)."""
    try:
        import sector_map
        from v2_config import LONG_HISTORY
        from v2_datastore import load_bars
        smap = sector_map.load()
    except Exception as e:
        print(f"섹터 동반 생략: {e}", file=sys.stderr)
        return
    cache = {}

    def first_breaks(key, basis):
        if (basis, key) in cache:
            return cache[(basis, key)]
        out = None
        if basis == "ETF":
            b = load_bars(LONG_HISTORY, key)
            if b is not None and len(b) > BOX + 60:
                h, c = b["high"], b["close"]
                out = (b.index, c.to_numpy(), h.rolling(BOX).max().shift(1).to_numpy())
        else:
            mem = [k for k in closes if SECTOR_OF.get(k) == key]          # 9.136처럼 그 업종 검증용 종목 전부
            if len(mem) >= 5:
                r = pd.DataFrame({k: closes[k].pct_change() for k in mem}).sort_index()
                r = r.loc[r.notna().sum(axis=1) >= 5].mean(axis=1).fillna(0)
                c = (1 + r).cumprod()
                out = (c.index, c.to_numpy(), c.rolling(BOX).max().shift(1).to_numpy())
        if out is not None:
            idx, c, H = out
            brk = (c > H) & ~(np.r_[False, c[:-1] > H[:-1]])
            out = (idx, brk)
        cache[(basis, key)] = out
        return out

    for x in items:
        v = smap.get(x["code"])
        if x.get("kind") != "breakout" or not v or x.get("b_day") is None:
            continue
        u = first_breaks(v["key"], v["basis"])
        if u is None:
            continue
        idx, brk = u
        k = int(idx.searchsorted(x["b_day"]))
        x["sector"] = ("ETF 기준 " if v["basis"] == "ETF" else "섹터 기준 ") + v["label"]
        x["co"] = bool(brk[max(k - 3, 0):k + 4].any())


SECTOR_OF: dict = {}       # 종목 → 거래소 업종 키(섹터 기준 지수 구성용) — scan()에서 채움


def seed_from_long_history(codes: list[str]) -> int:
    """검증용으로 받아 둔 data/_long_history 일봉(2015~)이 있으면 data/_scenario 로 복사 — 첫 실행에 5년치를 다시 받지 않게.
    이후엔 load_stock 의 증분 갱신이 최근분만 받는다."""
    import shutil
    from v2_config import LONG_HISTORY, data_dir
    src, dst, n = data_dir() / LONG_HISTORY, data_dir() / OWN_BASKET, 0
    dst.mkdir(parents=True, exist_ok=True)
    for code in codes:
        if not (dst / f"{code}.csv").exists() and (src / f"{code}.csv").exists() and not in_baskets(code):
            shutil.copyfile(src / f"{code}.csv", dst / f"{code}.csv")
            n += 1
    return n


def scan(fetch: bool) -> dict:
    uni = screen_universe()
    names = _own_names()                                   # 탭 이름이 코드로 뜨지 않게 — 넓힌 모집단 이름을 리스크 페이지 이름표에 채움
    if any(c not in names for c, _ in uni):
        names.update({c: n for c, n in uni})
        (_own_dir() / "names.json").write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    seed_from_long_history([c for c, _ in uni])
    caller = None
    if fetch:
        from kis_client import RateLimitedCaller
        caller = RateLimitedCaller()
    _, kb = load_stock("069500", caller)
    m = market_state(kb)
    state = m["state"] if m else "횡보·전환"
    play = PLAYBOOK[state]
    found = [[] for _ in play["lists"]]
    import market_actions
    acts = market_actions.active()
    skipped, rs, trend_raw, closes, rec, obs = [], {}, {}, {}, {}, []
    for code, name in uni:
        if acts.get(code, {}).get("level") == "제외":        # 거래소 조치 중(투자경고·단기과열·실질심사 등) — 손절이 규칙대로 안 될 수 있어 제외
            skipped.append(name)
            continue
        try:
            _, bars = load_stock(code, caller if not in_baskets(code) else None)
        except Exception as e:  # 한 종목 실패로 멈추지 않는다
            print(f"건너뜀 {code}: {e}", file=sys.stderr)
            continue
        closes[code] = bars["close"]                         # 섹터 기준 업종 지수용(필터 전 전체)
        if state != "상승장" and len(bars) > BOX + RECENT + RECOVER_DAYS + 2:
            for d in recoveries(bars):                       # 대량 복귀일 판정은 응축 필터 전 전 종목 기준(9.152와 같음)
                rec.setdefault(d, set()).add(code)
        if state != "상승장" and len(bars) >= 300:            # 평소 날 관찰 — 9.207 사건처럼 하락장 응축 필터(9.39) 전 전 종목
            try:
                ob = observe(code, bars)
                if ob:
                    obs.append({"code": code, "name": name, **ob})
            except Exception as e:
                print(f"관찰 판정 생략 {code}: {e}", file=sys.stderr)
        if len(bars) < 300 or (play["filter"] and not play["filter"](bars)):
            continue
        rs[code] = rs_raw(bars)
        trend_raw[code] = trend_components(bars, code)
        st = active_state(bars)
        for i, (_, fn) in enumerate(play["lists"]):
            x = fn(bars, st)
            if x and x.get("kind") == "breakout":
                x["cup"] = cup_handle(bars)
                x["earn"] = earnings_fresh(code, bars)
            if x and x.get("kind") not in ("breakout", "retest") and st.get("b_date") is not None:
                x["prog_z"] = program_z(code, bars, st["b_date"])
                x["pbr_low"] = pbr_low(code, bars, st["b_date"])
                if x.get("rec_day"):
                    x["vmult"] = dump_mult(bars, st["b_date"], x["rec_day"])
            if x:
                found[i].append({"code": code, "name": name, **x})
    rs_pct = pd.Series({k: v for k, v in rs.items() if v is not None}).rank(pct=True)
    if any(x.get("kind") == "breakout" for xs in found for x in xs):
        try:
            from validate_industry_action import sectors
            SECTOR_OF.update(sectors())
        except Exception as e:
            print(f"업종 분류 생략: {e}", file=sys.stderr)
        sector_cobreak([x for xs in found for x in xs], closes)
    pd.DataFrame(trend_raw).T.to_csv(results_dir() / "scenario" / "trend_xs.csv")   # 리스크 시나리오의 추세 강도 순위 기준(9.81·9.85)
    try:                                                     # 실적 성장 표시(9.78, 방향만 일치 → 약함) — DART 재무 없으면 생략
        from growth import features as growth_features, load_tables
        ni_t, rev_t = load_tables()
    except Exception as e:
        print(f"실적 표시 생략: {e}", file=sys.stderr)
        ni_t = rev_t = None
    today = kb.index[-1] + pd.Timedelta(days=1)
    table = winrate_table()
    for xs in found:
        for x in xs:
            x["rs"] = rs_pct.get(x["code"])
            if ni_t is not None and x.get("kind") == "breakout":
                x["growth"] = growth_features(x["code"], today, ni_t, rev_t)
            x.update(rate(x, state, table))
    breadth = recovery_breadth(rec) if state != "상승장" else None
    massed = [0] * len(found)
    if breadth is not None:                                  # 가짜 이탈은 대량 복귀일에 복귀한 종목만(9.152) — 평소 날 복귀는 기대값 ≈ 0
        massed = [sum(1 for x in xs if x.get("rec_day") and x.get("star") and x["rec_day"] not in breadth["mass"]) for xs in found]
        found = [[x for x in xs if not x.get("rec_day") or x["rec_day"] in breadth["mass"]] for xs in found]
    # 돌파 목록은 RS 70 이상만(9.62) — 리테스트는 검증 대상이 아니라 그대로.
    weak = [sum(1 for x in xs if x.get("kind") == "breakout" and not (x["rs"] or 0) >= RS_CUT) for xs in found]
    found = [[x for x in xs if x.get("kind") != "breakout" or (x["rs"] or 0) >= RS_CUT] for xs in found]
    # 가짜 이탈 목록은 별(이탈 깊이 3.5% 이상)이 있는 종목만 — 얕은 이탈은 승률이 평소와 거의 같아 아예 뺀다(사용자 결정).
    # 돌파 목록은 깊이 개념이 없어 그대로 둔다.
    shallow = [sum(1 for x in xs if x.get("depth") is not None and not x.get("star")) for xs in found]
    found = [[x for x in xs if x.get("depth") is None or x.get("star")] for xs in found]
    for xs in found:                                         # 별 반 개 추가: 이탈일 PBR 5년 밴드 하위 10%(9.121, 횡보 · 하락장 최근경향)
        for x in xs:
            if x.get("star") and x.get("pbr_low") and state != "상승장":
                x["star"] += "☆"
    win_key = ((lambda x: (-(x["win"] if x["win"] is not None else -1), -(x["R"] or 0), -x["score"])) if table   # 같은 칸이면 기존 순위(이탈 깊이 등)
               else (lambda x: (not x["t2"], -x["score"])))
    # 가짜 이탈은 손절 거리(지금 가격 기준) 짧은 순 — 9.218: 칸이 모자라는 대량 복귀일에 손절 거리 짧은 순 매수가 무작위보다
    # 연수익÷낙폭 0.74 vs 0.50(앞) · 1.92 vs 1.21(최근), 2026-10-07 사용자 결정. 돌파는 승률 순 그대로.
    key = lambda x: (x["stop_pct"], -x["score"]) if x.get("stop_pct") is not None and x.get("depth") is not None else win_key(x)
    lists = [{"label": lab, "n": len(xs), "shallow_out": k, "weak_rs_out": w, "items": sorted(xs, key=key)[:PICK]}
             for (lab, _), xs, k, w in zip(play["lists"], found, shallow, weak)]
    strategy, mass = play["strategy"], None
    if breadth is not None:
        today = f"{kb.index[-1]:%Y-%m-%d}"
        t = breadth["days"].get(today, {"n": 0, "sectors": 0})
        mass = {"today": today in breadth["mass"], "n": t["n"], "sectors": t["sectors"], "cut": MASS_SECTORS,
                "recent": breadth["mass"], "last": breadth["last"], "ordinary_out": sum(massed)}
        if not any(ls["items"] for ls in lists):
            strategy = "신규 매수 없음 · 보유 관리"
    observe_out = None
    if breadth is not None:                                  # 대량 복귀일 복귀는 위 목록에 있으므로 평소 날 복귀만
        xs = [x for x in obs if x["rec_day"] not in breadth["mass"]]
        xs.sort(key=lambda x: x["stop_pct"])
        observe_out = {"n": len(xs), "items": xs[:PICK]}
    return {"state": state, "strategy": strategy, "why": play["why"], "lists": lists, "skipped": skipped, "n_universe": len(uni),
            "date": f"{kb.index[-1]:%Y-%m-%d}", "market": m, "mass": mass, "observe": observe_out}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    fetch = "--no-fetch" not in sys.argv
    r = scan(fetch)
    out = {k: v for k, v in r.items() if k != "market"}
    if out.get("observe"):                                   # 그림(SVG)은 화면에만
        out["observe"] = {**out["observe"], "items": [{k: v for k, v in x.items() if k != "chart"} for x in out["observe"]["items"]]}
    (results_dir() / "scenario").mkdir(parents=True, exist_ok=True)
    (results_dir() / "scenario" / "screen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    codes = list(dict.fromkeys(x["code"] for ls in r["lists"] for x in ls["items"]))
    for ls in r["lists"]:
        print(ls["label"], ls["n"], [x["name"] for x in ls["items"]])
    if not codes:
        print("오늘 규칙 충족 종목 없음")
    print(rr.build(codes, fetch=fetch, holdings={}, out_name="screen.html", title=f"오늘의 후보 — {r['strategy']}",
                   lead=lead_html(r), summary_name="screen_summary.json", theme="golden"))   # 디자인 시범(2026-10-09)
    return 0


if __name__ == "__main__":
    sys.exit(main())
