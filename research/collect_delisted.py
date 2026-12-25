"""9.358 생존 편향용 — 2016년 이후 상장폐지된 코스피 · 코스닥 주식(스팩 제외) 자료 수집 → data/_delisted/ (기존 data/ 는 건드리지 않음).

  python research/collect_delisted.py list     # DART 고유번호 표 중 지금 마스터에 없는 코드 → KIS 상품기본조회 → list.csv
  python research/collect_delisted.py kis      # 일봉(2015 –) · 투자자별 · 프로그램 · 공매도(2016 –), 이어받기
  python research/collect_delisted.py dart     # 분기 재무 · 잠정실적 · 사업보고서 전체 재무, 이어받기

수집 함수는 기존 것(collect_investor_detail · collect_program · collect_short · dart_events)을 그대로 쓰고 V2_DATA_DIR 로 저장 위치만 바꾼다.
예약 작업(평일 07:00 – 08:10 · 16:00 – 19:00)과 겹치면 멈춘다 — 다시 실행하면 남은 것만 받는다.
"""
from __future__ import annotations

import os
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
OUT = _ROOT / "data" / "_delisted"
os.environ["V2_DATA_DIR"] = str(OUT)
for _p in (_ROOT, _ROOT / "core", _ROOT / "stock_track", _ROOT / "dart_events"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import pandas as pd

import collect_investor_detail as ci
import collect_program as cp
import collect_short as cs
from kis_client import STOCKINFO_PATH, STOCKINFO_TR, RateLimitedCaller, fetch_daily_bars
from universe_all import all_common_stocks
from v2_config import LONG_HISTORY
from v2_datastore import bars_path, save_bars

LIST = OUT / "list.csv"
PER_SEC, WORKERS = 14, 8


class Stop(Exception):
    pass


def blocked() -> bool:
    n = datetime.now()
    hm = n.hour * 60 + n.minute
    return n.weekday() < 5 and (6 * 60 + 50 <= hm < 8 * 60 + 10 or 15 * 60 + 50 <= hm < 19 * 60)


class Shared:
    """스레드가 함께 지키는 초당 호출 상한 — RateLimitedCaller 앞에서 자리를 받는다."""
    lock, nxt = threading.Lock(), 0.0

    def __init__(self):
        self.c = RateLimitedCaller(min_interval=0.0, max_retries=5)

    def get(self, *a):
        if blocked():
            raise Stop
        with Shared.lock:
            t = max(Shared.nxt, time.monotonic())
            Shared.nxt = t + 1 / PER_SEC
        time.sleep(max(0.0, t - time.monotonic()))
        return self.c.get(*a)


def run(items: list, fn, label: str) -> int:
    t0, done, fail = time.time(), 0, 0

    def one(x):
        for k in range(3):
            try:
                fn(Shared(), x)
                return None
            except Stop:
                return "stop"
            except Exception as e:
                err = f"{x} {str(e)[:120]}"
                time.sleep(1 + k)
        return err

    with ThreadPoolExecutor(WORKERS) as ex:
        for r in ex.map(one, items):
            done += 1
            if r == "stop":
                fail += 1
            elif r:
                fail += 1
                print("실패", label, r, flush=True)
            if done % 50 == 0:
                print(f"{label} {done}/{len(items)} · {time.time() - t0:.0f}초", flush=True)
    print(f"{label} 끝 {done - fail}/{len(items)} · {time.time() - t0:.0f}초", flush=True)
    return fail


def make_list() -> int:
    cc = pd.read_csv(_ROOT / "data" / "_dart" / "corp_codes.csv", dtype=str)
    cur = {x[0] for x in all_common_stocks()}
    cand = cc[~cc.stock_code.isin(cur) & cc.stock_code.str.endswith("0")].drop_duplicates("stock_code")
    rows = []

    def one(c, code):
        rows.append({"code": code, **(c.get(STOCKINFO_PATH, STOCKINFO_TR, {"PRDT_TYPE_CD": "300", "PDNO": code}).get("output") or {})})
    fail = run(sorted(cand.stock_code), one, "목록")
    d = pd.DataFrame(rows).merge(cand.rename(columns={"stock_code": "code"}), on="code")
    d = d[(d.scty_grp_id_cd == "ST") & d.mket_id_cd.isin(["STK", "KSQ"]) & (d.lstg_abol_dt >= "20160101")
          & ~d.prdt_abrv_name.str.contains("스팩|기업인수")].sort_values("code")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(LIST, index=False, encoding="utf-8")
    print("상장폐지", len(d), d.mket_id_cd.value_counts().to_dict(), flush=True)
    return fail


def kis() -> int:
    d = pd.read_csv(LIST, dtype=str)
    end = dict(zip(d.code, d.lstg_abol_dt))
    ymd = lambda s: date(int(s[:4]), int(s[4:6]), int(s[6:]))

    def bars(c, code):
        save_bars(LONG_HISTORY, code, fetch_daily_bars(c, code, date(2015, 1, 1), ymd(end[code])))

    def inv(c, code):
        pd.DataFrame(ci.fetch(c, code, end[code], "20160101")).to_csv(ci.detail_path(code), index=False, encoding="utf-8")

    def prog(c, code):
        pd.DataFrame(cp.fetch(c, code, end[code], "20160101")).to_csv(cp.program_path(code), index=False, encoding="utf-8")

    fail = 0
    for label, fn, path in (("일봉", bars, lambda k: bars_path(LONG_HISTORY, k)), ("투자자별", inv, ci.detail_path),
                            ("프로그램", prog, cp.program_path), ("공매도 · 대차", lambda c, k: cs.one(c, k, end[k]), cs.path)):
        fail += run([k for k in d.code if not path(k).exists()], fn, label)
    return fail


def dart() -> int:
    import collect as dc
    import collect_extra as dx
    d = pd.read_csv(LIST, dtype=str)
    cc = d[["corp_code", "code", "corp_name"]].rename(columns={"code": "stock_code"})
    yr = dict(zip(d.corp_code, d.lstg_abol_dt.str[:4].astype(int)))
    dd = OUT / "_dart"
    if not (dd / "financials.csv").exists():
        dc.collect_financials(cc, 2015, merge=False)
        print("분기 재무 끝", flush=True)
    if not (dd / "prelim.csv").exists():
        dc.collect_prelim(cc)
        print("잠정실적 끝", flush=True)
    real = dx.get
    dx.get = lambda ep, **p: {"status": "013", "list": []} if int(p.get("bsns_year", 0)) >= yr[p["corp_code"]] else real(ep, **p)   # 폐지된 해부터는 묻지 않음
    dx.corps = lambda: cc
    dx.fullfs()
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(1 if {"list": make_list, "kis": kis, "dart": dart}[sys.argv[1]]() else 0)
