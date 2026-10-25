"""종목별 공매도 일별 · 대차거래 일별 — KIS 국내주식 공매도 일별추이(FHPST04830000) · 종목별 일별 대차거래추이(HHPST074500C0), 2016~.
검증용 약 790종목만(9.247 공매도 · 대차 검증용). 이어받기: 이미 받은 종목은 건너뜀.

  python stock_track/collect_short.py [--interval 0.07]
  python stock_track/collect_short.py --update      # 이미 받은 종목에 마지막 날 − 10일부터 이어 붙이기(월말 실전 기록 9.355용, 약 5분)
→ data/_short/{code}.csv  열: date, close, vol, ssts_qty(공매도 수량), ssts_vol_pct(공매도 거래량 비중 %), ssts_amt_pct(대금 비중 %),
  loan_new · loan_rdmp(대차 신규 · 상환 주수), loan_stcn(대차 잔고 주수), loan_amt(대차 잔고 금액, KIS 원값)
공매도 금지 구간(2020-03-16 – 2021-05-02 전 종목, 2021-05-03 – 2023-11-05 코스피200 · 코스닥150 밖, 2023-11-06 – 2025-03-30 전 종목)은 0으로 온다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

from kis_client import RateLimitedCaller, to_float
from universe_all import validation_codes
from v2_config import data_dir, last_complete_day

START = "20160101"
SHORT = ("/uapi/domestic-stock/v1/quotations/daily-short-sale", "FHPST04830000")
LOAN = ("/uapi/domestic-stock/v1/quotations/daily-loan-trans", "HHPST074500C0")


def path(code: str):
    d = data_dir() / "_short"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{code}.csv"


def load_short(code: str) -> pd.DataFrame | None:
    p = path(code)
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"date": str})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.drop_duplicates("date", keep="last").set_index("date").sort_index()


def pages(c: RateLimitedCaller, kind: str, code: str, end: str, start: str = START) -> dict:
    rows, cur = {}, end
    while cur >= start:
        if kind == "short":
            out = c.get(*SHORT, {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code, "FID_INPUT_DATE_1": start, "FID_INPUT_DATE_2": cur}).get("output2") or []
            key = "stck_bsop_date"
        else:
            out = c.get(*LOAN, {"MRKT_DIV_CLS_CODE": "3", "MKSC_SHRN_ISCD": code, "START_DATE": start, "END_DATE": cur, "CTS": ""}).get("output1") or []
            key = "bsop_date"
        got = [x for x in out if x.get(key) and x[key] not in rows and x[key] >= start]
        if not got:
            break
        for x in got:
            rows[x[key]] = x
        cur = (datetime.strptime(min(x[key] for x in got), "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        if len(out) < 100:
            break
    return rows


def one(c: RateLimitedCaller, code: str, end: str, start: str = START) -> int:
    s, l = pages(c, "short", code, end, start), pages(c, "loan", code, end, start)
    days = sorted(set(s) | set(l))
    rows = []
    for d in days:
        a, b = s.get(d, {}), l.get(d, {})
        rows.append({"date": d, "close": to_float(a.get("stck_clpr") or b.get("stck_prpr")), "vol": to_float(a.get("acml_vol") or b.get("acml_vol")),
                     "ssts_qty": to_float(a.get("ssts_cntg_qty")), "ssts_vol_pct": to_float(a.get("ssts_vol_rlim")), "ssts_amt_pct": to_float(a.get("ssts_tr_pbmn_rlim")),
                     "loan_new": to_float(b.get("new_stcn")), "loan_rdmp": to_float(b.get("rdmp_stcn")), "loan_stcn": to_float(b.get("rmnd_stcn")),
                     "loan_amt": to_float(b.get("rmnd_amt"))})
    new = pd.DataFrame(rows)
    if start != START and path(code).exists():          # 이어 붙이기: 겹치는 날은 새로 받은 값으로
        old = pd.read_csv(path(code), dtype={"date": str})
        new = pd.concat([old[~old.date.isin(set(new.date))], new]).sort_values("date") if len(new) else old
    new.to_csv(path(code), index=False, encoding="utf-8")
    return len(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=0.07)
    ap.add_argument("--update", action="store_true", help="이미 받은 종목에 마지막 날 − 10일부터 이어 붙이기")
    a = ap.parse_args()
    c = RateLimitedCaller(min_interval=a.interval)
    end = last_complete_day().strftime("%Y%m%d")
    if a.update:
        codes, t0, fail = [k for k in validation_codes() if path(k).exists()], time.time(), 0
        for n, code in enumerate(codes, 1):
            try:
                last = pd.read_csv(path(code), usecols=["date"], dtype={"date": str}).date.max()
                since = (datetime.strptime(last, "%Y%m%d") - timedelta(days=10)).strftime("%Y%m%d")
                if since < end:
                    one(c, code, end, since)
            except Exception as e:
                fail += 1
                print("실패", code, str(e)[:120], flush=True)
            if n % 100 == 0:
                print(f"공매도 · 대차 이어 붙이기 {n}/{len(codes)} 종목 · {time.time() - t0:.0f}초", flush=True)
        print("공매도 · 대차 이어 붙이기 완료", len(codes), "실패", fail, flush=True)
        return 1 if fail > len(codes) // 10 else 0
    codes = [k for k in validation_codes() if not path(k).exists()]
    t0 = time.time()
    for n, code in enumerate(codes, 1):
        try:
            one(c, code, end)
        except Exception as e:                       # 한 종목 실패는 건너뛰고 다음에 이어받기
            print("실패", code, str(e)[:120], flush=True)
        if n % 25 == 0:
            print(f"공매도 · 대차 {n}/{len(codes)} 종목 · {time.time() - t0:.0f}초", flush=True)
    print("공매도 · 대차 완료", len(codes), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
