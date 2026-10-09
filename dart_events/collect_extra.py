"""검증용 791종목 추가 DART 수집 — 9.242 – 9.245(자사주 소각 · CB/BW 오버행 · F-Score · 발생액)용.

  python dart_events/collect_extra.py --retire    # 주식(자기주식) 소각 결정 공시 → data/_dart/retire.csv (몇 분)
  python dart_events/collect_extra.py --cbdetail  # CB · BW 발행결정 상세(전환 · 행사 청구 시작일, 권면총액) → cb_detail.csv (몇 분)
  python dart_events/collect_extra.py --fullfs    # 사업보고서 전체 재무제표 주요 계정 2015 – (1 – 2시간, 이어받기) → fs_full.csv

모두 검증용 종목만(전 종목 수집 안 함). 운영 일일 실행에는 넣지 않는다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "dart_events", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import sys
import time
from datetime import datetime

import pandas as pd

from client import corp_codes, dart_dir, get
from universe_all import validation_codes

START_YEAR = 2015
# 전체 재무제표(fnlttSinglAcntAll) 계정 id → 이름. F-Score(Piotroski) · 발생액에 필요한 것만.
ACC_ID = {"ifrs-full_ProfitLoss": "ni", "ifrs-full_CashFlowsFromUsedInOperatingActivities": "cfo", "ifrs-full_Assets": "assets",
          "ifrs-full_Liabilities": "liab", "ifrs-full_NoncurrentLiabilities": "ncl", "ifrs-full_CurrentAssets": "ca",
          "ifrs-full_CurrentLiabilities": "cl", "ifrs-full_Revenue": "rev", "ifrs-full_GrossProfit": "gp",
          "ifrs-full_CostOfSales": "cogs", "ifrs-full_Equity": "equity", "ifrs-full_IssuedCapital": "cap"}
ACC_NM = {"당기순이익": "ni", "당기순이익(손실)": "ni", "영업활동현금흐름": "cfo", "영업활동으로인한현금흐름": "cfo", "자산총계": "assets",
          "부채총계": "liab", "비유동부채": "ncl", "유동자산": "ca", "유동부채": "cl", "매출액": "rev", "수익(매출액)": "rev",
          "영업수익": "rev", "매출총이익": "gp", "매출원가": "cogs", "자본총계": "equity", "자본금": "cap"}


def num(s) -> float | None:
    try:
        return float(str(s).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def corps() -> pd.DataFrame:
    cc = corp_codes()
    return cc[cc["stock_code"].isin(set(validation_codes()))].reset_index(drop=True)


def retire() -> None:
    rows, today = [], datetime.now().strftime("%Y%m%d")
    cc = corps()
    for n, (corp, code) in enumerate(zip(cc.corp_code, cc.stock_code), 1):
        for ty in ("I", "B"):
            page = 1
            while True:
                body = get("list", corp_code=corp, bgn_de=f"{START_YEAR}0101", end_de=today, pblntf_ty=ty, page_no=str(page), page_count="100")
                for x in body.get("list", []):
                    nm = x["report_nm"]
                    if "소각" in nm and "정정" not in nm:
                        rows.append({"stock_code": code, "rcept_dt": x["rcept_dt"], "report_nm": nm.strip(), "rcept_no": x["rcept_no"], "ty": ty})
                if page >= int(body.get("total_page") or 1):
                    break
                page += 1
        if n % 100 == 0:
            print(f"소각 {n}/{len(cc)} 종목 · {len(rows)}건", flush=True)
    pd.DataFrame(rows, columns=["stock_code", "rcept_dt", "report_nm", "rcept_no", "ty"]).drop_duplicates("rcept_no") \
        .to_csv(dart_dir() / "retire.csv", index=False, encoding="utf-8")
    print("소각 완료", len(rows), flush=True)


def cbdetail() -> None:
    ev = pd.read_csv(dart_dir() / "events.csv", dtype=str)
    have = set(ev[ev.type.isin(["cb", "bw"])].stock_code)
    cc = corps()
    cc = cc[cc.stock_code.isin(have)]
    rows, today = [], datetime.now().strftime("%Y%m%d")
    for n, (corp, code) in enumerate(zip(cc.corp_code, cc.stock_code), 1):
        for ep, kind, bg, ed, px in (("cvbdIsDecsn", "cb", "cvrqpd_bgd", "cvrqpd_edd", "cv_prc"), ("bdwtIsDecsn", "bw", "expd_bgd", "expd_edd", "ex_prc")):
            for y0 in range(START_YEAR, datetime.now().year + 1, 3):        # 기간을 3년씩 나눠 요청
                body = get(ep, corp_code=corp, bgn_de=f"{y0}0101", end_de=min(f"{y0 + 2}1231", today))
                for x in body.get("list", []):
                    rows.append({"stock_code": code, "kind": kind, "rcept_no": x.get("rcept_no"), "rcept_dt": (x.get("rcept_no") or "")[:8],
                                 "face": num(x.get("bd_fta")), "price": num(x.get(px)), "claim_start": x.get(bg), "claim_end": x.get(ed),
                                 "pay_dt": x.get("pymd") or x.get("bdis_mthn"), "raw_bgd": x.get(bg)})
        if n % 50 == 0:
            print(f"CB/BW {n}/{len(cc)} 종목 · {len(rows)}건", flush=True)
    pd.DataFrame(rows).drop_duplicates("rcept_no").to_csv(dart_dir() / "cb_detail.csv", index=False, encoding="utf-8")
    print("CB/BW 완료", len(rows), flush=True)


def fullfs() -> None:
    path = dart_dir() / "fs_full.csv"
    done = set()
    if path.exists():
        old = pd.read_csv(path, dtype={"stock_code": str})
        done = set(zip(old.stock_code, old.year.astype(int)))
    cc = corps()
    years = range(START_YEAR, datetime.now().year)
    t0, calls = time.time(), 0
    for n, (corp, code) in enumerate(zip(cc.corp_code, cc.stock_code), 1):
        rows = []
        for y in years:
            if (code, y) in done:
                continue
            got = False
            for fs in ("CFS", "OFS"):
                body = get("fnlttSinglAcntAll", corp_code=corp, bsns_year=str(y), reprt_code="11011", fs_div=fs)
                calls += 1
                lst = body.get("list", [])
                if not lst:
                    continue
                for x in lst:
                    acc = ACC_ID.get(x.get("account_id")) or ACC_NM.get((x.get("account_nm") or "").replace(" ", ""))
                    if acc is None:
                        continue
                    if acc == "ni" and x.get("sj_div") not in ("IS", "CIS"):
                        continue
                    rows.append({"stock_code": code, "year": y, "fs_div": fs, "rcept_dt": (x.get("rcept_no") or "")[:8], "account": acc,
                                 "amount": num(x.get("thstrm_amount")), "prev": num(x.get("frmtrm_amount"))})
                got = True
                break
            if not got:
                rows.append({"stock_code": code, "year": y, "fs_div": "", "rcept_dt": "", "account": "none", "amount": None, "prev": None})
        if rows:
            df = pd.DataFrame(rows).drop_duplicates(["stock_code", "year", "account"], keep="first")
            df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")
        if n % 25 == 0:
            print(f"전체 재무 {n}/{len(cc)} 종목 · 호출 {calls} · {time.time() - t0:.0f}초", flush=True)
    print("전체 재무 완료", calls, flush=True)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--retire", action="store_true")
    ap.add_argument("--cbdetail", action="store_true")
    ap.add_argument("--fullfs", action="store_true")
    a = ap.parse_args()
    if a.retire:
        retire()
    if a.cbdetail:
        cbdetail()
    if a.fullfs:
        fullfs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
