"""검증용 790종목 — 임원·주요주주 소유상황보고(내부자 매매) · 배당 수익률 수집 (검증 9.156 · 9.159).

  python dart_events/collect_insider.py --list      # 소유상황보고 목록 → data/_dart/insider.csv (종목당 1콜)
  python dart_events/collect_insider.py --docs      # 후보(대표이사 · 사실상지배주주 증가) 본문에서 "장내매수" 확인 → insider_reason.csv
  python dart_events/collect_insider.py --dividend  # 사업보고서 배당 수익률(보통주) → dividend.csv

목록 API는 최근 약 2년(2024-10–)만 주고, 최대주주는 "사실상지배주주"로 표시된다. 변동 사유(장내매수 · 증여 · 유증 배정 등)를 주지 않아 본문(document.xml)을 열어 확인한다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "dart_events", _ROOT / "stock_track"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import io
import re
import sys
import time
import zipfile

import pandas as pd
import requests

from client import BASE, MIN_INTERVAL, corp_codes, dart_dir, get
from secrets_loader import get_secret
from universe_all import validation_codes

DIV_YEARS = (2017, 2020, 2023, 2025)          # 사업보고서 1건이 당기 · 전기 · 전전기 3년치를 준다


def num(s) -> float | None:
    s = str(s).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def mapping() -> dict[str, str]:
    cc = corp_codes()
    m = dict(zip(cc.stock_code, cc.corp_code))
    return {c: m[c] for c in validation_codes() if c in m}


def collect_list() -> None:
    rows = []
    for i, (code, corp) in enumerate(mapping().items()):
        for x in get("elestock", corp_code=corp).get("list", []):
            rows.append({"stock_code": code, **x})
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(dart_dir() / "insider.csv", index=False, encoding="utf-8")
    print("done", len(rows))


def candidates() -> pd.DataFrame:
    d = pd.read_csv(dart_dir() / "insider.csv", dtype=str)
    inc = d.sp_stock_lmp_irds_cnt.map(num).fillna(0) > 0
    who = d.isu_exctv_ofcps.fillna("").str.contains("대표") | d.isu_main_shrholdr.fillna("").str.contains("사실상지배")
    return d[inc & who & (d.rcept_dt >= "2015-06-01")]


def doc_text(rcept_no: str) -> str:
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/document.xml", params={"crtfc_key": get_secret("DART_API_KEY"), "rcept_no": rcept_no}, timeout=60)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                return " ".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist())
        except (requests.RequestException, zipfile.BadZipFile):
            time.sleep(2 * (attempt + 1))
    return ""


def collect_docs() -> None:
    path = dart_dir() / "insider_reason.csv"
    done = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["rcept_no"])
    todo = candidates()
    todo = todo[~todo.rcept_no.isin(done.rcept_no)]
    print("todo", len(todo), flush=True)
    rows = []
    for i, no in enumerate(todo.rcept_no.unique()):
        time.sleep(MIN_INTERVAL)
        t = re.sub(r"<[^>]+>", " ", doc_text(no))
        t = re.sub(r"\s+", " ", t)
        rows.append({"rcept_no": no, "ok": bool(t), "market_buy": "장내매수" in t,
                     "other_inc": bool(re.search(r"증여\(\+\)|수증|상속|유상신주|무상신주|신주인수|전환권|스톡옵션|주식매수선택권|합병", t))})
        if i % 200 == 199:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(path, index=False, encoding="utf-8")
            rows = []
            print(i + 1, flush=True)
    pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
    print("done")


def collect_dividend() -> None:
    rows = []
    for i, (code, corp) in enumerate(mapping().items()):
        for y in DIV_YEARS:
            for x in get("alotMatter", corp_code=corp, bsns_year=str(y), reprt_code="11011").get("list", []):
                if x.get("se") == "현금배당수익률(%)" and x.get("stock_knd") == "보통주":
                    for k, off in (("thstrm", 0), ("frmtrm", 1), ("lwfr", 2)):
                        v = num(x.get(k))
                        if v is not None:
                            rows.append({"stock_code": code, "year": y - off, "yield": v, "src": y})
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    d = pd.DataFrame(rows).sort_values("src").drop_duplicates(["stock_code", "year"], keep="last")
    d.drop(columns="src").to_csv(dart_dir() / "dividend.csv", index=False, encoding="utf-8")
    print("done", len(d))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--docs", action="store_true")
    ap.add_argument("--dividend", action="store_true")
    a = ap.parse_args()
    if a.list:
        collect_list()
    if a.dividend:
        collect_dividend()
    if a.docs:
        collect_docs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
