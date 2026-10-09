"""검증용 종목(약 790)마다 섹터 판단 기준을 하나씩 붙인다 — "ETF 기준" 또는 "섹터 기준".

  ETF 기준: 국내 섹터·테마 ETF(시장 전체 · 배당 · 스타일 · 해외 · 채권 제외)의 구성종목에 들어 있으면, 그중 총액(AUM)이 가장 큰 ETF.
  섹터 기준: 어느 ETF에도 없으면 거래소 업종(코스피 · 코스닥 업종 분류). 업종 지수는 같은 업종 검증용 종목의 같은 비중 평균으로 만든다.

  python scenario/sector_map.py              # 구성종목 캐시(7일) 재사용
  python scenario/sector_map.py --refresh    # ETF 구성종목 다시 받기(KIS)
  python scenario/sector_map.py --bars       # 매핑된 ETF 일봉: 없으면 2005년부터, 있으면 최근 20일 덧붙임 → data/_long_history/
  → state/sector_map.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "vm_predict", _ROOT / "pair_spc", _ROOT / "stock_track", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import re
import sys
import time

import pandas as pd

from v2_config import state_dir

MAP_PATH = state_dir() / "sector_map.json"
HOLD_PATH = state_dir() / "etf_holdings.json"
MIN_W = 2.0          # 구성 비중 2% 미만이면 그 ETF 종목으로 보지 않는다(큰 테마 ETF에 조금 들어간 대형주가 엉뚱한 ETF로 붙는 것 방지)
MIN_HOLD = 5         # 국내 구성종목이 5개 미만인 ETF는 섹터로 보지 않음
# 섹터 · 테마가 아닌 ETF(지수 라벨 기준)
NOT_SECTOR = re.compile(
    r"배당|밸류|ESG|사회책임|그룹|TOP ?10 지수|TOP10 동일가중|TOP 5|Top 10 지수|코스닥TOP10|혼합|^종합$|KOSPI|KRX ?300|KRX100|KTOP|동일가중|초대형 제외"
    r"|^대형주$|^중형주$|중소형|^우선주$|모멘텀|성장 지수|멀티팩터|최소변동|로우볼|저변동|블루칩|우량|수출주|주도업종|내수주|퀄리티|가치|RAFI|TRF|경기방어"
    r"|동학개미|Multi-Asset|고정테크|Google|국고채|통안|채권|금현물|리츠|MSCI|S&P|NASDAQ|Solactive|STOXX|Stoxx|BNY|Hang|PHLX|NYSE|Indxx|FactSet|MVIS|Dow", re.I)
NOT_DOMESTIC = re.compile(r"미국|차이나|중국|글로벌|일본|인도|베트남|유럽|라틴|대만|그룹")

IDX_URL = "https://new.real.download.dws.co.kr/common/master/idxcode.mst.zip"


def _idx_names() -> dict:
    """KIS 업종 코드 마스터(7일마다 새로 받음) — {"0008": "화학", "11028": "전기·전자", ...}."""
    p = state_dir() / "idxcode_master.txt"
    if not p.exists() or time.time() - p.stat().st_mtime > 7 * 86400:
        import io
        import zipfile
        import requests
        r = requests.get(IDX_URL, timeout=60)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        p.write_text(z.read(z.namelist()[0]).decode("cp949"), encoding="utf-8")
    return {ln[:5]: ln[5:].strip() for ln in p.read_text(encoding="utf-8").splitlines() if len(ln) > 5}


def industry_name(key: str, names: dict) -> str:
    """종목 마스터 업종 키(kospi:0008 · kosdaq:1028) → "코스피 화학" · "코스닥 전기·전자". 분류 없으면 "기타"."""
    m, c = key.split(":")
    nm = names.get(("0" if m == "kospi" else "1") + c) if c.strip("0") else None
    return ("코스피 " if m == "kospi" else "코스닥 ") + (nm or "기타")


def sector_etfs() -> pd.DataFrame:
    from v2_etf_scanner import SECTOR_BLACKLIST_DEFAULT, filter_candidates
    meta = pd.read_json(state_dir() / "etf_meta_cache.json", orient="records", dtype={"code": str})
    f = filter_candidates(meta, SECTOR_BLACKLIST_DEFAULT).dropna(subset=["aum"])
    return f[~f.sector.str.contains(NOT_SECTOR) & ~f.name.str.contains(NOT_DOMESTIC)].sort_values("aum", ascending=False)


def holdings(etfs: pd.DataFrame, refresh: bool) -> dict:
    old = json.loads(HOLD_PATH.read_text(encoding="utf-8")) if HOLD_PATH.exists() else {}
    fresh = HOLD_PATH.exists() and time.time() - HOLD_PATH.stat().st_mtime < 7 * 86400
    todo = [e for e in etfs.itertuples() if refresh or not fresh or e.code not in old]
    if not todo:
        return old
    from kis_client import RateLimitedCaller
    from v2_etf_scanner import fetch_top_holdings
    caller, out = RateLimitedCaller(), ({} if refresh else dict(old))
    for e in todo:
        for k in range(3):                               # KIS가 가끔 500을 낸다 — 잠깐 쉬고 다시
            try:
                out[e.code] = {h["code"]: h["w"] for h in fetch_top_holdings(caller, e.code, 500)}
                break
            except Exception as ex:
                if k == 2:                               # 그래도 실패하면 지난 캐시 값 유지(없으면 빠짐)
                    print(f"{e.name}({e.code}) 구성종목 실패: {ex}")
                    if e.code in old:
                        out[e.code] = old[e.code]
                time.sleep(3 * (k + 1))
    HOLD_PATH.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def build(refresh: bool = False) -> dict:
    from universe_all import validation_codes
    from validate_industry_action import sectors
    etfs = sector_etfs()
    hold = holdings(etfs, refresh)
    etfs = etfs[etfs.code.map(lambda c: len(hold.get(c, {})) >= MIN_HOLD)]
    ind = sectors()
    names = _idx_names()
    out = {}
    for code in validation_codes():
        cand = etfs[etfs.code.map(lambda c: (hold.get(c, {}).get(code) or 0) >= MIN_W)]
        if len(cand):
            e = cand.iloc[0]                                    # 총액 큰 순으로 정렬돼 있음
            out[code] = {"basis": "ETF", "key": e.code, "label": e["name"], "aum": float(e.aum), "w": hold[e.code][code], "n_etf": len(cand)}
        elif code in ind:
            out[code] = {"basis": "섹터", "key": ind[code], "label": industry_name(ind[code], names)}
    MAP_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    return out


def update_etf_bars(m: dict | None = None) -> list[str]:
    """매핑에 쓰인 ETF 일봉을 data/_long_history/ 에 채운다. 실패한 코드 목록을 돌려준다."""
    from datetime import date, timedelta
    from kis_client import RateLimitedCaller, fetch_daily_bars
    from v2_config import LONG_HISTORY, last_complete_day
    from v2_datastore import bars_path, save_bars
    m = m or load()
    caller, today, failed = RateLimitedCaller(), last_complete_day(), []
    for code in sorted({v["key"] for v in m.values() if v["basis"] == "ETF"}):
        new = not bars_path(LONG_HISTORY, code).exists()
        try:
            rows = fetch_daily_bars(caller, code, date(2005, 1, 1) if new else today - timedelta(days=30), today)
            if rows:
                save_bars(LONG_HISTORY, code, rows, merge=not new)
            else:
                failed.append(code)
        except Exception as ex:
            print(f"{code} 일봉 실패: {ex}")
            failed.append(code)
    return failed


def load() -> dict:
    return json.loads(MAP_PATH.read_text(encoding="utf-8")) if MAP_PATH.exists() else {}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--bars" in sys.argv:
        print("일봉 실패", update_etf_bars())
        sys.exit(0)
    m = build("--refresh" in sys.argv)
    s = pd.DataFrame(m).T
    print("종목", len(s), s.basis.value_counts().to_dict())
    print("ETF 기준 — ETF별 종목 수"); print(s[s.basis == "ETF"].label.value_counts().to_string())
    print("섹터 기준 — 업종별 종목 수"); print(s[s.basis == "섹터"].label.value_counts().to_string())
