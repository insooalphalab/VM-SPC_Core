"""오늘의 주요 뉴스 — 텔레그램 리서치 채널 원문에서 규칙으로 뽑은 하루 요약(2026-10-09 사용자 요청, 요약 생성 없이 원문 문장 그대로).

방향 판단에는 쓰지 않는 참고 자료(뉴스 · 리포트는 이후 방향을 알려 주지 않았다 — 9.17 · 9.106 · 9.275).
  python reports/news_digest.py [--date 2026-10-08]   → results/reports/news_digest.json · news_digest.md
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_ROOT, _ROOT / "core", _ROOT / "reports", _ROOT / "scenario", _ROOT / "research"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from parse import load_raw
from v2_config import data_dir, results_dir

KST = timezone(timedelta(hours=9))
US_CH, KR_CH = "aicorporateanalysisdeepdive", "shmstory"
SECTIONS = {"핵심 요약": "미국 시황", "국장 영향": "국내 영향", "주요 지수 종합": "지수 · 금리 · 환율"}


def _day(m) -> str:
    return datetime.fromisoformat(m["date"]).astimezone(KST).strftime("%Y-%m-%d")


def us_brief(day: str) -> dict | None:
    """AI 리서치 딥다이브 모닝 시황: 제목 줄 + ► 섹션(핵심 요약 · 국장 영향 · 주요 지수)."""
    for m in sorted(load_raw(US_CH), key=lambda x: x["id"]):
        if _day(m) != day or "모닝 시황" not in m["text"][:40]:
            continue
        lines = [x.strip().strip("*").strip() for x in m["text"].splitlines()]
        head = next((x for x in lines[1:] if x and not x.startswith("─")), "")
        out, cur = {"headline": head, "link": f"https://t.me/{US_CH}/{m['id']}"}, None
        for x in lines:
            k = re.sub(r"^[►▶]\s*|^<|>$", "", x).strip()
            if x.startswith(("►", "▶", "<")) and k:
                cur = SECTIONS.get(k) or next((v for s, v in SECTIONS.items() if s.replace(" ", "") in k.replace(" ", "")), None)
                continue
            if x.startswith("─"):
                cur = None
                continue
            if cur and x:
                out.setdefault(cur, []).append(x)
        return out
    return None


def kr_brief(day: str) -> list[dict]:
    """shmstory: 그날 아침 시황 · 장중 · 마감 시황 — 제목 + 첫 몇 줄."""
    out = []
    for m in sorted(load_raw(KR_CH), key=lambda x: x["id"]):
        if _day(m) != day:
            continue
        lines = [x.strip() for x in m["text"].splitlines() if x.strip()]
        if not lines or not re.match(r"^(\d{1,2}월 \d{1,2}일 시황|마감 시황|지수 (하락|상승) 이유)", lines[0]):
            continue
        t = datetime.fromisoformat(m["date"]).astimezone(KST)
        body = [x for x in lines[1:] if not x.startswith(("◎", "http"))][:4]
        out.append({"time": t.strftime("%H:%M"), "title": lines[0], "lines": body, "link": f"https://t.me/{KR_CH}/{m['id']}"})
    return out


def names() -> dict:
    out = {}
    for f in ("kospi_code_master.txt", "kosdaq_code_master.txt"):
        p = _ROOT / "state" / f
        if p.exists():
            for ln in p.read_bytes().split(b"\n"):
                s = ln.decode("utf-8", "ignore")
                out[s[:9].strip()] = re.split(r"\s{2,}", s[21:61].strip())[0]
    r = pd.read_csv(data_dir() / "_reports" / "reports.csv", dtype={"code": str}, usecols=["code", "name"]).dropna()
    out.update(dict(zip(r.code, r.name)))
    return out


def stock_news(day: str, nm: dict, top: int = 5) -> list[dict]:
    """그날 기사가 가장 많이 붙은 종목(서로 다른 제목 수) + 대표 제목."""
    d = pd.read_csv(data_dir() / "_reports" / "news.csv", dtype=str)
    d = d[(d.date == day) & (d.kind == "뉴스")].drop_duplicates(["code", "title"])
    if d.empty:
        return []
    g = d.groupby("code").title.agg(["count", "first"]).sort_values("count", ascending=False).head(top)
    return [{"code": c, "name": nm.get(c, c), "n": int(r["count"]), "title": r["first"]} for c, r in g.iterrows()]


def report_moves(day: str) -> dict:
    """그날 증권사 리포트 목표가 상향 · 하향 종목(건수 순)."""
    r = pd.read_csv(data_dir() / "_reports" / "reports.csv", dtype={"code": str})
    r = r[r.date == day]
    out = {}
    for k, lab in (("up", "상향"), ("down", "하향")):
        g = r[r.dir == k].groupby(["code", "name"]).broker.nunique().sort_values(ascending=False)
        out[lab] = [{"code": c, "name": n, "n": int(v)} for (c, n), v in g.items()]
    out["신규 커버"] = [{"code": c, "name": n} for c, n in r[r.dir == "new"][["code", "name"]].drop_duplicates().itertuples(index=False)]
    return out


def my_news(day: str, nm: dict) -> list[dict]:
    """보유 · 관심 종목에 붙은 그날 기사."""
    try:
        from render_risk import target_codes
        mine = set(target_codes())
    except Exception:
        return []
    d = pd.read_csv(data_dir() / "_reports" / "news.csv", dtype=str)
    d = d[(d.date == day) & d.code.isin(mine)].drop_duplicates(["code", "title"])
    g = d.groupby("title", sort=False).code.apply(lambda s: " · ".join(nm.get(c, c) for c in s))
    return [{"names": n, "title": t} for t, n in g.items()]


def build(day: str | None = None) -> dict:
    day = day or datetime.now(KST).strftime("%Y-%m-%d")
    nm = names()
    dg = {"date": day, "us": us_brief(day), "kr": kr_brief(day), "stocks": stock_news(day, nm), "reports": report_moves(day), "mine": my_news(day, nm)}
    p = results_dir() / "reports"
    p.mkdir(parents=True, exist_ok=True)
    (p / "news_digest.json").write_text(json.dumps(dg, ensure_ascii=False, indent=1), encoding="utf-8")
    (p / "news_digest.md").write_text(to_md(dg), encoding="utf-8")
    return dg


def to_md(dg: dict) -> str:
    L = [f"# 오늘의 주요 뉴스 · {dg['date']}", "", "_원문 문장 그대로 · 방향 판단 아님_", ""]
    us = dg["us"]
    if us:
        L += [f"## 미국 시황 — {us['headline']}", ""]
        for sec in ("미국 시황", "국내 영향", "지수 · 금리 · 환율"):
            if us.get(sec):
                L += [f"**{sec}**", ""] + [f"- {x}" for x in us[sec]] + [""]
    for k in dg["kr"]:
        L += [f"## {k['time']} {k['title']}", ""] + [f"- {x}" for x in k["lines"]] + [""]
    if dg["stocks"]:
        L += ["## 기사가 많이 붙은 종목", ""] + [f"- {s['name']}({s['code']}) {s['n']}건 — {s['title']}" for s in dg["stocks"]] + [""]
    rp = dg["reports"]
    if any(rp.values()):
        L += ["## 증권사 리포트", ""]
        for lab in ("상향", "하향"):
            if rp[lab]:
                L.append(f"- 목표가 {lab} {len(rp[lab])}종목: " + " · ".join(f"{x['name']}" + (f" {x['n']}곳" if x["n"] > 1 else "") for x in rp[lab][:12]))
        if rp["신규 커버"]:
            L.append("- 신규 커버: " + " · ".join(x["name"] for x in rp["신규 커버"]))
        L.append("")
    if dg["mine"]:
        L += ["## 보유 · 관심 종목 기사", ""] + [f"- {x['names']}: {x['title']}" for x in dg["mine"]] + [""]
    return "\n".join(L)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    print(to_md(build(ap.parse_args().date)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
