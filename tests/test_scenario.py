"""보유 · 후보 규칙 시험 — 만든 일봉으로만(데이터 · 네트워크 · 비밀 없이).  python -X utf8 -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in ("core", "vm_predict", "vm_spc", "stock_track", "dart_events", "reports", "scenario"):
    sys.path.insert(0, str(ROOT / p))

import finders  # noqa: E402
import render_risk as rr  # noqa: E402
import risk_judge as rj  # noqa: E402


def frame(close, high=None, low=None, opn=None) -> pd.DataFrame:
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c if opn is None else opn, "high": c + 1 if high is None else high, "low": c - 1 if low is None else low,
                         "close": c, "volume": np.full(len(c), 1000.0)}, index=pd.bdate_range("2026-01-05", periods=len(c)))


class Regime(unittest.TestCase):
    def test_three_states(self):
        up, down = np.linspace(100, 200, 200), np.linspace(200, 100, 200)
        self.assertEqual(rj.market_state(frame(up))["state"], "상승장")
        self.assertEqual(rj.market_state(frame(down))["state"], "하락장")
        self.assertEqual(rj.market_state(frame(np.r_[up, up[-1] * .8]))["state"], "횡보·전환")   # 60일선은 오르는데 종가는 아래
        self.assertIsNone(rj.market_state(frame(up[:80])))


class FirstExit(unittest.TestCase):
    idx = pd.bdate_range("2026-01-05", periods=30)

    def run_(self, stop, target, limit=20, n=30):
        a, b = np.zeros(n - 5, bool), np.zeros(n - 5, bool)
        a[stop], b[target] = True, True
        return rj._first_exit(self.idx[:n], 5, [("손절선 닿음", a), ("목표 도달", b)], limit)

    def test_earliest_event_wins(self):
        self.assertEqual(self.run_([3], [7])["event"], "손절선 닿음")
        x = self.run_([9], [4])
        self.assertEqual((x["event"], x["date"], x["ago"]), ("목표 도달", self.idx[9], 20))

    def test_same_day_is_stop(self):
        self.assertEqual(self.run_([4], [4])["event"], "손절선 닿음")

    def test_limit_and_open(self):
        self.assertEqual(self.run_([], [])["event"], "20일 기한")
        self.assertEqual(self.run_([22], [])["event"], "20일 기한")        # 기한 뒤의 손절은 이미 끝난 거래
        self.assertEqual(self.run_([], [], n=20)["act"], "보유")


class Setup(unittest.TestCase):
    def bars(self, after):
        base = 100 + np.tile([0, 1, 2, 1, 0, -1, -2, -1], 13)[:100].astype(float)
        return frame(np.r_[base, after])

    def test_breakout_track(self):
        b = self.bars([110, 112, 113, 114])                      # 100번째 날 첫 돌파 → 다음 날 매수
        self.assertIsNotNone(finders.breakout_first(b.iloc[:101], {}))
        t = rj.setup_track(b, b.index[101])
        self.assertEqual((t["kind"], t["act"], t["sig"]), ("돌파", "보유", b.index[100]))
        t = rj.setup_track(self.bars([110, 112, 90, 130]), b.index[101])
        self.assertEqual((t["event"], t["date"]), ("손절선 닿음", b.index[102]))       # 뒤에 다시 올라도 첫 손절이 끝

    def test_failure_track(self):
        b = self.bars([94, 99, 99, 104])                         # 하단 이탈 → 다음 날 복귀 → 매수 → 목표
        t = rj.setup_track(b, b.index[102])
        self.assertEqual((t["kind"], t["event"]), ("가짜 이탈", "목표 도달"))
        self.assertLess(t["stop"], t["target"])

    def test_no_setup(self):
        b = self.bars([100, 101, 100, 101])
        self.assertIsNone(rj.setup_track(b, b.index[102]))
        self.assertIsNone(rj.setup_track(b, None))
        self.assertIsNone(finders.breakout_first(b, {}))


class StrongInDowntrend(unittest.TestCase):
    def test_reference_only_and_silent_when_pbr_high(self):
        """9.363 — 하락장 강한 종목은 약함 참고, PBR 5년 상위 20%면 판단을 내지 않는다. 횡보장 PBR 상단 표시는 그대로."""
        b, tr = frame(np.linspace(200, 100, 200)), {"trend": 0.9, "ma60": 0.9}
        def view(state, pbr):
            with patch.dict(rj.MARKET, {"state": {"state": state, "days": 5}}), patch.object(rj, "xs_pct", return_value=tr), \
                 patch.object(rj, "trend_components", return_value={}), patch.object(rj, "pbr_band", return_value=pbr), patch.object(rj, "absorption", return_value=None):
                return rj.holding_view("000000", b, {})
        head, lines, grade, d = view("하락장", 0.5)
        self.assertEqual((d["trend_verdict"], grade), ("하락장 강한 종목", "약함"))
        self.assertTrue(any("조금 뒤처지는 경향" in x[1] for x in lines))
        self.assertNotIn("이익 실현", head)
        self.assertEqual(view("하락장", None)[3]["trend_verdict"], "하락장 강한 종목")
        self.assertEqual(view("하락장", 0.9)[3]["trend_verdict"], "판단 없음")
        self.assertEqual(view("횡보·전환", 0.9)[3]["trend_verdict"], "되돌림 주의 · PBR 상단")


class Names(unittest.TestCase):
    def test_reexports(self):
        """research · reports · track_stock_combo가 render_risk.이름으로 쓰는 것."""
        for n in ("load_stock", "HOLD_RULE", "trend_components", "xs_pct", "target_codes", "build"):
            self.assertTrue(hasattr(rr, n), n)
        self.assertIs(rr.MARKET, rj.MARKET)                       # 장세는 한 벌을 같이 본다
        self.assertEqual(set(finders.PLAYBOOK), {"상승장", "횡보·전환", "하락장"})


if __name__ == "__main__":
    unittest.main()
