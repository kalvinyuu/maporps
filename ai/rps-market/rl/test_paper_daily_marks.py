from __future__ import annotations

import unittest

import pandas as pd

from paper_daily_marks import mark_daily, reconcile_ledger


def _ledger() -> dict:
    return {
        "strategy": "stock_momentum",
        "equity": 0.9975,
        "last_fill_open": "2026-12-01",
        "positions": {"AAA": 0.5, "BBB": 0.5},
        "fills": [
            {
                "targets": {"AAA": 0.5, "BBB": 0.5},
                "turnover": 1.0,
                "cost_bps": 25.0,
                "realized_return": 0.0,
                "equity_after_cost": 0.9975,
            }
        ],
    }


class PaperDailyMarksTest(unittest.TestCase):
    def test_reconcile_ledger_valid(self) -> None:
        self.assertEqual(reconcile_ledger(_ledger()), [])

    def test_reconcile_ledger_detects_bad_cost(self) -> None:
        ledger = _ledger()
        ledger["fills"][0]["equity_after_cost"] = 0.9974
        self.assertTrue(reconcile_ledger(ledger))

    def test_mark_daily_uses_fill_open_and_benchmark(self) -> None:
        dates = pd.to_datetime(["2026-12-01", "2026-12-02"])
        aaa = pd.DataFrame(
            {"open": [100.0, 105.0], "adj_close": [110.0, 121.0]},
            index=dates,
        )
        bbb = pd.DataFrame(
            {"open": [50.0, 50.0], "adj_close": [50.0, 55.0]},
            index=dates,
        )
        benchmark = pd.DataFrame(
            {"open": [100.0, 100.0], "adj_close": [100.0, 102.0]},
            index=dates,
        )
        marks = mark_daily(
            _ledger(),
            {"AAA": aaa, "BBB": bbb},
            benchmark,
            pd.Timestamp("2026-12-02"),
        )
        self.assertEqual(len(marks), 2)
        expected = 0.9975 * (1.0 + 0.5 * (121.0 / 100.0 - 1.0) + 0.5 * (55.0 / 50.0 - 1.0))
        self.assertAlmostEqual(float(marks["nav"].iloc[-1]), expected, places=6)
        self.assertAlmostEqual(float(marks["benchmark_nav"].iloc[-1]), 1.02, places=6)


if __name__ == "__main__":
    unittest.main()
