from __future__ import annotations

import unittest

import pandas as pd

from paper_rebalance import (
    mark_to_market,
    month_start,
    next_month,
    process_pending,
)


class PaperRebalanceTest(unittest.TestCase):
    def test_month_helpers(self) -> None:
        date = pd.Timestamp("2026-12-23")
        self.assertEqual(month_start(date), pd.Timestamp("2026-12-01"))
        self.assertEqual(next_month(pd.Timestamp("2026-11-02")), pd.Timestamp("2026-12-01"))

    def test_pending_fill_realizes_previous_book_and_cost(self) -> None:
        index = pd.date_range("2026-01-01", periods=3, freq="MS")
        close = pd.DataFrame(
            {"A": [100.0, 110.0, 121.0], "B": [100.0, 100.0, 100.0]},
            index=index,
        )
        open_df = pd.DataFrame(
            {"A": [100.0, 100.0, 110.0], "B": [100.0, 100.0, 100.0]},
            index=index,
        )
        ledger = {
            "positions": {"A": 1.0},
            "equity": 1.0,
            "last_fill_open": "2026-02-01",
            "pending": {
                "signal_month": "2026-02-01",
                "execution_month": "2026-03-01",
                "target_weights": {"B": 0.5},
            },
            "fills": [],
        }
        process_pending(ledger, close, open_df, cost_bps=100.0)
        # A moved 100 -> 110 open-to-open (+10%), then turnover 1.5 costs 150 bps.
        self.assertAlmostEqual(ledger["equity"], 1.10 * (1.0 - 0.015))
        self.assertEqual(ledger["positions"], {"B": 0.5})
        self.assertIsNone(ledger["pending"])
        self.assertAlmostEqual(ledger["fills"][-1]["turnover"], 1.5)
        nav = mark_to_market(ledger, close, open_df, pd.Timestamp("2026-03-23"))
        self.assertGreater(nav, 0.0)

    def test_no_fill_until_execution_open_exists(self) -> None:
        index = pd.date_range("2026-01-01", periods=2, freq="MS")
        close = pd.DataFrame({"A": [100.0, 100.0]}, index=index)
        open_df = close.copy()
        ledger = {
            "positions": {},
            "equity": 1.0,
            "last_fill_open": None,
            "pending": {
                "signal_month": "2026-02-01",
                "execution_month": "2026-03-01",
                "target_weights": {"A": 0.5},
            },
            "fills": [],
        }
        process_pending(ledger, close, open_df, cost_bps=25.0)
        self.assertIsNotNone(ledger["pending"])
        self.assertEqual(ledger["fills"], [])


if __name__ == "__main__":
    unittest.main()
