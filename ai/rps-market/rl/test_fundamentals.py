from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from research_fundamentals import indicators, select_top
from research_smart_rebalance import equal_weight, top_n_signal
from sec_fundamentals import _annual_entries, _nearest_split


class FundamentalsResearchTest(unittest.TestCase):
    def test_split_mapping(self) -> None:
        self.assertEqual(_nearest_split(4.0), 4.0)
        self.assertEqual(_nearest_split(10.1), 10.0)
        self.assertEqual(_nearest_split(1.1), 1.0)

    def test_annual_entries_uses_share_unit_with_annual_rows(self) -> None:
        facts = {
            "facts": {
                "us-gaap": {
                    "EarningsPerShareDiluted": {
                        "units": {
                            "pure": [
                                {
                                    "start": "2008-01-01",
                                    "end": "2008-06-30",
                                    "val": 1.0,
                                    "form": "10-Q",
                                    "filed": "2009-01-01",
                                    "accn": "a",
                                }
                            ],
                            "USD/shares": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 3.04,
                                    "form": "10-K",
                                    "filed": "2026-02-20",
                                    "accn": "b",
                                }
                            ],
                        }
                    }
                }
            }
        }
        entries = _annual_entries(facts, ("EarningsPerShareDiluted",))
        self.assertEqual(len(entries), 1)
        self.assertAlmostEqual(entries[0]["val"], 3.04)

    def test_pb_indicator_and_selection(self) -> None:
        index = pd.date_range("2000-01-01", periods=20, freq="MS")
        close = pd.DataFrame(
            {
                "A": np.linspace(100.0, 150.0, 20),
                "B": np.linspace(100.0, 90.0, 20),
                "C": np.linspace(100.0, 200.0, 20),
            },
            index=index,
        )
        ind = indicators(close)
        self.assertTrue(bool(ind["mom12>0"].loc[index[-1], "A"]))
        self.assertFalse(bool(ind["mom12>0"].loc[index[-1], "B"]))
        self.assertGreaterEqual(float(ind["mom12"].max().max()), 0.0)
        pe = pd.DataFrame(
            {"A": [10.0] * 20, "B": [5.0] * 20, "C": [20.0] * 20},
            index=index,
        )
        eligible = pd.DataFrame(
            {"A": True, "B": False, "C": True},
            index=index,
            columns=close.columns,
        )
        selected = select_top(pe, eligible, 1)
        self.assertTrue((selected["A"] == 1.0).all())
        self.assertTrue((selected["B"] == 0.0).all())

    def test_smart_rebalance_weights(self) -> None:
        weights = equal_weight(
            top_n_signal(
                pd.DataFrame(
                    {"A": [3.0, 1.0], "B": [2.0, 2.0], "C": [1.0, 3.0]},
                    index=pd.date_range("2020-01-01", periods=2, freq="MS"),
                ),
                2,
            )
        )
        self.assertAlmostEqual(float(weights.iloc[0].sum()), 1.0)
        self.assertEqual(float(weights.iloc[0]["C"]), 0.0)
        self.assertAlmostEqual(float(weights.iloc[1]["C"]), 0.5)


if __name__ == "__main__":
    unittest.main()
