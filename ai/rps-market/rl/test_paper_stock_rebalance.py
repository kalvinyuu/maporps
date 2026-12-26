from __future__ import annotations

import unittest

import pandas as pd

from paper_stock_rebalance import target_weights


class PaperStockRebalanceTest(unittest.TestCase):
    def test_target_weights_pick_top_momentum_equal_weight(self) -> None:
        index = pd.date_range("2020-01-01", periods=14, freq="MS")
        data = {
            "A": [100.0] * 13 + [200.0],  # +100%
            "B": [100.0] * 13 + [150.0],  # +50%
            "C": [100.0] * 13 + [90.0],   # -10%
        }
        close = pd.DataFrame(data, index=index)
        weights = target_weights(close, top_n=2, lookback=12)
        self.assertEqual(list(weights.index), ["A", "B"])
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertAlmostEqual(float(weights["A"]), 0.5)


if __name__ == "__main__":
    unittest.main()
