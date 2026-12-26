from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from research_commodity_robustness import equal_weight_breakout_positions


class CommodityRobustnessTest(unittest.TestCase):
    def test_equal_weight_breakout_is_no_lookahead_and_bounded(self) -> None:
        rng = np.random.default_rng(5)
        index = pd.date_range("2015-01-01", periods=80, freq="MS")
        close = pd.DataFrame(
            100.0 * np.cumprod(1.0 + rng.normal(0.004, 0.03, size=(80, 4)), axis=0),
            index=index,
            columns=["A", "B", "C", "D"],
        )
        weights = equal_weight_breakout_positions(
            close, lookbacks=(24,), target_vol=0.20, cov_window=36, max_gross=2.0
        )
        changed = close.copy()
        changed.iloc[60:] *= 1.5
        changed_weights = equal_weight_breakout_positions(
            changed, lookbacks=(24,), target_vol=0.20, cov_window=36, max_gross=2.0
        )
        pd.testing.assert_frame_equal(weights.iloc[:60], changed_weights.iloc[:60])
        self.assertLessEqual(float(weights.abs().sum(axis=1).max()), 2.0 + 1e-9)
        self.assertGreater(float(weights.abs().sum().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
