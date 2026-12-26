from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from research_multi_asset_trend import combine_sleeves, inverse_vol_weights


class MultiAssetTrendTest(unittest.TestCase):
    def test_allocation_uses_only_past_returns(self) -> None:
        rng = np.random.default_rng(3)
        index = pd.period_range("2020-01", periods=30, freq="M")
        data = pd.DataFrame(
            rng.normal(0.005, 0.04, size=(30, 3)),
            index=index,
            columns=["A", "B", "C"],
        )
        base = inverse_vol_weights(data, target_vol=None)
        changed = data.copy()
        changed.iloc[20:] *= -5.0
        after = inverse_vol_weights(changed, target_vol=None)
        pd.testing.assert_frame_equal(base.iloc[:20], after.iloc[:20])
        self.assertFalse(base.iloc[20:].equals(after.iloc[20:]))

    def test_combine_charges_allocation_turnover(self) -> None:
        index = pd.period_range("2020-01", periods=3, freq="M")
        sleeves = pd.DataFrame(
            {"A": [0.01, 0.02, 0.03], "B": [0.0, 0.0, 0.0]}, index=index
        )
        weights = pd.DataFrame(
            {"A": [0.5, 0.5, 1.0], "B": [0.5, 0.5, 0.0]}, index=index
        )
        net, held, turnover = combine_sleeves(sleeves, weights, cost_bps=100.0)
        self.assertAlmostEqual(float(turnover.iloc[0]), 1.0)
        self.assertAlmostEqual(float(net.iloc[0]), 0.005 - 0.01)
        self.assertAlmostEqual(float(turnover.iloc[2]), 1.0)
        self.assertAlmostEqual(float(net.iloc[2]), 0.03 - 0.01)
        self.assertEqual(float(held.iloc[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
