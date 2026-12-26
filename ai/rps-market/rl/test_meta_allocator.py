from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from train_meta_allocator import (
    SoftmaxPolicy,
    sleeve_returns,
    state_features,
)


class MetaAllocatorTest(unittest.TestCase):
    def test_state_features_use_prior_month_only(self) -> None:
        index = pd.period_range("2020-01", periods=10, freq="M")
        sleeves = pd.DataFrame(
            {"commodity": [0.01] * 10, "stock": [0.02] * 10}, index=index
        )
        features = state_features(sleeves)
        # At t, mom_spread_1 uses month t-1: 0.02 - 0.01 = 0.01.
        self.assertAlmostEqual(float(features.loc[index[8], "mom_spread_1"]), 0.01)
        self.assertTrue(features.iloc[0].isna().all())

    def test_softmax_policy_sums_to_one(self) -> None:
        model = SoftmaxPolicy(5, n_assets=2)
        weights = model(torch.zeros(4, 5))
        self.assertEqual(tuple(weights.shape), (4, 2))
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(4)))

    def test_sleeve_returns_charge_turnover(self) -> None:
        index = pd.period_range("2020-01", periods=3, freq="M")
        sleeves = pd.DataFrame(
            {"commodity": [0.0, 0.0, 0.0], "stock": [0.0, 0.0, 0.0]}, index=index
        )
        weights = pd.DataFrame(
            {
                "stock": [1.0, 1.0, 0.0],
                "commodity": [0.0, 0.0, 1.0],
                "cash": [0.0, 0.0, 0.0],
            },
            index=index,
        )
        returns = sleeve_returns(weights, sleeves, cost_bps=10.0)
        self.assertAlmostEqual(float(returns.iloc[0]), 0.0)
        self.assertAlmostEqual(float(returns.iloc[1]), 0.0)
        self.assertAlmostEqual(float(returns.iloc[2]), -0.002)


if __name__ == "__main__":
    unittest.main()
