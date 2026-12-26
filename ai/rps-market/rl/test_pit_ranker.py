from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from train_stock_momentum import FEATURES, Ranker, build_panels
from train_stock_momentum_pit import make_pit_weights


class PitRankerTest(unittest.TestCase):
    def test_pit_weights_only_select_members(self) -> None:
        rng = np.random.default_rng(9)
        index = pd.period_range("2020-01", periods=24, freq="M")
        returns = rng.normal(0.005, 0.03, size=(24, 6))
        adj = pd.DataFrame(
            100.0 * np.cumprod(1.0 + returns, axis=0),
            index=index,
            columns=[f"S{i}" for i in range(6)],
        )
        panels = build_panels(adj)
        membership = pd.DataFrame(False, index=index, columns=adj.columns)
        membership.iloc[-1, [0, 2, 4]] = True
        torch.manual_seed(0)
        model = Ranker(len(FEATURES), hidden=4)
        weights = make_pit_weights(
            model,
            panels,
            [index[-1]],
            membership,
            np.zeros(len(FEATURES)),
            np.ones(len(FEATURES)),
            2,
        )
        row = weights.loc[index[-1]]
        nonzero = row[row > 0]
        self.assertEqual(len(nonzero), 2)
        self.assertAlmostEqual(float(nonzero.sum()), 1.0)
        self.assertTrue(set(nonzero.index).issubset({"S0", "S2", "S4"}))


if __name__ == "__main__":
    unittest.main()
