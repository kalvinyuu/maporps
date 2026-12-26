from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from train_stock_momentum import FEATURES, Ranker, build_panels, teacher_selection
from market_panel import EXTRA_STOCKS, WIDER_STOCKS


class StockMomentumTrainerTest(unittest.TestCase):
    def test_panels_and_teacher_selection(self) -> None:
        index = pd.date_range("2020-01-01", periods=30, freq="MS")
        close = pd.DataFrame(
            {
                "A": np.linspace(100.0, 200.0, 30),
                "B": np.linspace(100.0, 150.0, 30),
                "C": np.linspace(100.0, 90.0, 30),
            },
            index=index,
        )
        panels = build_panels(close)
        self.assertEqual(set(panels), set(FEATURES))
        chosen = teacher_selection(panels["ret_12"].iloc[-1], 2)
        self.assertEqual(chosen, ["A", "B"])

    def test_ranker_shapes(self) -> None:
        model = Ranker(len(FEATURES), hidden=8)
        x = torch.zeros(5, len(FEATURES))
        self.assertEqual(tuple(model(x).shape), (5,))

    def test_wider_panel_has_unique_stocks(self) -> None:
        self.assertEqual(len(WIDER_STOCKS), 100)
        self.assertEqual(len(set(WIDER_STOCKS)), 100)
        self.assertEqual(len(EXTRA_STOCKS), 50)


if __name__ == "__main__":
    unittest.main()
