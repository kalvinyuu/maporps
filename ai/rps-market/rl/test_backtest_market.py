from __future__ import annotations

import math
import unittest

import pandas as pd

from backtest_market import (
    compute_positions,
    run_strategy,
    summarize,
)


class BacktestMarketTest(unittest.TestCase):
    def test_positions_use_only_past_data(self) -> None:
        index = pd.date_range("2020-01-01", periods=260, freq="D")
        close = pd.Series(
            100.0 + pd.Series(range(260), index=index) * 0.5
            + pd.Series(index=index, data=[math.sin(i / 7.0) * 5 for i in range(260)]),
            index=index,
        )
        base = compute_positions(close, 0.4, 1.0, 20, 100, 20, 20)
        changed = close.copy()
        changed.iloc[180:] *= 2.0
        after = compute_positions(changed, 0.4, 1.0, 20, 100, 20, 20)

        for name in base:
            pd.testing.assert_series_equal(
                base[name].iloc[:180], after[name].iloc[:180]
            )

        base_ret, _, _ = run_strategy(close, base["trend"], 10.0)
        changed_ret, _, _ = run_strategy(changed, after["trend"], 10.0)
        pd.testing.assert_series_equal(
            base_ret.iloc[:180], changed_ret.iloc[:180]
        )

    def test_position_is_lagged_and_turnover_pays_cost(self) -> None:
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        close = pd.Series([100.0, 110.0, 121.0], index=index)
        position = pd.Series([1.0, 1.0, 1.0], index=index)
        net, held, turnover = run_strategy(close, position, 100.0)

        # Day 0: no prior position, day 1: enter and pay 1% cost, day 2: hold.
        self.assertEqual(held.tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(turnover.tolist(), [0.0, 1.0, 0.0])
        self.assertAlmostEqual(net.iloc[0], 0.0)
        self.assertAlmostEqual(net.iloc[1], 0.10 - 0.01)
        self.assertAlmostEqual(net.iloc[2], 0.10)

    def test_summary_metrics(self) -> None:
        index = pd.date_range("2020-01-01", periods=4, freq="D")
        returns = pd.Series([0.10, -0.50, 0.20, 0.0], index=index)
        summary = summarize(returns)
        equity = pd.Series([1.0, 1.1, 0.55, 0.66, 0.66])
        self.assertAlmostEqual(
            summary["max_drawdown"], float((equity / equity.cummax() - 1.0).min())
        )
        self.assertAlmostEqual(summary["win_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
