from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from systematic_strategy import (
    breakout_signal,
    portfolio_backtest,
    portfolio_backtest_next_open,
    risk_parity_trend_positions,
    risk_parity_weights,
    trend_ensemble_signal,
)


class SystematicStrategyTest(unittest.TestCase):
    def _prices(self) -> pd.DataFrame:
        index = pd.date_range("2005-01-01", periods=90, freq="MS")
        rng = np.random.default_rng(7)
        data = {}
        for name, drift, vol in (
            ("COPPER", 0.006, 0.04),
            ("CORN", 0.003, 0.05),
            ("GOLD", 0.004, 0.03),
        ):
            returns = drift + rng.normal(0.0, vol, len(index))
            data[name] = 100.0 * (1.0 + pd.Series(returns, index=index)).cumprod()
        return pd.DataFrame(data)

    def test_breakout_uses_prior_high_and_not_current_bar(self) -> None:
        index = pd.date_range("2020-01-01", periods=6, freq="MS")
        close = pd.DataFrame({"A": [100.0, 101.0, 102.0, 103.0, 99.0, 104.0]}, index=index)
        signal = breakout_signal(close, (3,))["A"]
        self.assertEqual(signal.iloc[4], 0.0)  # 99 < prior 3-month high 102
        self.assertEqual(signal.iloc[5], 1.0)  # 104 > prior high 103

    def test_signal_and_risk_parity_weights(self) -> None:
        close = self._prices()
        signal = trend_ensemble_signal(close)
        self.assertTrue((signal.abs() <= 1.0).all().all())
        weights = risk_parity_weights(close.pct_change())
        active = weights.sum(axis=1) > 0
        self.assertTrue(np.allclose(weights.loc[active].sum(axis=1), 1.0))
        self.assertTrue((weights >= 0.0).all().all())

    def test_positions_are_point_in_time_and_gross_capped(self) -> None:
        close = self._prices()
        positions = risk_parity_trend_positions(
            close,
            lookbacks=(3, 6),
            target_vol=0.10,
            vol_window=6,
            cov_window=12,
            max_gross=1.5,
        )
        changed = close.copy()
        changed.iloc[70:] *= 2.5
        after = risk_parity_trend_positions(
            changed,
            lookbacks=(3, 6),
            target_vol=0.10,
            vol_window=6,
            cov_window=12,
            max_gross=1.5,
        )
        pd.testing.assert_frame_equal(
            positions.iloc[:70], after.iloc[:70]
        )
        active = positions.iloc[20:]
        gross = active.abs().sum(axis=1)
        self.assertTrue((gross <= 1.5 + 1e-9).all())
        self.assertTrue(gross.max() > 0.0)

    def test_portfolio_backtest_costs_and_lag(self) -> None:
        index = pd.date_range("2020-01-01", periods=3, freq="MS")
        close = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=index)
        positions = pd.DataFrame({"A": [0.0, 1.0, 1.0]}, index=index)
        net, held, turnover = portfolio_backtest(close, positions, cost_bps=100.0)
        self.assertEqual(held["A"].tolist(), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(net.iloc[0], 0.0)
        self.assertAlmostEqual(net.iloc[2], 0.10 - 0.01)
        self.assertAlmostEqual(turnover.iloc[2], 1.0)

    def test_next_open_execution_lag_and_cost(self) -> None:
        index = pd.date_range("2020-01-01", periods=5, freq="MS")
        adjusted_open = pd.DataFrame(
            {"A": [100.0, 110.0, 121.0, 133.1, 146.41]}, index=index
        )
        positions = pd.DataFrame(
            {"A": [0.0, 1.0, 1.0, 0.0, 0.0]}, index=index
        )
        net, _, turnover = portfolio_backtest_next_open(
            adjusted_open, positions, cost_bps=100.0
        )
        self.assertAlmostEqual(net.iloc[0], 0.0)
        # Position at t=1 is filled at open t=2 and earns open t=2 -> open t=3.
        self.assertAlmostEqual(net.iloc[1], 0.10 - 0.01)
        self.assertAlmostEqual(net.iloc[2], 0.10)
        self.assertTrue(pd.isna(net.iloc[-1]))
        self.assertAlmostEqual(turnover.iloc[1], 1.0)
        self.assertAlmostEqual(turnover.iloc[3], 1.0)


if __name__ == "__main__":
    unittest.main()
