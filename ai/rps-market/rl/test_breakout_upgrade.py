from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from research_breakout_upgrade import apply_trade_band, hysteresis_signal


class BreakoutUpgradeTest(unittest.TestCase):
    def test_hysteresis_enters_on_breakout_exits_below_ma_and_no_lookahead(self) -> None:
        index = pd.period_range("2020-01", periods=60, freq="M")
        prices = 100.0 * np.cumprod(np.full(60, 1.01))
        prices[45:] = prices[44] * np.linspace(0.99, 0.65, 15)
        close = pd.DataFrame({"A": prices}, index=index)
        signal = hysteresis_signal(close, entry_lookback=24, exit_ma=12)
        self.assertEqual(float(signal["A"].iloc[20]), 0.0)
        self.assertEqual(float(signal["A"].iloc[24]), 1.0)
        self.assertEqual(float(signal["A"].iloc[-1]), 0.0)

        changed = close.copy()
        changed.iloc[50:] *= 3.0
        after = hysteresis_signal(changed, entry_lookback=24, exit_ma=12)
        pd.testing.assert_frame_equal(signal.iloc[:50], after.iloc[:50])

    def test_trade_band_holds_small_moves(self) -> None:
        index = pd.period_range("2020-01", periods=3, freq="M")
        positions = pd.DataFrame(
            {"A": [0.10, 0.12, 0.30], "B": [0.0, 0.0, 0.01]}, index=index
        )
        banded = apply_trade_band(positions, 0.05)
        self.assertAlmostEqual(float(banded.iloc[0]["A"]), 0.10)
        self.assertAlmostEqual(float(banded.iloc[1]["A"]), 0.10)
        self.assertAlmostEqual(float(banded.iloc[2]["A"]), 0.30)
        self.assertEqual(float(banded.iloc[2]["B"]), 0.0)


if __name__ == "__main__":
    unittest.main()
