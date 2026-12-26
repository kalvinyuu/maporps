from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from paper_pit_blend import inverse_vol_sleeve_weights, stock_target_weights


class PaperPitBlendTest(unittest.TestCase):
    def test_inverse_vol_uses_only_prior_months(self) -> None:
        index = pd.period_range("2020-01", periods=12, freq="M")
        rng = np.random.default_rng(5)
        sleeves = pd.DataFrame(
            rng.normal(0.005, 0.02, size=(12, 2)),
            index=index,
            columns=["commodity", "stocks"],
        )
        signal = index[-1]
        base = inverse_vol_sleeve_weights(sleeves, signal, window=6)
        changed = sleeves.copy()
        changed.loc[signal, "stocks"] *= 100.0
        after = inverse_vol_sleeve_weights(changed, signal, window=6)
        self.assertEqual(base, after)
        self.assertAlmostEqual(base[0] + base[1], 1.0)

    def test_inverse_vol_fallback_insufficient_history(self) -> None:
        index = pd.period_range("2020-01", periods=3, freq="M")
        sleeves = pd.DataFrame(
            {"commodity": [0.01, 0.02, 0.01], "stocks": [0.02, -0.01, 0.02]},
            index=index,
        )
        weights = inverse_vol_sleeve_weights(sleeves, index[-1], window=6)
        self.assertEqual(weights[:2], (0.5, 0.5))

    def test_stock_targets_only_select_members(self) -> None:
        index = pd.period_range("2020-01", periods=18, freq="M")
        assets = [f"S{i}" for i in range(15)]
        # S0 has highest momentum but is NOT a member.
        growth = np.ones((18, len(assets)))
        growth[:, 0] = np.linspace(1, 5, 18)
        growth[:, 1:] = 1.0 + 0.01 * np.arange(18)[:, None] * (
            np.arange(1, len(assets)) / 20.0
        )[None, :]
        adj = pd.DataFrame(
            100.0 * growth, index=index, columns=assets
        )
        members = pd.DataFrame(True, index=index, columns=assets)
        members.loc[index[-1], "S0"] = False
        picked = stock_target_weights(
            adj.loc[: index[-1]], members, index[-1], top_n=3, lookback=12
        )
        self.assertEqual(len(picked), 3)
        self.assertNotIn("S0", picked.index)
        self.assertAlmostEqual(float(picked.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
