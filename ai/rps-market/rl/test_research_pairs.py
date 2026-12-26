from __future__ import annotations

import unittest

import numpy as np

from research_pairs import pair_candidates
from research_pairs_v2 import SECTOR_OF, simulate
from research_smart_rebalance import EXPANDED_UNIVERSE


class PairsResearchTest(unittest.TestCase):
    def test_pair_candidates_finds_cointegrated_spread(self) -> None:
        rng = np.random.default_rng(3)
        n = 120
        b = np.cumsum(rng.normal(0.0, 0.01, n))
        spread = np.zeros(n)
        for index in range(1, n):
            spread[index] = 0.5 * spread[index - 1] + rng.normal(0.0, 0.005)
        a = 1.5 * b + spread
        logp = np.column_stack([a, b])
        rows = pair_candidates(logp, min_corr=0.5, min_phi=-1.0, max_phi=0.999)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertAlmostEqual(row["beta"], 1.5, delta=0.2)
        self.assertTrue(np.isfinite(row["z"]))
        self.assertGreater(row["half_life"], 0.0)

    def test_sector_map_covers_universe(self) -> None:
        self.assertEqual(set(SECTOR_OF), set(EXPANDED_UNIVERSE))

    def test_simulate_direction_sign(self) -> None:
        # z > 0: A rich vs B. Reversion (+1) shorts A / longs B; momentum (-1) opposite.
        candidates = {1: [{"i": 0, "j": 1, "beta": 1.0, "z": 2.0, "half_life": 5.0, "corr": 0.9}]}
        open_returns = np.array([[0.0, 0.0], [0.0, 0.0], [0.05, -0.05]])
        rev, _, _ = simulate(
            ["A", "B"], open_returns, candidates, [1], [3],
            top_k=1, entry_z=2.0, same_sector=False, direction=1.0,
            cost_bps=0.0, max_half_life=60.0, min_corr=0.5,
        )
        mom, _, _ = simulate(
            ["A", "B"], open_returns, candidates, [1], [3],
            top_k=1, entry_z=2.0, same_sector=False, direction=-1.0,
            cost_bps=0.0, max_half_life=60.0, min_corr=0.5,
        )
        self.assertAlmostEqual(float(rev.iloc[2]), -0.05)
        self.assertAlmostEqual(float(mom.iloc[2]), 0.05)


if __name__ == "__main__":
    unittest.main()
