from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from mappo_allocator_env import (
    FEATURE_NAMES,
    AllocatorFeatures,
    MappoAllocatorEnv,
    actions_to_weights,
)


class MappoAllocatorTest(unittest.TestCase):
    def test_features_no_lookahead_and_actions_normalized(self) -> None:
        rng = np.random.default_rng(4)
        index = pd.period_range("2020-01", periods=48, freq="M")
        data = pd.DataFrame(
            rng.normal(0.005, 0.03, size=(48, 3)),
            index=index,
            columns=["commodity", "stocks", "crypto"],
        )
        base = AllocatorFeatures(data)
        changed = data.copy()
        changed.iloc[24:] *= -4.0
        after = AllocatorFeatures(changed)
        np.testing.assert_allclose(base.base[:25], after.base[:25])
        self.assertEqual(base.obs(24, 0).shape, (len(FEATURE_NAMES),))
        high = actions_to_weights(np.array([10, 10, 10]))
        self.assertAlmostEqual(float(high.sum()), 1.0)
        self.assertLessEqual(float(high[2]), 0.10 + 1e-9)
        low = actions_to_weights(np.array([3, 0, 0]))
        np.testing.assert_allclose(low, [0.15, 0.0, 0.0])
        env = MappoAllocatorEnv(base, episode_length=5, start_index=20, end_index=25)
        obs = env.reset(start_index=20)
        self.assertEqual(obs.shape, (3, len(FEATURE_NAMES)))
        result = env.step(np.array([3, 3, 3]))
        self.assertAlmostEqual(result.weights.sum(), 0.45)
        self.assertGreaterEqual(result.turnover, 0.4499999)

    def test_regime_explanation_has_label(self) -> None:
        index = pd.period_range("2020-01", periods=30, freq="M")
        data = pd.DataFrame(
            0.01, index=index, columns=["commodity", "stocks", "crypto"]
        )
        features = AllocatorFeatures(data)
        info = features.explain(29, np.array([0.2, 0.2, 0.1]), np.array([0.0, 0.0, 0.0]))
        self.assertIn("regime", info)
        self.assertIn("reason", info)
        self.assertAlmostEqual(info["cash"], 0.5)


if __name__ == "__main__":
    unittest.main()
