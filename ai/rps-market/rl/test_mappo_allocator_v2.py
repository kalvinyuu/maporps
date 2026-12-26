from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from mappo_allocator_env import AllocatorFeatures
from mappo_allocator_v2_env import MappoAllocatorV2Env, project_weights
from train_mappo_allocator_v2 import V2ActorCritic


class MappoV2Test(unittest.TestCase):
    def test_projection_crypto_cap_and_gross(self) -> None:
        out = project_weights(np.array([0.8, 0.8, 0.8]))
        self.assertLessEqual(float(out[2]), 0.10 + 1e-9)
        self.assertLessEqual(float(out.sum()), 1.0 + 1e-9)
        self.assertAlmostEqual(float(out.sum()), 1.0)
        clipped = project_weights(np.array([0.02, 0.02, 0.5]))
        self.assertLessEqual(float(clipped[2]), 0.10 + 1e-9)
        self.assertGreaterEqual(float(clipped.min()), 0.0)

    def test_env_rollout_shapes_and_diff_reward(self) -> None:
        rng = np.random.default_rng(2)
        index = pd.period_range("2018-01", periods=48, freq="M")
        sleeves = pd.DataFrame(
            rng.normal(0.004, 0.03, size=(48, 3)),
            index=index,
            columns=["commodity", "stocks", "crypto"],
        )
        features = AllocatorFeatures(sleeves)
        teacher = np.tile(np.array([0.3, 0.2, 0.1]), (48, 1))
        env = MappoAllocatorV2Env(
            features, teacher, episode_length=5, window=4, start_index=20, end_index=30
        )
        obs = env.reset(20)
        self.assertEqual(obs.shape, (3, 4, env.obs_dim))
        step = env.step(np.array([4, 2, 0]))
        self.assertEqual(step.obs.shape, (3, 4, env.obs_dim))
        self.assertEqual(step.rewards.shape, (3,))
        self.assertEqual(step.weights.shape, (3,))
        self.assertLessEqual(float(step.weights.sum()), 1.0 + 1e-9)
        self.assertLessEqual(float(step.weights[2]), 0.10 + 1e-9)
        model = V2ActorCritic(env.obs_dim, window=4, hidden=16)
        obs_t = torch.tensor(obs[None], dtype=torch.float32)
        self.assertEqual(tuple(model.actor_logits(obs_t).shape), (1, 3, 5))
        self.assertEqual(tuple(model.values(obs_t).shape), (1, 3))


if __name__ == "__main__":
    unittest.main()
