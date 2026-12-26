from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from train_market_ppo import (
    ACTION_VALUES,
    ActorCritic,
    action_bucket,
    generate_policy_signals,
)
from market_env import RewardConfig
from market_teacher import FEATURE_COLUMNS


class TrainMarketPpoTest(unittest.TestCase):
    def test_action_bucket_uses_nearest_value(self) -> None:
        signal = np.array([-1.0, -0.4, 0.1, 0.6, 1.0])
        self.assertEqual(action_bucket(signal).tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(len(ACTION_VALUES), 5)

    def test_actor_critic_shapes(self) -> None:
        model = ActorCritic(obs_dim=len(FEATURE_COLUMNS) + 1, n_actions=5, hidden=16)
        obs = torch.zeros(4, len(FEATURE_COLUMNS) + 1)
        logits, values = model(obs)
        self.assertEqual(tuple(logits.shape), (4, 5))
        self.assertEqual(tuple(values.shape), (4,))

    def test_policy_signals_are_deterministic_and_bounded(self) -> None:
        index = pd.date_range("2000-01-01", periods=30, freq="MS")
        close = pd.Series(100.0 + np.arange(30), index=index)
        features = pd.DataFrame(
            np.zeros((30, len(FEATURE_COLUMNS))),
            index=index,
            columns=FEATURE_COLUMNS,
        )
        features["vol_scale"] = 1.0
        features["trend_ensemble"] = 0.3
        close_df = close.to_frame("GOLD")
        model = ActorCritic(obs_dim=len(FEATURE_COLUMNS) + 1, n_actions=5, hidden=16)
        mean = np.zeros(len(FEATURE_COLUMNS) + 1, dtype=np.float32)
        std = np.ones(len(FEATURE_COLUMNS) + 1, dtype=np.float32)
        first = generate_policy_signals(
            model,
            mean,
            std,
            close_df,
            {"GOLD": features},
            "2001-01-01",
            "2002-01-01",
            RewardConfig(),
        )
        second = generate_policy_signals(
            model,
            mean,
            std,
            close_df,
            {"GOLD": features},
            "2001-01-01",
            "2002-01-01",
            RewardConfig(),
        )
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue((first["GOLD"].abs() <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
