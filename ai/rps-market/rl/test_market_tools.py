from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import (
    load_env_file,
    load_local_universe,
    load_ohlc_csv,
    load_price_csv,
)
from market_env import MarketEnv, RewardConfig
from market_teacher import FEATURE_COLUMNS, compute_teacher_features
from paper_stock_rebalance import model_target_weights


class MarketToolsTest(unittest.TestCase):
    def test_load_env_file(self) -> None:
        import os
        import tempfile

        key = "RPS_TEST_ENV_KEY_ONLY"
        os.environ.pop(key, None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(f"{key}=hello\n# comment\nOTHER=x\n")
            load_env_file(path)
            self.assertEqual(os.environ.get(key), "hello")
            os.environ.pop(key, None)
            os.environ.pop("OTHER", None)

    def test_model_target_weights_are_equal_weight_top_n(self) -> None:
        rng = np.random.default_rng(7)
        periods = 48
        symbols = [f"S{i}" for i in range(12)]
        returns = rng.normal(0.004, 0.03, size=(periods, len(symbols)))
        adj = pd.DataFrame(
            100.0 * np.cumprod(1.0 + returns, axis=0),
            index=pd.period_range("2022-01", periods=periods, freq="M").to_timestamp(),
            columns=symbols,
        )
        weights = model_target_weights(
            adj,
            Path(__file__).resolve().parents[1]
            / "weights"
            / "stock_momentum_policy_us300.json",
            3,
        )
        self.assertEqual(len(weights), 3)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue(set(weights.index).issubset(symbols))

    def test_loads_yahoo_and_fred_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "GLD.csv").write_text(
                "Date,Open,High,Low,Close,Adj Close,Volume\n"
                "2020-01-02,150,151,149,150.5,150.5,1000\n"
                "2020-01-03,151,152,150,151.5,151.5,1100\n"
            )
            (root / "WTI.csv").write_text(
                "observation_date,DCOILWTICO\n"
                "2020-01-02,61.18\n"
                "2020-01-03,62.00\n"
                "2020-01-06,.\n"
            )
            gld = load_price_csv(root / "GLD.csv")
            self.assertEqual(len(gld), 2)
            self.assertAlmostEqual(gld["close"].iloc[-1], 151.5)
            wti = load_price_csv(root / "WTI.csv")
            self.assertEqual(len(wti), 2)
            self.assertAlmostEqual(wti["close"].iloc[0], 61.18)
            universe = load_local_universe(root)
            self.assertEqual(set(universe), {"GLD", "WTI"})
            self.assertEqual(list(load_local_universe(root, "GLD")), ["GLD"])
            ohlc = load_ohlc_csv(root / "GLD.csv")
            self.assertAlmostEqual(ohlc["open"].iloc[0], 150.0)
            self.assertAlmostEqual(ohlc["adj_close"].iloc[0], 150.5)

    def test_teacher_is_bounded_point_in_time_and_active(self) -> None:
        index = pd.date_range("2010-01-01", periods=300, freq="D")
        close = pd.Series(
            100.0
            + np.arange(300) * 0.2
            + np.sin(np.arange(300) / 8.0) * 3.0,
            index=index,
        )
        features = compute_teacher_features(close, periods_per_year=252)
        self.assertEqual(set(FEATURE_COLUMNS), set(features.columns))
        self.assertTrue((features["teacher"].abs() <= 1.0).all())
        self.assertTrue((features["teacher"] >= 0.0).all())
        self.assertTrue(features["teacher"].iloc[150:].abs().max() > 0.0)

        changed = close.copy()
        changed.iloc[200:] *= 3.0
        changed_features = compute_teacher_features(changed, periods_per_year=252)
        pd.testing.assert_frame_equal(
            features.iloc[:200], changed_features.iloc[:200]
        )

    def test_market_env_lag_cost_and_reward(self) -> None:
        index = pd.date_range("2020-01-01", periods=4, freq="D")
        close = pd.Series([100.0, 110.0, 99.0, 108.9], index=index)
        features = compute_teacher_features(close, periods_per_year=252)
        config = RewardConfig(
            cost_bps=0.0,
            downside_coef=0.0,
            drawdown_coef=0.0,
            log_utility=False,
            ruin_penalty=10.0,
            ruin_wealth=0.5,
        )
        env = MarketEnv(close, features, reward_config=config, random_start=False)
        env.reset(start=0, episode_length=2)
        obs, reward, done, info = env.step(1.0)
        self.assertEqual(obs.shape, (env.observation_dim,))
        self.assertAlmostEqual(reward, 0.10)
        self.assertAlmostEqual(info["wealth"], 1.10)
        self.assertFalse(done)
        _, reward, done, info = env.step(0.0)
        self.assertAlmostEqual(reward, 0.0)
        self.assertTrue(done)
        self.assertAlmostEqual(info["wealth"], 1.10)
        # A second episode with costs charges turnover on the first step.
        cost_config = RewardConfig(cost_bps=100.0, log_utility=False)
        cost_env = MarketEnv(close, features, reward_config=cost_config)
        cost_env.reset(start=0, episode_length=1)
        _, reward, done, info = cost_env.step(1.0)
        self.assertAlmostEqual(reward, 0.10 - 0.01)
        self.assertTrue(done)
        self.assertAlmostEqual(info["turnover"], 1.0)

    def test_ruin_penalty_triggers_on_deep_loss(self) -> None:
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        close = pd.Series([100.0, 40.0, 20.0], index=index)
        features = compute_teacher_features(close, periods_per_year=252)
        config = RewardConfig(
            cost_bps=0.0,
            downside_coef=0.0,
            drawdown_coef=0.0,
            log_utility=False,
            ruin_penalty=10.0,
            ruin_wealth=0.5,
        )
        env = MarketEnv(close, features, reward_config=config)
        env.reset(start=0, episode_length=2)
        _, _, done, info = env.step(1.0)
        self.assertTrue(done)
        self.assertTrue(info["ruined"])


if __name__ == "__main__":
    unittest.main()
