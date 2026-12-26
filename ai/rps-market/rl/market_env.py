"""Risk-aware reward model and single-asset market environment for RL.

The reward is step log-utility of the net portfolio return minus explicit
downside and drawdown-worsening penalties, plus a terminal ruin penalty.
It is a training objective, not investment advice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from market_teacher import FEATURE_COLUMNS, compute_teacher_features


@dataclass(frozen=True)
class RewardConfig:
    cost_bps: float = 10.0
    downside_coef: float = 0.5
    drawdown_coef: float = 0.5
    log_utility: bool = True
    ruin_penalty: float = 10.0
    ruin_wealth: float = 0.25


class MarketReward:
    """Computes per-step rewards from portfolio return and drawdown state."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()

    def step(
        self,
        net_return: float,
        previous_drawdown: float,
        new_drawdown: float,
        new_wealth: float,
    ) -> tuple[float, bool]:
        c = self.config
        if c.log_utility:
            base = float(np.log(max(1.0 + net_return, 1e-6)))
        else:
            base = float(net_return)
        downside = max(-net_return, 0.0)
        # Drawdowns are <= 0; worsening means the new drawdown is deeper.
        drawdown_worse = max(previous_drawdown - new_drawdown, 0.0)
        reward = (
            base
            - c.downside_coef * downside
            - c.drawdown_coef * drawdown_worse
        )
        ruined = new_wealth <= c.ruin_wealth
        if ruined:
            reward -= c.ruin_penalty
        return float(reward), ruined


class MarketEnv:
    """Single-asset next-close environment.

    Action is the target position in [-1, 1] held from close t to close t+1.
    Observation is the feature vector at close t plus the currently held
    position. Reward follows ``RewardConfig``.
    """

    def __init__(
        self,
        close: pd.Series,
        features: pd.DataFrame | None = None,
        *,
        reward_config: RewardConfig | None = None,
        episode_length: int = 252,
        periods_per_year: float = 252.0,
        random_start: bool = True,
        seed: int = 0,
    ) -> None:
        self.close = close.astype(float).reset_index(drop=True)
        self.features = (
            features
            if features is not None
            else compute_teacher_features(
                self.close, periods_per_year=periods_per_year
            )
        )
        self.features = self.features.reset_index(drop=True)
        self.missing_features = [
            column for column in FEATURE_COLUMNS if column not in self.features.columns
        ]
        if self.missing_features:
            raise ValueError(f"Missing features: {self.missing_features}")
        self.reward_model = MarketReward(reward_config)
        self.episode_length = episode_length
        self.random_start = random_start
        self.rng = np.random.default_rng(seed)
        vol_scale = self.features.get("vol_scale")
        active = np.flatnonzero(vol_scale.to_numpy(dtype=float) > 0.0) if vol_scale is not None else []
        self.valid_start = max(1, int(active[0])) if len(active) else 1
        self.valid_end = len(self.close) - 1
        if self.valid_end <= self.valid_start:
            raise ValueError("Need at least two price rows")
        self.index = self.valid_start
        self.end_index = min(self.valid_start + episode_length, self.valid_end)
        self.position = 0.0
        self.wealth = 1.0
        self.peak_wealth = 1.0
        self.drawdown = 0.0
        self.observation_dim = len(FEATURE_COLUMNS) + 1

    def _obs(self) -> np.ndarray:
        row = self.features.iloc[self.index][FEATURE_COLUMNS].to_numpy(dtype=float)
        return np.append(row, self.position)

    def reset(self, start: int | None = None, episode_length: int | None = None) -> np.ndarray:
        length = episode_length or self.episode_length
        last_start = max(self.valid_start, len(self.close) - 1 - max(1, length))
        if start is None:
            if self.random_start:
                start = int(self.rng.integers(self.valid_start, last_start + 1))
            else:
                start = self.valid_start
        self.index = int(start)
        self.end_index = min(self.index + max(1, length), len(self.close) - 1)
        self.position = 0.0
        self.wealth = 1.0
        self.peak_wealth = 1.0
        self.drawdown = 0.0
        return self._obs()

    def teacher_action(self) -> float:
        return float(self.features.iloc[self.index]["teacher"])

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict]:
        target = float(np.clip(action, -1.0, 1.0))
        current_close = float(self.close.iloc[self.index])
        next_close = float(self.close.iloc[self.index + 1])
        next_return = next_close / current_close - 1.0
        turnover = abs(target - self.position)
        cost = turnover * (self.reward_model.config.cost_bps / 10_000.0)
        net_return = target * next_return - cost
        self.position = target
        self.wealth *= 1.0 + net_return
        self.wealth = max(self.wealth, 0.0)
        self.peak_wealth = max(self.peak_wealth, self.wealth)
        new_drawdown = self.wealth / self.peak_wealth - 1.0
        reward, ruined = self.reward_model.step(
            net_return, self.drawdown, new_drawdown, self.wealth
        )
        self.drawdown = new_drawdown
        previous_index = self.index
        self.index += 1
        done = self.index >= self.end_index or ruined
        obs = self._obs() if not done else np.zeros(self.observation_dim)
        info = {
            "date": previous_index,
            "next_return": next_return,
            "net_return": net_return,
            "turnover": turnover,
            "position": target,
            "wealth": self.wealth,
            "drawdown": new_drawdown,
            "ruined": ruined,
        }
        return obs, reward, done, info
