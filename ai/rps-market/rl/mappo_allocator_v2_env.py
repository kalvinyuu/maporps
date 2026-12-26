"""MAPPO v2 environment: residual weights over teacher + per-agent diff rewards.

Three sleeve agents propose bounded deltas to the inverse-vol teacher weights.
A deterministic risk coordinator projects joint weights to feasible set:
non-negative, crypto <= 10%, gross <= 1.0. Each agent's reward is a shared
log-utility term plus its leave-one-out difference reward.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mappo_allocator_env import (
    CRYPTO_CAP_DEFAULT,
    SLEEVES,
    AllocatorFeatures,
    apply_crypto_cap,
)

DELTAS = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
N_DELTAS = len(DELTAS)
ZERO_DELTA = int(np.where(DELTAS == 0.0)[0][0])


def project_weights(
    raw: np.ndarray,
    *,
    crypto_cap: float = CRYPTO_CAP_DEFAULT,
    max_gross: float = 1.0,
) -> np.ndarray:
    w = np.asarray(raw, dtype=float).clip(min=0.0)
    w = apply_crypto_cap(w, crypto_cap)
    total = float(w.sum())
    if total > max_gross and total > 1e-12:
        w = w * (max_gross / total)
    return w


@dataclass
class V2Step:
    obs: np.ndarray  # (3, window, obs_dim)
    rewards: np.ndarray  # (3,)
    done: bool
    net_return: float
    turnover: float
    weights: np.ndarray
    counterfactual_return: np.ndarray  # (3,)


class MappoAllocatorV2Env:
    def __init__(
        self,
        features: AllocatorFeatures,
        teacher_weights: np.ndarray,
        *,
        cost_bps: float = 25.0,
        episode_length: int = 16,
        window: int = 6,
        start_index: int = 0,
        end_index: int | None = None,
        seed: int = 0,
        crypto_cap: float = CRYPTO_CAP_DEFAULT,
        max_gross: float = 1.0,
    ):
        self.features = features
        self.returns = features.returns
        self.teacher_weights = np.asarray(teacher_weights, dtype=float)
        self.cost_bps = cost_bps
        self.episode_length = episode_length
        self.window = window
        self.start_index = start_index
        self.end_index = len(features.index) if end_index is None else end_index
        self.rng = np.random.default_rng(seed)
        self.crypto_cap = crypto_cap
        self.max_gross = max_gross
        self.obs_dim = int(features.base.shape[2]) + 2
        self.index = start_index
        self.t = 0
        self.prev_weights = np.zeros(len(SLEEVES))
        self.history = np.zeros((len(SLEEVES), window, self.obs_dim))

    def obs_at(self, index: int, prev_weights: np.ndarray) -> np.ndarray:
        obs = np.zeros((len(SLEEVES), self.obs_dim), dtype=np.float32)
        for agent in range(len(SLEEVES)):
            obs[agent] = np.concatenate(
                [
                    self.features.base[index, agent],
                    [self.teacher_weights[index, agent], prev_weights[agent]],
                ]
            )
        return obs

    def sequence_from_history(self) -> np.ndarray:
        return self.history.copy()

    def reset(self, start_index: int | None = None) -> np.ndarray:
        if start_index is None:
            max_start = max(self.start_index, self.end_index - self.episode_length)
            start_index = int(self.rng.integers(self.start_index, max_start + 1))
        self.index = start_index
        self.t = 0
        self.prev_weights = self.teacher_weights[self.index].copy()
        obs = self.obs_at(self.index, self.prev_weights)
        self.history = np.repeat(
            obs[:, None, :], self.window, axis=1
        )
        return self.sequence_from_history()

    def _net_for_deltas(
        self,
        deltas: np.ndarray,
        prev_weights: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        raw = self.teacher_weights[self.index] + deltas
        final = project_weights(
            raw, crypto_cap=self.crypto_cap, max_gross=self.max_gross
        )
        gross_return = float(np.dot(final, self.returns[self.index]))
        turnover = float(np.abs(final - prev_weights).sum())
        net = gross_return - turnover * self.cost_bps / 10_000.0
        return net, turnover, final

    def step(self, actions: np.ndarray) -> V2Step:
        actions = np.asarray(actions, dtype=int)
        deltas = DELTAS[actions]
        net, turnover, final = self._net_for_deltas(deltas, self.prev_weights)
        counterfactual = np.zeros(len(SLEEVES))
        for agent in range(len(SLEEVES)):
            cf_deltas = deltas.copy()
            cf_deltas[agent] = 0.0
            cf_net, _, _ = self._net_for_deltas(cf_deltas, self.prev_weights)
            counterfactual[agent] = cf_net
        diff = net - counterfactual
        team_reward = (
            np.log(max(1.0 + net, 1e-6)) - 0.2 * max(0.0, -net)
        ) * 10.0
        rewards = 0.25 * team_reward + 25.0 * diff
        self.prev_weights = final
        self.index += 1
        self.t += 1
        done = self.t >= self.episode_length or self.index >= self.end_index
        next_index = min(self.index, len(self.features.index) - 1)
        new_obs = self.obs_at(next_index, self.prev_weights)
        self.history = np.concatenate(
            [self.history[:, 1:, :], new_obs[:, None, :]], axis=1
        )
        return V2Step(
            obs=self.sequence_from_history(),
            rewards=rewards,
            done=bool(done),
            net_return=net,
            turnover=turnover,
            weights=final,
            counterfactual_return=counterfactual,
        )
