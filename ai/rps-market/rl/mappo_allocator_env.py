"""Feature builder + cooperative MAPPO env for monthly sleeve allocation.

Three agents = commodity, stocks, crypto sleeves. Each agent observes its own
sleeve history plus shared regime features and its previous weight, chooses a
weight bucket, and the joint book is normalized to gross <= 1 (rest is cash).
Features at decision month t use only returns through t-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SLEEVES = ["commodity", "stocks", "crypto"]
WEIGHT_BUCKETS = np.array(
    [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80]
)
N_ACTIONS = len(WEIGHT_BUCKETS)
OWN_FEATURES = ["own_ret_1", "own_ret_3", "own_ret_12", "own_vol_12", "own_dd_12"]
GLOBAL_FEATURES = [
    "breadth_12m",
    "avg_corr_12m",
    "eq_ret_1",
    "eq_ret_12",
    "eq_vol_12",
    "eq_dd_12",
]
FEATURE_NAMES = OWN_FEATURES + GLOBAL_FEATURES
CRYPTO_CAP_DEFAULT = 0.10


def apply_crypto_cap(
    weights: np.ndarray, crypto_cap: float | None = CRYPTO_CAP_DEFAULT
) -> np.ndarray:
    """Cap the crypto sleeve and redistribute excess to the other sleeves."""
    w = np.asarray(weights, dtype=float).copy()
    if crypto_cap is None or len(w) != len(SLEEVES) or w[2] <= crypto_cap:
        return w
    excess = w[2] - crypto_cap
    w[2] = crypto_cap
    others = w[:2]
    other_sum = float(others.sum())
    if other_sum > 1e-12:
        w[:2] = others + excess * others / other_sum
    else:
        w[:2] = excess / 2.0
    return w


def actions_to_weights(
    actions: np.ndarray, crypto_cap: float | None = CRYPTO_CAP_DEFAULT
) -> np.ndarray:
    raw = WEIGHT_BUCKETS[np.asarray(actions, dtype=int)]
    total = float(raw.sum())
    if total > 1.0:
        raw = raw / total
    return apply_crypto_cap(raw, crypto_cap)


def nearest_bucket(weight: float) -> int:
    return int(np.argmin(np.abs(WEIGHT_BUCKETS - float(weight))))


def _window_stats(
    series: np.ndarray,
) -> tuple[float, float, float, float, float]:
    if len(series) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ret1 = float(series[-1])
    ret3 = float(np.prod(1.0 + series[-3:]) - 1.0)
    ret12 = float(np.prod(1.0 + series[-12:]) - 1.0)
    vol12 = (
        float(np.std(series[-12:], ddof=1) * np.sqrt(12.0))
        if len(series) >= 2
        else 0.0
    )
    eq = np.cumprod(1.0 + series[-12:])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
    dd = float(eq[-1] / peak[-1] - 1.0)
    return ret1, ret3, ret12, vol12 if np.isfinite(vol12) else 0.0, dd


class AllocatorFeatures:
    def __init__(self, sleeves: pd.DataFrame):
        self.sleeves = sleeves[SLEEVES].copy()
        self.returns = self.sleeves.to_numpy(dtype=float)
        self.index = self.sleeves.index
        n = len(self.index)
        self.base = np.zeros((n, len(SLEEVES), len(OWN_FEATURES) + len(GLOBAL_FEATURES)))
        for i in range(n):
            hist = self.returns[:i]
            for j in range(len(SLEEVES)):
                own = hist[:, j]
                ret1, ret3, ret12, vol12, dd = _window_stats(own)
                self.base[i, j, :5] = [ret1, ret3, ret12, vol12, dd]
            if len(hist) == 0:
                continue
            eq_series = hist.mean(axis=1)
            eq1, _, eq12, eqvol, eqdd = _window_stats(eq_series)
            last12 = hist[-12:] if len(hist) >= 12 else hist
            if last12.shape[1] > 1 and len(last12) >= 2:
                active = last12.std(axis=0) > 1e-12
                if int(active.sum()) > 1:
                    corr = np.corrcoef(last12[:, active].T)
                    corr = corr[np.triu_indices_from(corr, k=1)]
                    avg_corr = (
                        float(np.nanmean(corr)) if np.isfinite(corr).any() else 0.0
                    )
                else:
                    avg_corr = 0.0
            else:
                avg_corr = 0.0
            breadth = float(np.mean(np.prod(1.0 + last12, axis=0) - 1.0 > 0.0))
            global_row = [breadth, avg_corr, eq1, eq12, eqvol, eqdd]
            self.base[i, :, 5:] = global_row
        self.base = np.nan_to_num(self.base, nan=0.0, posinf=0.0, neginf=0.0)

    def obs(self, index: int, agent: int, prev_weight: float = 0.0) -> np.ndarray:
        return self.base[index, agent].astype(np.float32)

    def all_obs(self, index: int, prev_weights: np.ndarray) -> np.ndarray:
        return np.stack(
            [self.obs(index, j, prev_weights[j]) for j in range(len(SLEEVES))]
        )

    def regime(self, index: int) -> dict:
        row = self.base[index, 0]
        breadth = float(row[5])
        avg_corr = float(row[6])
        eq12 = float(row[8])
        eqvol = float(row[9])
        if breadth >= 0.67 and eq12 > 0.0:
            label, confidence = "risk_on", breadth
        elif breadth <= 0.33 or eq12 < 0.0:
            label, confidence = "risk_off", max(1.0 - breadth, 0.5)
        else:
            label, confidence = "mixed", 0.5
        if avg_corr > 0.6:
            label = "correlated_stress" if label != "risk_on" else "risk_on_crowded"
        return {
            "regime": label,
            "confidence": round(float(confidence), 3),
            "breadth_12m": round(breadth, 3),
            "avg_corr_12m": round(avg_corr, 3),
            "eq_ret_12": round(eq12, 4),
            "eq_vol_12": round(eqvol, 4),
        }

    def explain(self, index: int, weights: np.ndarray, prev_weights: np.ndarray) -> dict:
        regime = self.regime(index)
        details = {}
        for j, name in enumerate(SLEEVES):
            row = self.base[index, j, :5]
            details[name] = {
                "weight": round(float(weights[j]), 3),
                "delta": round(float(weights[j] - prev_weights[j]), 3),
                "ret_12": round(float(row[2]), 4),
                "vol_12": round(float(row[3]), 4),
                "drawdown_12": round(float(row[4]), 4),
            }
        reason = (
            f"{regime['regime']} (confidence {regime['confidence']:.2f}): "
            f"trend breadth {regime['breadth_12m']:.2f}, avg corr "
            f"{regime['avg_corr_12m']:.2f}, equal-weight 12m return "
            f"{regime['eq_ret_12'] * 100:+.1f}%, vol {regime['eq_vol_12'] * 100:.1f}%"
        )
        return {
            "as_of": str(self.index[index]),
            "regime": regime,
            "weights": {name: round(float(weights[j]), 4) for j, name in enumerate(SLEEVES)},
            "cash": round(max(0.0, 1.0 - float(weights.sum())), 4),
            "sleeves": details,
            "reason": reason,
        }


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    net_return: float
    turnover: float
    weights: np.ndarray


class MappoAllocatorEnv:
    def __init__(
        self,
        features: AllocatorFeatures,
        cost_bps: float = 25.0,
        episode_length: int = 18,
        start_index: int = 0,
        end_index: int | None = None,
        seed: int = 0,
        crypto_cap: float | None = CRYPTO_CAP_DEFAULT,
    ):
        self.features = features
        self.returns = features.returns
        self.cost_bps = cost_bps
        self.crypto_cap = crypto_cap
        self.episode_length = episode_length
        self.start_index = start_index
        self.end_index = len(features.index) if end_index is None else end_index
        self.rng = np.random.default_rng(seed)
        self.index = start_index
        self.prev_weights = np.zeros(len(SLEEVES), dtype=float)
        self.t = 0

    def reset(self, start_index: int | None = None):
        if start_index is None:
            max_start = max(self.start_index, self.end_index - self.episode_length)
            start_index = int(self.rng.integers(self.start_index, max_start + 1))
        self.index = start_index
        self.prev_weights = np.zeros(len(SLEEVES), dtype=float)
        self.t = 0
        return self.features.all_obs(self.index, self.prev_weights)

    def step(self, actions: np.ndarray) -> StepResult:
        weights = actions_to_weights(actions, self.crypto_cap)
        net_return = float(np.dot(weights, self.returns[self.index]))
        turnover = float(np.abs(weights - self.prev_weights).sum())
        cost = turnover * self.cost_bps / 10_000.0
        net = net_return - cost
        reward = float(
            (np.log(max(1.0 + net, 1e-6)) - 0.2 * max(0.0, -net)) * 10.0
        )
        self.prev_weights = weights
        self.index += 1
        self.t += 1
        done = self.t >= self.episode_length or self.index >= self.end_index
        obs = self.features.all_obs(
            min(self.index, len(self.features.index) - 1), self.prev_weights
        )
        return StepResult(obs, reward, bool(done), net, turnover, weights)
