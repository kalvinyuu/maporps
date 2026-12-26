"""Feature toolset and long/flat trend teacher for real-market backtests/RL.

The teacher is a volatility-targeted, long-only trend follower: long when the
fast SMA is above the slow SMA, otherwise flat. Shorting and mean reversion are
kept as features/diagnostic strategies but not in the default teacher, because
shorting trends lost money on both crypto and energy commodity backtests. Every
signal uses only data through close t, and all positions are bounded.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_6",
    "ret_12",
    "ret_20",
    "vol",
    "fast_dist",
    "slow_dist",
    "zscore",
    "efficiency",
    "trend_raw",
    "trend_3",
    "trend_6",
    "trend_12",
    "trend_ensemble",
    "breakout_12",
    "breakout_24",
    "mr_raw",
    "vol_scale",
    "trend_pos",
    "mr_pos",
    "teacher",
]


def compute_teacher_features(
    close: pd.Series,
    *,
    target_vol: float = 0.2,
    max_leverage: float = 1.0,
    trend_fast: int = 20,
    trend_slow: int = 100,
    mr_window: int = 20,
    vol_window: int = 20,
    efficiency_window: int = 20,
    periods_per_year: float = 252.0,
) -> pd.DataFrame:
    """Build point-in-time features and teacher target position from close prices."""
    close = close.astype(float)
    ret = close.pct_change()
    annual_vol = ret.rolling(vol_window).std() * math.sqrt(periods_per_year)
    vol_scale = (target_vol / annual_vol.replace(0.0, np.nan)).clip(
        0.0, max_leverage
    )
    vol_scale = vol_scale.fillna(0.0)

    fast = close.rolling(trend_fast).mean()
    slow = close.rolling(trend_slow).mean()
    trend_raw = np.sign(fast - slow).fillna(0.0)
    trend_pos = (trend_raw * vol_scale).clip(-max_leverage, max_leverage)

    mean = close.rolling(mr_window).mean()
    std = close.rolling(mr_window).std().replace(0.0, np.nan)
    zscore = ((close - mean) / std).fillna(0.0)
    mr_raw = -(zscore / 2.0).clip(-1.0, 1.0)
    mr_pos = (mr_raw * vol_scale).clip(-max_leverage, max_leverage)

    diff = close.diff()
    path = diff.abs().rolling(efficiency_window).sum().replace(0.0, np.nan)
    net_move = (close - close.shift(efficiency_window)).abs()
    efficiency = (net_move / path).clip(0.0, 1.0).fillna(0.0)
    # Near-zero path before full warmup should not pretend to be a clean trend.
    efficiency = efficiency.where(
        close.rolling(max(trend_slow, efficiency_window)).count()
        >= max(trend_slow, efficiency_window),
        0.0,
    )

    # Long/flat trend teacher. Efficiency and mean-reversion stay as features
    # for the RL policy to learn from instead of forcing the teacher to short.
    teacher = trend_pos.clip(lower=0.0).clip(upper=max_leverage).fillna(0.0)

    # Normalize a couple of slow price features to dimensionless distances.
    fast_dist = (close / fast - 1.0).fillna(0.0)
    slow_dist = (close / slow - 1.0).fillna(0.0)
    trend_3 = np.sign(close.pct_change(3)).fillna(0.0)
    trend_6 = np.sign(close.pct_change(6)).fillna(0.0)
    trend_12 = np.sign(close.pct_change(12)).fillna(0.0)
    breakout_12 = (
        close >= close.shift(1).rolling(12).max()
    ).astype(float).fillna(0.0)
    breakout_24 = (
        close >= close.shift(1).rolling(24).max()
    ).astype(float).fillna(0.0)

    return pd.DataFrame(
        {
            "ret_1": ret.fillna(0.0),
            "ret_3": close.pct_change(3).fillna(0.0),
            "ret_5": close.pct_change(5).fillna(0.0),
            "ret_6": close.pct_change(6).fillna(0.0),
            "ret_12": close.pct_change(12).fillna(0.0),
            "ret_20": close.pct_change(20).fillna(0.0),
            "vol": annual_vol.fillna(0.0),
            "fast_dist": fast_dist,
            "slow_dist": slow_dist,
            "zscore": zscore,
            "efficiency": efficiency,
            "trend_raw": trend_raw,
            "trend_3": trend_3,
            "trend_6": trend_6,
            "trend_12": trend_12,
            "trend_ensemble": (trend_3 + trend_6 + trend_12) / 3.0,
            "breakout_12": breakout_12,
            "breakout_24": breakout_24,
            "mr_raw": mr_raw,
            "vol_scale": vol_scale,
            "trend_pos": trend_pos,
            "mr_pos": mr_pos,
            "teacher": teacher,
        },
        index=close.index,
    )


def teacher_position(close: pd.Series, **kwargs: float | int) -> pd.Series:
    return compute_teacher_features(close, **kwargs)["teacher"]
