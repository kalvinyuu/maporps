"""Risk-parity, volatility-targeted systematic commodity trend strategy.

Portfolio construction, not equal-weight sleeves:
1. Signal = average sign of 3/6/12-period returns per asset (time-series trend).
2. Risk budget = inverse-volatility weights across assets.
3. Ex-ante covariance forecast (rolling window) scales the whole book to a
   portfolio volatility target, capped by max gross exposure.
4. Positions are decided at close t from data through t and traded next period.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def trend_ensemble_signal(
    close: pd.DataFrame, lookbacks: tuple[int, ...] = (3, 6, 12)
) -> pd.DataFrame:
    signals = [
        np.sign(close.pct_change(lookback)).fillna(0.0) for lookback in lookbacks
    ]
    return sum(signals) / len(signals)


def breakout_signal(
    close: pd.DataFrame, lookbacks: tuple[int, ...] = (24,)
) -> pd.DataFrame:
    """Long-only breakout signal: 1 while price is at a new lookback-month high."""
    signals = []
    for lookback in lookbacks:
        prior_high = close.shift(1).rolling(lookback).max()
        signals.append((close >= prior_high).astype(float))
    return sum(signals) / len(signals)


def breakout_positions(
    close: pd.DataFrame,
    *,
    lookbacks: tuple[int, ...] = (24,),
    target_vol: float = 0.20,
    vol_window: int = 12,
    cov_window: int = 36,
    max_gross: float = 2.0,
    periods_per_year: float = 12.0,
) -> pd.DataFrame:
    signal = breakout_signal(close, lookbacks)
    return risk_parity_positions_from_signal(
        close,
        signal,
        target_vol=target_vol,
        vol_window=vol_window,
        cov_window=cov_window,
        max_gross=max_gross,
        periods_per_year=periods_per_year,
    )


def risk_parity_weights(
    returns: pd.DataFrame,
    vol_window: int = 12,
    periods_per_year: float = 12.0,
) -> pd.DataFrame:
    annual_vol = returns.rolling(vol_window).std() * math.sqrt(periods_per_year)
    inverse = 1.0 / annual_vol.replace(0.0, np.nan)
    inverse = inverse.clip(upper=10.0)
    weights = inverse.div(inverse.sum(axis=1), axis=0)
    return weights.fillna(0.0)


def risk_parity_positions_from_signal(
    close: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    target_vol: float = 0.10,
    vol_window: int = 12,
    cov_window: int = 36,
    max_gross: float = 2.0,
    periods_per_year: float = 12.0,
) -> pd.DataFrame:
    """Turn per-asset signals in [-1, 1] into risk-parity vol-targeted weights."""
    returns = close.pct_change()
    weights = risk_parity_weights(returns, vol_window, periods_per_year)
    raw = (signal.reindex(close.index).fillna(0.0) * weights).fillna(0.0)
    covariance = returns.rolling(cov_window).cov()
    positions = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    for index, date in enumerate(close.index):
        if index < max(vol_window, cov_window) + 1:
            continue
        try:
            cov = covariance.loc[date].reindex(
                index=close.columns, columns=close.columns
            )
        except KeyError:
            continue
        cov_values = cov.to_numpy(dtype=float)
        raw_values = raw.loc[date].to_numpy(dtype=float)
        if not np.isfinite(cov_values).all() or not np.isfinite(raw_values).all():
            continue
        variance = float(raw_values @ cov_values @ raw_values * periods_per_year)
        if variance <= 0.0:
            continue
        predicted_vol = math.sqrt(variance)
        gross = float(np.abs(raw_values).sum())
        if gross <= 1e-12:
            continue
        scale = min(target_vol / predicted_vol, max_gross / gross)
        positions.loc[date] = raw_values * scale
    return positions


def risk_parity_trend_positions(
    close: pd.DataFrame,
    *,
    lookbacks: tuple[int, ...] = (3, 6, 12),
    target_vol: float = 0.10,
    vol_window: int = 12,
    cov_window: int = 36,
    max_gross: float = 2.0,
    periods_per_year: float = 12.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Return per-asset portfolio weights/positions using only data through t."""
    signal = trend_ensemble_signal(close, lookbacks)
    if long_only:
        signal = signal.clip(lower=0.0)
    return risk_parity_positions_from_signal(
        close,
        signal,
        target_vol=target_vol,
        vol_window=vol_window,
        cov_window=cov_window,
        max_gross=max_gross,
        periods_per_year=periods_per_year,
    )


def portfolio_backtest(
    close: pd.DataFrame,
    positions: pd.DataFrame,
    cost_bps: float = 10.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (net returns, held positions, per-period gross turnover)."""
    returns = close.pct_change().fillna(0.0)
    held = positions.shift(1).fillna(0.0)
    previous = positions.shift(2).fillna(0.0)
    turnover = (held - previous).abs().sum(axis=1)
    gross_return = (held * returns).sum(axis=1)
    net = gross_return - turnover * (cost_bps / 10_000.0)
    return net, held, turnover


def portfolio_backtest_next_open(
    adjusted_open: pd.DataFrame,
    positions: pd.DataFrame,
    cost_bps: float = 10.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """No same-close fill: signal at close t trades at open t+1, held to open t+2.

    Returns are indexed by signal date t; the realized period is open t+1 to
    open t+2. The final two rows are unusable and left as NaN.
    """
    forward_return = (
        adjusted_open.shift(-2) / adjusted_open.shift(-1) - 1.0
    )
    valid = forward_return.notna().any(axis=1)
    gross_return = (positions * forward_return).sum(axis=1, min_count=1)
    turnover = positions.diff().fillna(positions).abs().sum(axis=1)
    net = gross_return - turnover * (cost_bps / 10_000.0)
    net = net.where(valid)
    return net, positions, turnover


def walk_forward_returns(
    close: pd.DataFrame,
    candidate_lookbacks: list[tuple[int, ...]],
    *,
    target_vol: float = 0.10,
    vol_window: int = 12,
    cov_window: int = 36,
    max_gross: float = 2.0,
    periods_per_year: float = 12.0,
    cost_bps: float = 10.0,
    min_train_periods: int = 60,
    step_periods: int = 12,
    long_only: bool = False,
) -> tuple[pd.Series, list[dict]]:
    """Choose a lookback set on past data only, then score the next block.

    At each selection date i, candidate Sharpe ratios use returns through i;
    the winning candidate is frozen for returns i+1 .. i+step_periods.
    """
    returns_by_candidate: dict[tuple[int, ...], pd.Series] = {}
    for lookbacks in candidate_lookbacks:
        positions = risk_parity_trend_positions(
            close,
            lookbacks=lookbacks,
            target_vol=target_vol,
            vol_window=vol_window,
            cov_window=cov_window,
            max_gross=max_gross,
            periods_per_year=periods_per_year,
            long_only=long_only,
        )
        net, _, _ = portfolio_backtest(close, positions, cost_bps)
        returns_by_candidate[lookbacks] = net

    out = pd.Series(np.nan, index=close.index)
    picks: list[dict] = []
    next_selection = 0
    for index, date in enumerate(close.index):
        if index < next_selection:
            continue
        training = {
            lookbacks: returns_by_candidate[lookbacks].iloc[: index + 1].dropna()
            for lookbacks in candidate_lookbacks
        }
        if any(len(series) < min_train_periods for series in training.values()):
            continue

        def score(lookbacks: tuple[int, ...]) -> float:
            series = training[lookbacks]
            std = float(series.std())
            return float(series.mean() / std) if std > 0 else -1e9

        winner = max(candidate_lookbacks, key=score)
        picks.append(
            {
                "date": date,
                "lookbacks": winner,
                "train_sharpe": score(winner),
            }
        )
        end = min(index + step_periods, len(close) - 1)
        for offset in range(index + 1, end + 1):
            out.iloc[offset] = returns_by_candidate[winner].iloc[offset]
        # At `end`, the just-finished return is known, so the next selection
        # can use data through `end` and score the following block.
        next_selection = end

    return out.dropna(), picks
