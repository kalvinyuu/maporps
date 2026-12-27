"""Shared evaluation and audit statistics for maporps branches.

Numpy + stdlib only. No torch, no domain imports, no learned parameters.
Every method here answers "is this finding real?", not "what action to take?".
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def _array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")
    return arr


def summarize(values: Iterable[float]) -> dict[str, float]:
    arr = _array(values)
    return {
        "n": float(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def bootstrap_ci(
    values: Iterable[float],
    n: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    statistic: str = "mean",
) -> tuple[float, float]:
    """Percentile CI for the mean or median via seeded resampling."""
    arr = _array(values)
    if n < 1 or not 0 < alpha < 1:
        raise ValueError("n >= 1 and 0 < alpha < 1 required")
    fn = np.mean if statistic == "mean" else np.median if statistic == "median" else None
    if fn is None:
        raise ValueError("statistic must be 'mean' or 'median'")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n, arr.size))
    samples = fn(arr[idx], axis=1)
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def seed_gate(
    baseline: float,
    candidates: Iterable[float],
    min_frac: float = 0.5,
) -> dict[str, object]:
    """Does a method beat a fixed baseline across independent training seeds?

    Single-seed wins are not accepted; this is the gate that rejected the
    RPS -> Simulations scheduler claim (2/5 seeds beat ev_aware).
    """
    arr = _array(candidates)
    wins = int(np.sum(arr > baseline))
    frac = wins / arr.size
    return {
        "baseline": float(baseline),
        "seeds": arr.tolist(),
        "wins": wins,
        "total": int(arr.size),
        "win_frac": frac,
        "passed": bool(frac >= min_frac),
        "min_frac": float(min_frac),
    }


def survivorship_gap(biased: Iterable[float], pit: Iterable[float]) -> dict[str, object]:
    """CAGR gap in percentage points between a biased and point-in-time panel."""
    b, p = float(np.mean(_array(biased))), float(np.mean(_array(pit)))
    gap_pp = 100.0 * (b - p)
    return {
        "biased_cagr": b,
        "pit_cagr": p,
        "gap_pp": gap_pp,
        "bias_detected": bool(gap_pp > 5.0),
    }


def calibration(
    probs: Iterable[float],
    outcomes: Iterable[float],
    bins: int = 10,
) -> dict[str, float]:
    """Logloss, Brier score, and expected calibration error (ECE)."""
    p = _array(probs)
    y = _array(outcomes)
    if p.size != y.size:
        raise ValueError("probs and outcomes must have equal length")
    if np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("probs must lie strictly in (0, 1)")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("outcomes must be 0 or 1")
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return {"logloss": logloss, "brier": brier, "ece": ece, "n": float(p.size)}


def tail_risk(values: Iterable[float], q: float = 0.05) -> dict[str, float]:
    """Lower-tail statistics: p10, CVaR at q, worst observation."""
    arr = _array(values)
    if not 0 < q < 1:
        raise ValueError("q must lie in (0, 1)")
    cutoff = np.quantile(arr, q)
    tail = arr[arr <= cutoff]
    return {
        "p10": float(np.quantile(arr, 0.1)),
        "cvar": float(tail.mean()),
        "worst": float(arr.min()),
        "q": float(q),
    }


def monte_carlo(
    values: Iterable[float],
    draws: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    statistic: str = "mean",
) -> dict[str, object]:
    """Seeded Monte Carlo resampling distribution with a percentile CI."""
    arr = _array(values)
    if draws < 1 or not 0 < alpha < 1:
        raise ValueError("draws >= 1 and 0 < alpha < 1 required")
    if statistic not in ("mean", "median", "sum"):
        raise ValueError("statistic must be 'mean', 'median' or 'sum'")
    fn = {"mean": np.mean, "median": np.median, "sum": np.sum}[statistic]
    rng = np.random.default_rng(seed)
    samples = fn(arr[rng.integers(0, arr.size, size=(draws, arr.size))], axis=1)
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "draws": int(draws),
        "statistic": statistic,
        "point": float(fn(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(samples.std()),
        "prob_positive": float(np.mean(samples > 0)),
    }
