"""Portfolio risk engine with explicit guardrails and human-readable reasons.

Guardrails: liquidity/concentration cap, 10% crypto cap, drawdown budget /
circuit breaker, ex-ante vol target, historical CVaR cap and max gross.
All inputs use history through t-1 only; decision weights are applied to t.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from mappo_allocator_env import SLEEVES, apply_crypto_cap


@dataclass(frozen=True)
class RiskLimits:
    target_vol: float = 0.15
    max_drawdown_budget: float = 0.20
    cvar_limit: float = 0.08
    max_sleeve_weight: float = 0.40
    crypto_cap: float = 0.10
    max_gross: float = 1.0
    max_participation: float = 0.01
    capital_usd: float = 100_000_000.0
    cvar_window: int = 24
    vol_window: int = 12


@dataclass
class RiskDecision:
    weights: pd.Series
    predicted_vol: float
    historical_cvar: float
    gross: float
    interventions: list[dict] = field(default_factory=list)
    circuit_breaker: bool = False


def _portfolio_stats(
    weights: np.ndarray,
    history: pd.DataFrame,
    limits: RiskLimits,
) -> tuple[float, float]:
    predicted_vol = 0.0
    cvar = 0.0
    if len(history) >= 6:
        tail = history.tail(limits.vol_window)
        cov = tail.cov().to_numpy(dtype=float) * 12.0
        if np.isfinite(cov).all():
            variance = float(weights @ cov @ weights)
            if variance > 0:
                predicted_vol = float(np.sqrt(variance))
    if len(history) >= 12:
        tail = history.tail(limits.cvar_window)
        portfolio = tail.to_numpy(dtype=float) @ weights
        if len(portfolio) >= 8:
            q05 = float(np.quantile(portfolio, 0.05))
            worst = portfolio[portfolio <= q05]
            cvar = float(worst.mean()) if len(worst) else 0.0
    return predicted_vol, cvar


def apply_risk_limits(
    raw_weights: Mapping[str, float] | pd.Series,
    history_returns: pd.DataFrame,
    prev_weights: Mapping[str, float] | pd.Series | None,
    current_drawdown: float,
    limits: RiskLimits | None = None,
    liquidity_capacity: Mapping[str, float] | None = None,
) -> RiskDecision:
    limits = limits or RiskLimits()
    raw = pd.Series(raw_weights, dtype=float).reindex(SLEEVES).fillna(0.0).clip(lower=0.0)
    interventions: list[dict] = []
    circuit_breaker = False

    def record(guardrail: str, detail: str) -> None:
        interventions.append({"guardrail": guardrail, "detail": detail})

    def scale(factor: float, guardrail: str, detail: str) -> None:
        nonlocal raw
        factor = max(0.0, float(factor))
        if factor < 0.999999:
            raw = raw * factor
            record(guardrail, detail)

    # Liquidity / concentration caps.
    for sleeve in SLEEVES:
        weight = float(raw[sleeve])
        if weight <= 0.0:
            continue
        caps = [limits.max_sleeve_weight]
        cap_kind = "position_cap"
        if liquidity_capacity is not None and sleeve in liquidity_capacity:
            adv = float(liquidity_capacity[sleeve])
            liq_cap = adv * limits.max_participation / max(limits.capital_usd, 1.0)
            if liq_cap < caps[0]:
                cap_kind = "liquidity_cap"
            caps.append(liq_cap)
        cap = max(0.0, min(caps))
        if weight > cap + 1e-12:
            raw[sleeve] = cap
            record(
                cap_kind,
                f"{sleeve} trimmed {weight:.1%}→{cap:.1%} ({cap_kind.replace('_', ' ')})",
            )

    capped = apply_crypto_cap(raw.to_numpy(dtype=float), limits.crypto_cap)
    if not np.allclose(capped, raw.to_numpy(dtype=float)):
        raw = pd.Series(capped, index=SLEEVES)
        record(
            "crypto_cap",
            f"crypto capped at {limits.crypto_cap:.0%} (excess redistributed)",
        )

    # Drawdown budget and circuit breaker.
    if current_drawdown <= -limits.max_drawdown_budget - 1e-12:
        raw[:] = 0.0
        circuit_breaker = True
        record(
            "circuit_breaker",
            f"drawdown {current_drawdown:.1%} breached -{limits.max_drawdown_budget:.0%}; book flat",
        )
    elif current_drawdown <= -limits.max_drawdown_budget / 2.0 - 1e-12:
        scale(
            0.5,
            "drawdown_budget",
            f"drawdown {current_drawdown:.1%} past half budget; scaled 0.50x",
        )

    gross = float(raw.sum())
    if gross > 1e-12:
        predicted_vol, cvar = _portfolio_stats(
            raw.to_numpy(dtype=float), history_returns, limits
        )
        if predicted_vol > limits.target_vol:
            scale(
                limits.target_vol / predicted_vol,
                "vol_target",
                f"forecast vol {predicted_vol:.1%} > {limits.target_vol:.0%} target; "
                f"scaled {limits.target_vol / predicted_vol:.2f}x",
            )
        # Recompute CVaR after vol scaling (homogeneous, but keep exact values).
        if float(raw.sum()) > 1e-12:
            _, cvar = _portfolio_stats(
                raw.to_numpy(dtype=float), history_returns, limits
            )
            if cvar < -limits.cvar_limit - 1e-12:
                scale(
                    limits.cvar_limit / abs(cvar),
                    "cvar_cap",
                    f"historical CVaR {cvar:.1%} worse than -{limits.cvar_limit:.0%}; "
                    f"scaled {limits.cvar_limit / abs(cvar):.2f}x",
                )
        if float(raw.sum()) > limits.max_gross:
            scale(
                limits.max_gross / float(raw.sum()),
                "gross_cap",
                f"gross {float(raw.sum()):.1%} > {limits.max_gross:.0%}; scaled",
            )

    weights = raw.clip(lower=0.0)
    final_vol, final_cvar = _portfolio_stats(
        weights.to_numpy(dtype=float), history_returns, limits
    )
    return RiskDecision(
        weights=weights,
        predicted_vol=final_vol,
        historical_cvar=final_cvar,
        gross=float(weights.sum()),
        interventions=interventions,
        circuit_breaker=circuit_breaker,
    )


def explain_trade(
    prev_weights: Mapping[str, float] | pd.Series,
    decision: RiskDecision,
    sleeve_context: Mapping[str, Mapping[str, float]],
    regime: str = "",
) -> list[str]:
    prev = pd.Series(prev_weights, dtype=float).reindex(SLEEVES).fillna(0.0)
    reasons: list[str] = []
    guardrail_details = [item["detail"] for item in decision.interventions]
    for sleeve in SLEEVES:
        before = float(prev[sleeve])
        after = float(decision.weights[sleeve])
        delta = after - before
        if abs(delta) < 0.005:
            continue
        ctx = sleeve_context.get(sleeve, {})
        parts = []
        ret12 = ctx.get("ret_12")
        vol12 = ctx.get("vol_12")
        prev_vol = ctx.get("prev_vol_12")
        dd12 = ctx.get("drawdown_12")
        if delta > 0:
            if ret12 is not None:
                if ret12 > 0:
                    parts.append(f"12m trend +{ret12 * 100:.0f}% supportive")
                else:
                    parts.append(f"12m trend {ret12 * 100:+.0f}% weak but raw model added")
            if prev_vol is not None and vol12 is not None and vol12 < prev_vol:
                parts.append(f"vol fell {prev_vol * 100:.0f}%→{vol12 * 100:.0f}%")
            elif vol12 is not None:
                parts.append(f"vol {vol12 * 100:.0f}%")
        else:
            if ret12 is not None and ret12 < 0:
                parts.append(f"12m trend {ret12 * 100:+.0f}% weak")
            elif ret12 is not None:
                parts.append(f"12m trend still +{ret12 * 100:.0f}% (trim)")
            if prev_vol is not None and vol12 is not None and vol12 > prev_vol:
                parts.append(f"vol rose {prev_vol * 100:.0f}%→{vol12 * 100:.0f}%")
            elif vol12 is not None:
                parts.append(f"vol {vol12 * 100:.0f}%")
            if dd12 is not None and dd12 < -0.15:
                parts.append(f"12m drawdown {dd12 * 100:.0f}%")
            for detail in guardrail_details:
                if sleeve in detail or "crypto" in detail or "book flat" in detail:
                    parts.append(detail)
                    break
        if regime:
            parts.append(f"{regime} regime")
        action = "added" if delta > 0 else "trimmed"
        reasons.append(
            f"{sleeve} {action} {delta:+.0%} to {after:.0%}: "
            + "; ".join(dict.fromkeys(parts))
        )
    if not reasons:
        reasons.append("No allocation change: guardrails and signals unchanged")
    return reasons
