"""Robustness audit for the long/flat commodity breakout strategy.

Primary test: 17 tradable commodity ETFs, next-open fills, 25 bps/side.
Checks lookback/target-vol/cov-window/gross/weighting, cost sensitivity,
random subset + random window stress, ETF basket survivorship/negative
carriers, and the long-history FRED/IMF commodities panel (close-to-close).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from systematic_strategy import (
    breakout_positions,
    breakout_signal,
    portfolio_backtest,
    portfolio_backtest_next_open,
)
from train_market_ppo import load_commodities

ROOT = Path(__file__).resolve().parents[1]
START = "2020-01-01"
COST_BPS = 25.0


def equal_weight_breakout_positions(
    close: pd.DataFrame,
    *,
    lookbacks: tuple[int, ...] = (24,),
    target_vol: float = 0.20,
    cov_window: int = 36,
    max_gross: float = 2.0,
    periods_per_year: float = 12.0,
) -> pd.DataFrame:
    signal = breakout_signal(close, lookbacks)
    active = signal.gt(0.0)
    count = active.sum(axis=1).replace(0, np.nan)
    raw = signal.div(count, axis=0).fillna(0.0)
    returns = close.pct_change()
    covariance = returns.rolling(cov_window).cov()
    positions = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for index, date in enumerate(close.index):
        if index < cov_window + 1:
            continue
        try:
            cov = covariance.loc[date].reindex(
                index=close.columns, columns=close.columns
            )
        except KeyError:
            continue
        raw_values = raw.loc[date].to_numpy(dtype=float)
        cov_values = cov.to_numpy(dtype=float)
        if not np.isfinite(cov_values).all() or not np.isfinite(raw_values).all():
            continue
        variance = float(raw_values @ cov_values @ raw_values * periods_per_year)
        gross = float(np.abs(raw_values).sum())
        if variance <= 0.0 or gross <= 1e-12:
            continue
        scale = min(target_vol / np.sqrt(variance), max_gross / gross)
        positions.loc[date] = raw_values * scale
    return positions


def evaluate_weights(
    adjusted_open: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    close: pd.DataFrame | None = None,
    start: str = START,
    cost_bps: float = COST_BPS,
) -> tuple[dict, pd.Series]:
    if close is None:
        net, held, turnover = portfolio_backtest_next_open(
            adjusted_open, positions, cost_bps
        )
    else:
        net, held, turnover = portfolio_backtest(close, positions, cost_bps)
    mask = (net.index >= pd.Timestamp(start)) & net.notna()
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[mask].abs().sum(axis=1),
        turnover.loc[mask],
        periods_per_year=12.0,
    )
    return summary, net


def print_summary_row(name: str, summary: dict) -> None:
    print(
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )


def random_subset_stress(
    close: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    *,
    simulations: int = 80,
    seed: int = 11,
    cost_bps: float = COST_BPS,
) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(simulations):
        size = int(rng.integers(8, 14))
        chosen = list(rng.choice(COMMODITY_ETFS, size=size, replace=False))
        window = int(rng.choice([24, 36, 48]))
        valid_dates = close.index[close.index >= "2020-01-01"]
        last_start = close.index[-1] - pd.DateOffset(months=window)
        valid_starts = valid_dates[valid_dates <= last_start]
        if len(valid_starts) == 0:
            continue
        start = valid_starts[int(rng.integers(0, len(valid_starts)))]
        end = start + pd.DateOffset(months=window) - pd.DateOffset(days=1)
        positions = breakout_positions(
            close[chosen],
            lookbacks=(24,),
            target_vol=0.20,
            vol_window=12,
            cov_window=36,
            max_gross=2.0,
            periods_per_year=12.0,
        )
        net, _, _ = portfolio_backtest_next_open(
            adjusted_open[chosen], positions, cost_bps
        )
        mask = (net.index >= start) & (net.index <= end) & net.notna()
        if int(mask.sum()) < 12:
            continue
        strategy = summarize(net.loc[mask], periods_per_year=12.0)
        weights = pd.DataFrame(
            1.0 / len(chosen), index=close.index, columns=chosen
        )
        bh, _, _ = portfolio_backtest_next_open(
            adjusted_open[chosen], weights, cost_bps
        )
        bench = summarize(bh.loc[mask], periods_per_year=12.0)
        rows.append(
            {
                "cagr": strategy["cagr"],
                "sharpe": strategy["sharpe"],
                "max_drawdown": strategy["max_drawdown"],
                "bench_sharpe": bench["sharpe"],
                "sharpe_edge": strategy["sharpe"] - bench["sharpe"],
            }
        )
    frame = pd.DataFrame(rows)
    return {
        "simulations": len(frame),
        "cagr_median": float(frame["cagr"].median()),
        "cagr_p10": float(frame["cagr"].quantile(0.1)),
        "cagr_p90": float(frame["cagr"].quantile(0.9)),
        "sharpe_median": float(frame["sharpe"].median()),
        "sharpe_p10": float(frame["sharpe"].quantile(0.1)),
        "sharpe_p90": float(frame["sharpe"].quantile(0.9)),
        "maxdd_median": float(frame["max_drawdown"].median()),
        "positive_cagr_pct": float((frame["cagr"] > 0).mean() * 100.0),
        "beats_buyhold_sharpe_pct": float((frame["sharpe_edge"] > 0).mean() * 100.0),
        "median_sharpe_edge": float(frame["sharpe_edge"].median()),
    }


def main() -> None:
    close, adjusted_open = load_etf_universe(COMMODITY_ETFS)
    print(
        f"commodity ETF panel: {close.shape[1]} ETFs, "
        f"{close.index.min().date()}..{close.index.max().date()}"
    )
    results: dict[str, dict] = {}

    configs: list[tuple[str, dict]] = [
        ("baseline 24m 20% vol", {}),
        ("lookback 12m", {"lookbacks": (12,)}),
        ("lookback 18m", {"lookbacks": (18,)}),
        ("lookback 36m", {"lookbacks": (36,)}),
        ("lookback 12+24m", {"lookbacks": (12, 24)}),
        ("target vol 15%", {"target_vol": 0.15}),
        ("target vol 25%", {"target_vol": 0.25}),
        ("cov window 24m", {"cov_window": 24}),
        ("max gross 1.0x", {"max_gross": 1.0}),
        ("max gross 1.5x", {"max_gross": 1.5}),
    ]
    print("\nParameter sweep (next-open, 25 bps):")
    for name, overrides in configs:
        params = {
            "lookbacks": (24,),
            "target_vol": 0.20,
            "vol_window": 12,
            "cov_window": 36,
            "max_gross": 2.0,
            "periods_per_year": 12.0,
            **overrides,
        }
        positions = breakout_positions(close, **params)
        summary, _ = evaluate_weights(adjusted_open, positions)
        results[name] = summary
        print_summary_row(name, summary)

    for name, overrides in [
        ("equal-weight 24m", {}),
        ("equal-weight 12+24m", {"lookbacks": (12, 24)}),
    ]:
        params = {
            "lookbacks": (24,),
            "target_vol": 0.20,
            "cov_window": 36,
            "max_gross": 2.0,
            **overrides,
        }
        positions = equal_weight_breakout_positions(close, **params)
        summary, _ = evaluate_weights(adjusted_open, positions)
        results[name] = summary
        print_summary_row(name, summary)

    print("\nCost sensitivity (baseline):")
    base_positions = breakout_positions(
        close,
        lookbacks=(24,),
        target_vol=0.20,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    cost_results = {}
    for cost in (25.0, 50.0, 100.0, 150.0):
        summary, _ = evaluate_weights(
            adjusted_open, base_positions, cost_bps=cost
        )
        cost_results[str(int(cost))] = summary
        print_summary_row(f"baseline cost {int(cost)} bps", summary)
    results["cost_sensitivity"] = cost_results  # type: ignore[assignment]

    print("\nRecent 2024-2026 baseline:")
    recent_summary, _ = evaluate_weights(
        adjusted_open, base_positions, start="2024-01-01"
    )
    results["recent_2024_2026"] = recent_summary
    print_summary_row("baseline 2024-2026", recent_summary)

    print("\nETF basket carrier/survivorship check:")
    returns = close.pct_change().fillna(0.0)
    total = (1.0 + returns).prod() - 1.0
    negative = total[total < 0]
    print(
        f"  ETFs with negative total return 2020-2026: {len(negative)}/"
        f"{close.shape[1]} ({', '.join(f'{s}:{v * 100:.0f}%' for s, v in negative.sort_values().items())})"
    )
    print(
        f"  best: {', '.join(f'{s}:{total[s] * 100:.0f}%' for s in total.nlargest(4).index)}"
    )
    results["etf_basket"] = {
        "symbols": close.shape[1],
        "grown_or_tracked_note": "current ETF tickers only; closed/merged commodity ETFs are absent (ETF survivorship bias remains)",
        "negative_total_return_count": int(len(negative)),
        "negative_total_return": {s: float(v) for s, v in negative.sort_values().items()},
        "best": {s: float(total[s]) for s in total.nlargest(4).index},
    }

    print("\nRandom subset + random 2/3/4y window stress (80 sims):")
    stress = random_subset_stress(close, adjusted_open)
    results["random_stress"] = stress
    print(
        f"  CAGR median={stress['cagr_median'] * 100:.1f}% "
        f"p10={stress['cagr_p10'] * 100:.1f}% p90={stress['cagr_p90'] * 100:.1f}%; "
        f"Sharpe median={stress['sharpe_median']:.2f} "
        f"p10={stress['sharpe_p10']:.2f} p90={stress['sharpe_p90']:.2f}; "
        f"maxDD median={stress['maxdd_median'] * 100:.1f}%"
    )
    print(
        f"  positive CAGR={stress['positive_cagr_pct']:.0f}% "
        f"beats buyhold Sharpe={stress['beats_buyhold_sharpe_pct']:.0f}% "
        f"median Sharpe edge={stress['median_sharpe_edge']:.2f}"
    )

    print("\nLong-history FRED/IMF commodities (close-to-close, no open):")
    fred = load_commodities()
    print(
        f"  series={fred.shape[1]} {fred.index.min().date()}..{fred.index.max().date()}"
    )
    fred_results = {}
    for name, overrides in [
        ("FRED baseline 24m", {}),
        ("FRED lookback 12m", {"lookbacks": (12,)}),
        ("FRED lookback 18m", {"lookbacks": (18,)}),
        ("FRED lookback 36m", {"lookbacks": (36,)}),
    ]:
        params = {
            "lookbacks": (24,),
            "target_vol": 0.20,
            "vol_window": 12,
            "cov_window": 36,
            "max_gross": 2.0,
            "periods_per_year": 12.0,
            **overrides,
        }
        positions = breakout_positions(fred, **params)
        summary, _ = evaluate_weights(
            None, positions, close=fred, start="1998-01-01", cost_bps=COST_BPS
        )
        fred_results[name] = summary
        print_summary_row(name, summary)
        oos, _ = evaluate_weights(
            None, positions, close=fred, start="2015-01-01", cost_bps=COST_BPS
        )
        fred_results[name + " OOS 2015+"] = oos
        print_summary_row(name + " OOS 2015+", oos)
    results["fred_long_history"] = fred_results  # type: ignore[assignment]

    out = ROOT / "data/market/panel/commodity_robustness.json"
    out.write_text(
        json.dumps(
            {
                key: (
                    {
                        k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in value.items()
                    }
                    if isinstance(value, dict)
                    and all(not isinstance(v, dict) for v in value.values())
                    else value
                )
                for key, value in results.items()
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
