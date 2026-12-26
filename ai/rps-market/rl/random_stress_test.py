"""Random historical-window / random-ETF stress test (no tuning on the samples).

For each simulation:
- sample a random subset of commodity ETFs or stock ETFs
- sample a random 2/3/4-year window after the 36-month covariance warmup
- evaluate long/flat and long/short systematic strategies with next-open fills
  and 25 bps/side costs against equal-weight buy-and-hold on the same subset

The point is distributional robustness, not selecting the prettiest random
sample. Repeating this loop to tune parameters on the same data would overfit.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from backtest_market import DATA_DIR, summarize
from stage0_tradable import COMMODITY_ETFS, STOCK_ETFS, load_etf_universe
from systematic_strategy import (
    portfolio_backtest_next_open,
    risk_parity_trend_positions,
)

# New, previously unseen commodity-linked equity/sector ETFs for a fresh
# out-of-sample stress test.
COMMODITY_PRODUCERS = [
    "XLE", "XOP", "XME", "GDX", "GDXJ", "SLX", "MOO", "PICK", "URA",
    "LIT", "WOOD", "XLB", "REMX", "COPX", "SIL", "SILJ", "NLR", "IGE", "IXC",
]


def sample_metrics(
    close: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    window_months: int,
    start_date: pd.Timestamp,
    cost_bps: float,
) -> dict[str, dict]:
    end_date = start_date + pd.DateOffset(months=window_months) - pd.DateOffset(days=1)
    result = {}
    for label, long_only in (("long_flat", True), ("long_short", False)):
        positions = risk_parity_trend_positions(
            close,
            lookbacks=(3, 6, 12),
            target_vol=0.10,
            vol_window=12,
            cov_window=36,
            max_gross=2.0,
            periods_per_year=12.0,
            long_only=long_only,
        )
        net, held, turnover = portfolio_backtest_next_open(
            adjusted_open, positions, cost_bps
        )
        mask = (net.index >= start_date) & (net.index <= end_date) & net.notna()
        net = net.loc[mask]
        if len(net) < 6:
            return {}
        summary = summarize(
            net,
            held.loc[net.index].abs().sum(axis=1),
            turnover.loc[net.index],
            periods_per_year=12.0,
        )
        result[label] = summary

    # Equal-weight buy-and-hold on the same subset/window/execution.
    weights = pd.DataFrame(
        1.0 / close.shape[1],
        index=close.index,
        columns=close.columns,
    )
    bh_net, bh_held, bh_turn = portfolio_backtest_next_open(
        adjusted_open, weights, cost_bps
    )
    mask = (bh_net.index >= start_date) & (bh_net.index <= end_date) & bh_net.notna()
    result["buy_hold"] = summarize(
        bh_net.loc[mask],
        bh_held.loc[mask].abs().sum(axis=1),
        bh_turn.loc[mask],
        periods_per_year=12.0,
    )
    return result


def summarize_distribution(label: str, rows: list[dict]) -> None:
    if not rows:
        print(f"{label}: no samples")
        return
    frame = pd.DataFrame(rows)
    print(f"\n{label} ({len(frame)} simulations)")
    for metric in ("cagr", "sharpe", "max_drawdown"):
        values = frame[metric] * (100.0 if metric != "sharpe" else 1.0)
        print(
            f"  {metric:12s} median={values.median():7.2f} "
            f"p10={values.quantile(0.1):7.2f} p90={values.quantile(0.9):7.2f}"
        )
    print(
        f"  Sharpe > 0.7: {(frame['sharpe'] > 0.7).mean() * 100:.1f}%  "
        f"maxDD > -25%: {(frame['max_drawdown'] > -0.25).mean() * 100:.1f}%  "
        f"positive CAGR: {(frame['cagr'] > 0).mean() * 100:.1f}%"
    )
    if "beats_buyhold_sharpe" in frame:
        print(
            f"  beats buy&hold Sharpe: {frame['beats_buyhold_sharpe'].mean() * 100:.1f}%  "
            f"median Sharpe edge: {frame['sharpe_edge'].median():.2f}"
        )


def run_universe(
    label: str,
    symbols: list[str],
    simulations: int,
    seed: int,
    cost_bps: float,
    refresh: bool,
) -> None:
    close, adjusted_open = load_etf_universe(symbols, refresh=refresh)
    rng = np.random.default_rng(seed)
    # Valid return dates start once cov_window=36 + vol_window=12 have warmed up.
    probe = risk_parity_trend_positions(
        close,
        lookbacks=(3, 6, 12),
        target_vol=0.10,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
        long_only=True,
    )
    active_dates = close.index[probe.abs().sum(axis=1) > 0]
    first_active = active_dates[0]
    last_date = close.index[-1]
    print(
        f"\n=== {label}: {len(symbols)} ETFs, "
        f"active {first_active.date()}..{last_date.date()} ==="
    )
    rows: dict[str, list[dict]] = {"long_flat": [], "long_short": [], "buy_hold": []}
    for _ in range(simulations):
        size = int(rng.integers(4, min(10, len(symbols)) + 1)) if len(symbols) >= 4 else len(symbols)
        size = min(size, len(symbols))
        chosen = list(rng.choice(symbols, size=size, replace=False))
        window = int(rng.choice([24, 36, 48]))
        last_start = last_date - pd.DateOffset(months=window)
        if last_start <= first_active:
            continue
        # Sample a random calendar month index within the valid range.
        valid = close.index[(close.index >= first_active) & (close.index <= last_start)]
        if len(valid) == 0:
            continue
        start_date = valid[int(rng.integers(0, len(valid)))]
        metrics = sample_metrics(
            close[chosen],
            adjusted_open[chosen],
            window,
            start_date,
            cost_bps,
        )
        if not metrics:
            continue
        for key in ("long_flat", "long_short"):
            if key in metrics:
                row = dict(metrics[key])
                row["start"] = str(start_date.date())
                row["window"] = window
                row["n_assets"] = len(chosen)
                row["sharpe_edge"] = row["sharpe"] - metrics["buy_hold"]["sharpe"]
                row["beats_buyhold_sharpe"] = row["sharpe_edge"] > 0
                rows[key].append(row)
        if "buy_hold" in metrics:
            row = dict(metrics["buy_hold"])
            row["start"] = str(start_date.date())
            row["window"] = window
            row["n_assets"] = len(chosen)
            rows["buy_hold"].append(row)

    for key in ("long_flat", "long_short", "buy_hold"):
        summarize_distribution(key, rows[key])
    out = DATA_DIR / f"random_stress_{label.lower()}.csv"
    pd.DataFrame(rows["long_flat"]).to_csv(out, index=False)
    print(f"Saved {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulations", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--include-producers",
        action="store_true",
        help="also stress-test the unseen commodity-producer ETF universe",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_universe(
        "commodity_etfs",
        COMMODITY_ETFS,
        args.simulations,
        args.seed,
        args.cost_bps,
        args.refresh,
    )
    run_universe(
        "stock_etfs",
        STOCK_ETFS,
        args.simulations,
        args.seed + 1,
        args.cost_bps,
        args.refresh,
    )
    if args.include_producers:
        run_universe(
            "commodity_producers",
            COMMODITY_PRODUCERS,
            args.simulations,
            args.seed + 2,
            args.cost_bps,
            args.refresh,
        )
