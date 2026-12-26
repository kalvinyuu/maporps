"""Stage 0: test the systematic method on tradable commodity/stock ETFs.

Data: stockanalysis.com free monthly history (10 years), adjusted close and
adjusted open. Primary execution test:
- close: signal at close t, position earns close t -> close t+1 (optimistic).
- next_open: signal at close t, trade at open t+1, hold to open t+2 (no
  same-close fill).
Costs are stressed at 10/25/50 bps per side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest_market import DATA_DIR, print_summary, summarize
from market_data import fetch_stockanalysis_history
from systematic_strategy import (
    portfolio_backtest,
    portfolio_backtest_next_open,
    risk_parity_trend_positions,
)

ROOT = Path(__file__).resolve().parents[1]
ETF_CACHE = DATA_DIR / "etf"

COMMODITY_ETFS = [
    "DBC", "GSG", "GLD", "SLV", "USO", "BNO", "UNG", "DBA",
    "CORN", "WEAT", "CANE", "PPLT", "PALL", "DBB", "DBO", "DBE", "DBP",
]
STOCK_ETFS = ["SPY", "QQQ", "DIA", "IWM"]


def load_etf_universe(symbols: list[str], refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = {}
    for symbol in symbols:
        frame = fetch_stockanalysis_history(
            symbol,
            period="Monthly",
            range_="10Y",
            cache_dir=ETF_CACHE,
            refresh=refresh,
        )
        frames[symbol] = frame.set_index("date")
    common = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    close = {}
    adjusted_open = {}
    for symbol, frame in frames.items():
        indexed = frame.loc[common]
        close[symbol] = indexed["adj_close"]
        # Apply the same adjusted-close factor to the raw monthly open.
        adjusted_open[symbol] = indexed["open"] * indexed["adj_close"] / indexed["close"]
    close_df = pd.DataFrame(close).dropna()
    open_df = pd.DataFrame(adjusted_open).loc[close_df.index]
    return close_df, open_df


def evaluate(
    close: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    *,
    start_date: str,
    cost_bps: float,
    execution: str,
    long_only: bool,
) -> tuple[dict, pd.Series]:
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
    if execution == "next_open":
        net, held, turnover = portfolio_backtest_next_open(
            adjusted_open, positions, cost_bps
        )
    else:
        net, held, turnover = portfolio_backtest(close, positions, cost_bps)
    mask = (net.index >= pd.Timestamp(start_date)) & net.notna()
    net = net.loc[mask]
    held = held.loc[mask]
    turnover = turnover.loc[mask]
    summary = summarize(
        net,
        held.abs().sum(axis=1),
        turnover,
        periods_per_year=12.0,
    )
    return summary, net


def buy_hold_returns(
    close: pd.DataFrame, start_date: str, cost_bps: float = 0.0
) -> pd.Series:
    returns = close.pct_change().fillna(0.0)
    weights = pd.DataFrame(1.0 / close.shape[1], index=close.index, columns=close.columns)
    turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    net = (weights.shift(1).fillna(0.0) * returns).sum(axis=1) - turnover * (
        cost_bps / 10_000.0
    )
    return net[net.index >= pd.Timestamp(start_date)]


def run_universe(
    label: str,
    symbols: list[str],
    *,
    start_date: str,
    costs: list[float],
    refresh: bool,
) -> list[dict]:
    close, adjusted_open = load_etf_universe(symbols, refresh=refresh)
    print(
        f"\n=== {label}: {len(symbols)} ETFs, "
        f"{close.index.min().date()}..{close.index.max().date()} ==="
    )
    baseline = buy_hold_returns(close, start_date)
    baseline_summary = summarize(baseline, periods_per_year=12.0)
    print(
        f"buy&hold equal-weight baseline: CAGR={baseline_summary['cagr'] * 100:.2f}% "
        f"vol={baseline_summary['vol'] * 100:.2f}% Sharpe={baseline_summary['sharpe']:.2f} "
        f"maxDD={baseline_summary['max_drawdown'] * 100:.1f}%"
    )

    rows = []
    for execution in ("close", "next_open"):
        for long_only in (False, True):
            for cost in costs:
                summary, net = evaluate(
                    close,
                    adjusted_open,
                    start_date=start_date,
                    cost_bps=cost,
                    execution=execution,
                    long_only=long_only,
                )
                mode = "L/flat" if long_only else "L/S"
                print(
                    f"{execution:9s} {mode:6s} cost={cost:4.0f}bps | "
                    f"CAGR={summary['cagr'] * 100:6.2f}% "
                    f"vol={summary['vol'] * 100:5.2f}% "
                    f"Sharpe={summary['sharpe']:5.2f} "
                    f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
                    f"turn={summary['turnover_per_year']:4.1f}/y"
                )
                rows.append(
                    {
                        "universe": label,
                        "execution": execution,
                        "mode": mode,
                        "cost_bps": cost,
                        **summary,
                    }
                )
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--costs", default="10,25,50")
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    costs = [float(part) for part in args.costs.split(",") if part.strip()]
    rows = []
    rows.extend(
        run_universe(
            "commodity_etfs",
            COMMODITY_ETFS,
            start_date=args.start,
            costs=costs,
            refresh=args.refresh,
        )
    )
    rows.extend(
        run_universe(
            "stock_etfs",
            STOCK_ETFS,
            start_date=args.start,
            costs=costs,
            refresh=args.refresh,
        )
    )
    out = DATA_DIR / "stage0_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved results to {out}")
