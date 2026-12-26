"""Research: P/E plus technical indicators on large-cap US stocks.

Point-in-time annual EPS comes from SEC XBRL filings; P/E uses split-adjusted
monthly close and as-filed diluted EPS. Indicators are monthly price/return
signals. Trades fill at next month's open with costs. Not investment advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import DATA_DIR, print_summary, summarize
from market_data import fetch_stockanalysis_history
from sec_fundamentals import annual_fundamentals
from stage0_tradable import load_etf_universe
from systematic_strategy import (
    portfolio_backtest_next_open,
    risk_parity_positions_from_signal,
)

STOCK_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "BAC",
    "JNJ", "PFE", "XOM", "CVX", "PG", "KO", "WMT", "HD", "MCD",
    "CAT", "BA", "VZ", "T", "CSCO", "INTC", "IBM", "DIS",
]
STOCK_CACHE = DATA_DIR / "stocks"


def load_stock_prices(tickers: list[str], refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_close = {}
    adj_close = {}
    adj_open = {}
    for ticker in tickers:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=STOCK_CACHE,
            refresh=refresh,
            kind="s",
        )
        frame = frame.set_index("date")
        raw_close[ticker] = frame["close"]
        adj_close[ticker] = frame["adj_close"]
        adj_open[ticker] = frame["open"] * frame["adj_close"] / frame["close"]
    common = sorted(
        set.intersection(*(set(series.index) for series in raw_close.values()))
    )
    return (
        pd.DataFrame(raw_close).loc[common].dropna(),
        pd.DataFrame(adj_close).loc[common].dropna(),
        pd.DataFrame(adj_open).loc[common].dropna(),
    )


def build_pe(raw_close: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    pe = pd.DataFrame(np.nan, index=raw_close.index, columns=raw_close.columns)
    missing = []
    for ticker in raw_close.columns:
        try:
            facts = annual_fundamentals(ticker)
        except Exception as exc:
            missing.append(f"{ticker}:{exc}")
            continue
        facts = facts[["available", "adj_eps"]].sort_values("available")
        rows = pd.DataFrame({"date": raw_close.index})
        merged = pd.merge_asof(
            rows,
            facts,
            left_on="date",
            right_on="available",
            direction="backward",
        )
        eps = pd.Series(merged["adj_eps"].to_numpy(), index=raw_close.index)
        price = raw_close[ticker]
        pe[ticker] = np.where(eps > 0, price / eps, np.nan)
    return pe, missing


def rsi(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def indicators(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    mom12 = close / close.shift(12) - 1.0
    mom6 = close / close.shift(6) - 1.0
    ma10 = close > close.rolling(10).mean()
    ma12 = close > close.rolling(12).mean()
    breakout12 = close >= close.shift(1).rolling(12).max()
    rsi14 = rsi(close, 14)
    return {
        "mom12>0": mom12 > 0,
        "mom6>0": mom6 > 0,
        "px>ma10": ma10,
        "px>ma12": ma12,
        "brk12": breakout12,
        "rsi<70": rsi14 < 70,
        "rsi>30": rsi14 > 30,
        "rsi>50": rsi14 > 50,
        "rsi<50": rsi14 < 50,
        "mom12": mom12,
    }


def select_top(
    pe: pd.DataFrame,
    eligible: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    signal = pd.DataFrame(0.0, index=pe.index, columns=pe.columns)
    rank = pe.where(eligible & pe.notna() & (pe > 0)).rank(axis=1, method="first")
    chosen = rank <= top_n
    signal[chosen] = 1.0
    return signal


def run_strategy(
    close: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    start: str = "2020-01-01",
    end: str = "2026-12-31",
    cost_bps: float = 25.0,
    target_vol: float = 0.20,
) -> tuple[dict, pd.Series]:
    positions = risk_parity_positions_from_signal(
        close,
        signal,
        target_vol=target_vol,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    net, held, turnover = portfolio_backtest_next_open(
        adjusted_open, positions, cost_bps
    )
    mask = (
        (net.index >= pd.Timestamp(start))
        & (net.index <= pd.Timestamp(end))
        & net.notna()
    )
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return summary, net


def fmt(label: str, summary: dict) -> None:
    print(
        f"{label:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"turn={summary['turnover_per_year']:5.1f}/y"
    )


def main(args: argparse.Namespace) -> None:
    raw_close, close, adjusted_open = load_stock_prices(
        STOCK_UNIVERSE, refresh=args.refresh
    )
    pe, missing = build_pe(raw_close)
    if missing:
        print("missing fundamentals:", missing)
    ind = indicators(close)
    print(
        f"stocks={len(close.columns)} prices={close.index.min().date()}..{close.index.max().date()} "
        f"pe coverage={pe.notna().mean().mean() * 100:.1f}%"
    )

    # Baselines.
    spy_close, spy_open = load_etf_universe(["SPY"])
    spy_close = spy_close.reindex(close.index).ffill()
    spy_open = spy_open.reindex(close.index).ffill()
    spy_summary, _ = run_strategy(
        spy_close,
        spy_open,
        pd.DataFrame(1.0, index=spy_close.index, columns=["SPY"]),
        start=args.start,
        end=args.end,
        cost_bps=args.cost_bps,
        target_vol=args.target_vol,
    )
    fmt("SPY buy&hold", spy_summary)

    ew_positions = pd.DataFrame(
        1.0 / close.shape[1], index=close.index, columns=close.columns
    )
    ew_net, ew_held, ew_turn = portfolio_backtest_next_open(
        adjusted_open, ew_positions, args.cost_bps
    )
    ew_mask = (
        (ew_net.index >= pd.Timestamp(args.start))
        & (ew_net.index <= pd.Timestamp(args.end))
        & ew_net.notna()
    )
    ew_summary = summarize(
        ew_net.loc[ew_mask],
        ew_held.loc[ew_net.index[ew_mask]].abs().sum(axis=1),
        ew_turn.loc[ew_net.index[ew_mask]],
        periods_per_year=12.0,
    )
    fmt("universe equal-weight buyhold", ew_summary)

    # P/E-only and P/E + indicator strategy grid.
    base_eligible = pd.DataFrame(True, index=pe.index, columns=pe.columns)
    for top_n in (int(x) for x in args.top_n.split(",") if x.strip()):
        print(f"\n--- top N={top_n} ---")
        variants: list[tuple[str, pd.DataFrame]] = [
            ("P/E cheapest only", select_top(pe, base_eligible, top_n)),
            ("momentum12 only", select_top(-ind["mom12"], base_eligible, top_n)),
        ]
        for name in ("mom12>0", "mom6>0", "px>ma10", "px>ma12", "brk12", "rsi<70", "rsi>30", "rsi>50", "rsi<50"):
            eligible = base_eligible & ind[name]
            variants.append(
                (f"P/E + {name}", select_top(pe, eligible, top_n))
            )
        # Composite: cheap + positive 12m momentum + breakout.
        comp = base_eligible & ind["mom12>0"] & ind["brk12"]
        variants.append(("P/E + mom12>0 + brk12", select_top(pe, comp, top_n)))
        for label, signal in variants:
            summary, net = run_strategy(
                close,
                adjusted_open,
                signal,
                start=args.start,
                end=args.end,
                cost_bps=args.cost_bps,
                target_vol=args.target_vol,
            )
            fmt(label, summary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", default="5,8,10")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--target-vol", type=float, default=0.20)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
