"""Research: expanded equal-weight stock universe + smart rebalancing rules.

Adds gold/silver miners and other resource/defensive sectors to the original
large-cap set, then compares equal-weight buy-and-hold against rebalancing
variants: trend/momentum filters, top-N concentration, inverse-vol weighting,
gold-miner sleeve weights, and point-in-time P/E filters.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_fundamentals import (
    STOCK_UNIVERSE,
    build_pe,
    indicators,
    load_stock_prices,
)
from systematic_strategy import portfolio_backtest_next_open

GOLD_MINERS = ["NEM", "GOLD", "AEM", "KGC", "FNV", "WPM", "RGLD", "PAAS"]
NEW_STOCKS = GOLD_MINERS + [
    "COP", "SLB", "HAL", "FCX", "SCCO", "NUE", "LIN", "CF", "MOS", "DE",
    "LLY", "ABBV", "COST", "LMT", "MS", "NEE", "DUK",
]
EXPANDED_UNIVERSE = STOCK_UNIVERSE + NEW_STOCKS


def equal_weight(signal: pd.DataFrame) -> pd.DataFrame:
    counts = signal.sum(axis=1).replace(0.0, np.nan)
    return signal.div(counts, axis=0).fillna(0.0)


def top_n_signal(values: pd.DataFrame, n: int) -> pd.DataFrame:
    rank = values.where(values.notna()).rank(axis=1, ascending=False, method="first")
    return (rank <= n).astype(float).fillna(0.0)


def run_weights(
    adjusted_open: pd.DataFrame,
    weights: pd.DataFrame,
    label: str,
    start: str,
    end: str,
    cost_bps: float,
) -> tuple[dict, pd.Series]:
    net, held, turnover = portfolio_backtest_next_open(
        adjusted_open, weights, cost_bps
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
    print(
        f"{label:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"turn={summary['turnover_per_year']:5.1f}/y"
    )
    return summary, net


def main(args: argparse.Namespace) -> None:
    raw, close, adjusted_open = load_stock_prices(EXPANDED_UNIVERSE, refresh=args.refresh)
    pe, missing = build_pe(raw)
    ind = indicators(close)
    print(
        f"universe={len(close.columns)} stocks, prices={close.index.min().date()}.."
        f"{close.index.max().date()}, missing PE={len(missing)}"
    )
    print("missing PE:", missing)

    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    strategies: dict[str, pd.DataFrame] = {}

    strategies["EW core25"] = equal_weight(
        pd.DataFrame(1.0, index=close.index, columns=STOCK_UNIVERSE)
        .reindex(columns=close.columns, fill_value=0.0)
    )
    strategies["EW expanded 50"] = equal_weight(ones)
    ex_gold = [c for c in close.columns if c not in GOLD_MINERS]
    strategies["EW expanded ex-gold"] = equal_weight(
        pd.DataFrame(1.0, index=close.index, columns=ex_gold)
    )
    gold_signal = pd.DataFrame(
        {c: 1.0 for c in close.columns if c in GOLD_MINERS},
        index=close.index,
    )
    non_gold_signal = ones[ex_gold]
    for gold_pct in (0.10, 0.20):
        w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        w[GOLD_MINERS] = equal_weight(gold_signal)[GOLD_MINERS] * gold_pct
        w[ex_gold] = equal_weight(non_gold_signal) * (1.0 - gold_pct)
        strategies[f"EW 50 + gold {gold_pct:.0%}"] = w

    # Smart rebalancing filters on equal-weight universe.
    for name in ("mom12>0", "mom6>0", "px>ma10", "px>ma12", "brk12", "rsi>30", "rsi<70", "rsi<50"):
        eligible = ind[name].reindex(close.index).fillna(False)
        strategies[f"EW + {name}"] = equal_weight(eligible.astype(float))
    strategies["EW + mom12&pxma12"] = equal_weight(
        (ind["mom12>0"] & ind["px>ma12"]).astype(float)
    )
    strategies["EW + mom12&rsi>30"] = equal_weight(
        (ind["mom12>0"] & ind["rsi>30"]).astype(float)
    )
    strategies["EW + pxma12&rsi>30"] = equal_weight(
        (ind["px>ma12"] & ind["rsi>30"]).astype(float)
    )
    strategies["EW top half mom12"] = equal_weight(
        ind["mom12"].gt(ind["mom12"].median(axis=1), axis=0).astype(float)
    )
    for n in (10, 20, 30):
        strategies[f"EW top {n} mom12"] = equal_weight(top_n_signal(ind["mom12"], n))

    # Inverse-vol weighting (no leverage).
    vol12 = close.pct_change().rolling(12).std().replace(0.0, np.nan)
    inv = (1.0 / vol12).where(vol12.notna())
    inv = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    strategies["inverse-vol all"] = inv
    strategies["inverse-vol + pxma12"] = inv.mul(ind["px>ma12"]).pipe(
        lambda frame: frame.div(frame.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    )

    # P/E smart rebalancing: available positive P/E only.
    pos_pe = pe.where(pe > 0)
    pe_mean = pos_pe.rank(axis=1, pct=True)
    strategies["EW cheapest half PE"] = equal_weight((pe_mean <= 0.5).astype(float))
    strategies["EW cheapest third PE"] = equal_weight((pe_mean <= 1 / 3).astype(float))
    for n in (10, 20):
        strategies[f"EW cheapest {n} PE"] = equal_weight(
            top_n_signal(-pe.where(pe > 0), n)
        )
    pe_mom = pe.where(pe > 0).rank(axis=1, pct=True) + ind["mom12"].rank(axis=1, pct=True)
    strategies["EW rank PE+mom12 top 20"] = equal_weight(
        top_n_signal(-pe_mom, 20)
    )
    strategies["EW PE half + px>ma12"] = equal_weight(
        ((pe_mean <= 0.5) & ind["px>ma12"]).astype(float)
    )
    strategies["EW PE half + mom12>0"] = equal_weight(
        ((pe_mean <= 0.5) & ind["mom12>0"]).astype(float)
    )
    strategies["EW PE cheapest 20 + px>ma12"] = equal_weight(
        ((top_n_signal(-pe.where(pe > 0), 20) > 0) & ind["px>ma12"]).astype(float)
    )

    rows = []
    for label, weights in strategies.items():
        summary, _ = run_weights(
            adjusted_open, weights, label, args.start, args.end, args.cost_bps
        )
        summary["name"] = label
        rows.append(summary)

    frame = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    print("\nTop 15 by CAGR:")
    for _, row in frame.head(15).iterrows():
        print(
            f"  {row['name']:32s} CAGR={row['cagr'] * 100:6.2f}% "
            f"Sharpe={row['sharpe']:4.2f} DD={row['max_drawdown'] * 100:6.1f}%"
        )

    print("\nSubperiod checks for top 5:")
    for label in frame.head(5)["name"]:
        weights = strategies[label]
        for start, end in ((args.start, "2022-12-31"), ("2023-01-01", args.end)):
            summary, _ = run_weights(
                adjusted_open,
                weights,
                f"{label} [{start[:4]}-{end[:4]}]",
                start,
                end,
                args.cost_bps,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
