"""Revised pair-trading research: sector pairs, slower turnover, gross vs net.

Changes vs v1:
- restrict to same-sector pairs (block cross-sector spurious correlations)
- filter spreads by AR(1) half-life and correlation
- hold pairs 21/63/126 trading days instead of forced monthly churn
- report gross-before-cost and 25 bps net
- test both spread reversion and spread momentum directions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_pairs import load_daily, pair_candidates
from research_smart_rebalance import EXPANDED_UNIVERSE

SECTOR_GROUPS = {
    "gold": ["NEM", "GOLD", "AEM", "KGC", "FNV", "WPM", "RGLD", "PAAS"],
    "energy": ["XOM", "CVX", "COP", "SLB", "HAL"],
    "banks": ["JPM", "BAC", "MS"],
    "consumer": ["PG", "KO", "WMT", "HD", "MCD", "COST", "DIS"],
    "health": ["JNJ", "PFE", "ABBV", "LLY"],
    "tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "INTC", "CSCO", "IBM"],
    "telecom": ["VZ", "T"],
    "industrials": ["CAT", "BA", "LMT", "DE"],
    "materials": ["FCX", "SCCO", "NUE", "LIN", "CF", "MOS"],
    "utilities": ["NEE", "DUK"],
}
SECTOR_OF = {
    ticker: sector
    for sector, tickers in SECTOR_GROUPS.items()
    for ticker in tickers
}


def simulate(
    symbols: list[str],
    open_returns: np.ndarray,
    candidates_by_date: dict[int, list[dict]],
    signal_dates: list[int],
    period_ends: list[int],
    *,
    top_k: int,
    entry_z: float,
    same_sector: bool,
    direction: float,
    cost_bps: float,
    max_half_life: float,
    min_corr: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """direction=+1 is spread reversion; direction=-1 is spread momentum."""
    n_assets = len(symbols)
    weights = np.zeros((len(open_returns), n_assets))
    for r, end in zip(signal_dates, period_ends):
        candidates = []
        for c in candidates_by_date.get(r, []):
            if c["corr"] < min_corr or c["half_life"] > max_half_life:
                continue
            if abs(c["z"]) < entry_z:
                continue
            if same_sector and SECTOR_OF[symbols[c["i"]]] != SECTOR_OF[symbols[c["j"]]]:
                continue
            candidates.append(c)
        selected = []
        used = set()
        for c in candidates:
            if c["i"] in used or c["j"] in used:
                continue
            selected.append(c)
            used.add(c["i"])
            used.add(c["j"])
            if len(selected) >= top_k:
                break
        if not selected:
            continue
        pair_weight = 1.0 / len(selected)
        w = np.zeros(n_assets)
        for c in selected:
            sign = direction * (-1.0 if c["z"] > 0 else 1.0)
            beta = c["beta"]
            w[c["i"]] += sign * pair_weight / (1.0 + beta)
            w[c["j"]] += -sign * beta * pair_weight / (1.0 + beta)
        start = r + 1
        stop = min(end, len(open_returns))
        if start < stop:
            weights[start:stop] = w
    gross = (weights * open_returns).sum(axis=1)
    previous = np.vstack([np.zeros((1, n_assets)), weights[:-1]])
    turnover = np.abs(weights - previous).sum(axis=1)
    net = gross - turnover * (cost_bps / 10_000.0)
    return pd.Series(net), pd.Series(np.abs(weights).sum(axis=1)), pd.Series(turnover)


def main(args: argparse.Namespace) -> None:
    closes, opens = load_daily(EXPANDED_UNIVERSE, refresh=args.refresh)
    symbols = list(closes.columns)
    logp = np.log(closes.to_numpy(dtype=float))
    open_returns = opens.to_numpy(dtype=float)[1:] / opens.to_numpy(dtype=float)[:-1] - 1.0
    dates = closes.index[:-1]
    T = len(logp)
    rows = []

    for formation in [int(x) for x in args.formations.split(",") if x.strip()]:
        base_dates = list(range(formation - 1, T - 1, args.rebalance))
        candidates_by_date = {
            r: pair_candidates(logp[r - formation + 1 : r + 1], 0.5, 0.0, 0.999)
            for r in base_dates
        }
        for hold in [int(x) for x in args.holds.split(",") if x.strip()]:
            if hold % args.rebalance != 0:
                continue
            signal_dates = [r for r in base_dates if (r - (formation - 1)) % hold == 0]
            period_ends = signal_dates[1:] + [len(open_returns)]
            for same_sector in (False, True):
                for direction in (-1.0, 1.0):
                    for top_k in [int(x) for x in args.top_k.split(",") if x.strip()]:
                        for entry_z in [float(x) for x in args.entry_z.split(",") if x.strip()]:
                            net, held, turnover = simulate(
                                symbols,
                                open_returns,
                                candidates_by_date,
                                signal_dates,
                                period_ends,
                                top_k=top_k,
                                entry_z=entry_z,
                                same_sector=same_sector,
                                direction=direction,
                                cost_bps=args.cost_bps,
                                max_half_life=args.max_half_life,
                                min_corr=args.min_corr,
                            )
                            net.index = dates
                            held.index = dates
                            turnover.index = dates
                            summary = summarize(
                                net, held, turnover, periods_per_year=252.0
                            )
                            gross_net, _, _ = simulate(
                                symbols,
                                open_returns,
                                candidates_by_date,
                                signal_dates,
                                period_ends,
                                top_k=top_k,
                                entry_z=entry_z,
                                same_sector=same_sector,
                                direction=direction,
                                cost_bps=0.0,
                                max_half_life=args.max_half_life,
                                min_corr=args.min_corr,
                            )
                            gross_summary = summarize(
                                gross_net, periods_per_year=252.0
                            )
                            summary.update(
                                {
                                    "formation": formation,
                                    "hold": hold,
                                    "same_sector": same_sector,
                                    "direction": direction,
                                    "top_k": top_k,
                                    "entry_z": entry_z,
                                    "gross_cagr": gross_summary["cagr"],
                                    "gross_sharpe": gross_summary["sharpe"],
                                }
                            )
                            rows.append(summary)
                            if summary["cagr"] > -0.02 or gross_summary["cagr"] > 0:
                                print(
                                    f"f={formation} h={hold:3d} sec={int(same_sector)} "
                                    f"dir={int(direction):+d} K={top_k:2d} z={entry_z:g} "
                                    f"netCAGR={summary['cagr'] * 100:6.2f}% "
                                    f"grossCAGR={gross_summary['cagr'] * 100:6.2f}% "
                                    f"Sh={summary['sharpe']:5.2f} "
                                    f"DD={summary['max_drawdown'] * 100:6.1f}% "
                                    f"turn={summary['turnover_per_year']:5.1f}/y"
                                )

    frame = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    print("\nTop 20 by net CAGR:")
    cols = [
        "formation", "hold", "same_sector", "direction", "top_k", "entry_z",
        "cagr", "gross_cagr", "sharpe", "max_drawdown", "turnover_per_year",
    ]
    print(frame.head(20)[cols].to_string(index=False))
    print("\nTop 10 by gross CAGR:")
    print(frame.sort_values("gross_cagr", ascending=False).head(10)[cols].to_string(index=False))
    if args.out:
        frame.to_csv(args.out, index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formations", default="252")
    parser.add_argument("--holds", default="21,63,126")
    parser.add_argument("--rebalance", type=int, default=21)
    parser.add_argument("--top-k", default="5,10")
    parser.add_argument("--entry-z", default="1.5,2,2.5")
    parser.add_argument("--min-corr", type=float, default=0.5)
    parser.add_argument("--max-half-life", type=float, default=60.0)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
