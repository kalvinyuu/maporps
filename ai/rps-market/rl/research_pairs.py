"""Research: market-neutral pair trading on expanded 50-stock universe.

Daily adjusted prices, monthly rebalance, rolling formation window. At each
close t: rank correlated pairs by current spread z-score (formation hedge ratio
+ mean reversion half-life filters), enter top K unique-stock pairs at next
open, hold 1 rebalance period, pay 25 bps/side. Not investment advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import fetch_stockanalysis_history
from research_smart_rebalance import EXPANDED_UNIVERSE

DAILY_CACHE = Path(__file__).resolve().parents[1] / "data" / "market" / "stocks_daily"


def load_daily(symbols: list[str], refresh: bool = False):
    frames = {}
    for ticker in symbols:
        f = fetch_stockanalysis_history(
            ticker,
            period="Daily",
            range_="10Y",
            cache_dir=DAILY_CACHE,
            refresh=refresh,
            kind="s",
        )
        frames[ticker] = f.set_index("date")[["open", "close", "adj_close"]]
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    opens = pd.DataFrame(
        {t: f.loc[common, "open"] * f.loc[common, "adj_close"] / f.loc[common, "close"]
         for t, f in frames.items()}
    ).dropna()
    closes = pd.DataFrame(
        {t: f.loc[common, "adj_close"] for t, f in frames.items()}
    ).dropna()
    common = opens.index.intersection(closes.index)
    return closes.loc[common], opens.loc[common]


def pair_candidates(
    logp_window: np.ndarray,
    min_corr: float,
    min_phi: float,
    max_phi: float,
) -> list[dict]:
    """Compute pair hedge ratio, current spread z and AR(1) half-life."""
    returns = np.diff(logp_window, axis=0)
    corr = np.corrcoef(returns, rowvar=False)
    levels_cov = np.cov(logp_window, rowvar=False)
    means = logp_window.mean(axis=0)
    n = logp_window.shape[1]
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if corr[i, j] < min_corr:
                continue
            var_j = levels_cov[j, j]
            if var_j <= 0:
                continue
            beta = levels_cov[i, j] / var_j
            if not (0.05 < beta < 8.0):
                continue
            alpha = means[i] - beta * means[j]
            spread = logp_window[:, i] - alpha - beta * logp_window[:, j]
            std = float(spread.std(ddof=1))
            if std <= 1e-12:
                continue
            lag = spread[:-1]
            nxt = spread[1:]
            var_lag = float(np.var(lag))
            if var_lag <= 0:
                continue
            phi = float(np.cov(lag, nxt, ddof=1)[0, 1] / var_lag)
            if not (min_phi < phi < max_phi):
                continue
            half_life = -np.log(2.0) / np.log(phi) if 0 < phi < 1 else np.inf
            z = (spread[-1] - spread.mean()) / std
            rows.append(
                {
                    "i": i,
                    "j": j,
                    "beta": float(beta),
                    "z": float(z),
                    "phi": phi,
                    "corr": float(corr[i, j]),
                    "half_life": float(half_life),
                }
            )
    rows.sort(key=lambda row: abs(row["z"]), reverse=True)
    return rows


def simulate_pairs(
    n_assets: int,
    open_returns: np.ndarray,
    candidates_by_date: dict[int, list[dict]],
    signal_dates: list[int],
    period_ends: list[int],
    *,
    top_k: int,
    entry_z: float,
    unique_assets: bool,
    cost_bps: float,
    max_half_life: float | None,
    direction: float = -1.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    weights = np.zeros((len(open_returns), n_assets), dtype=float)
    for r, end in zip(signal_dates, period_ends):
        candidates = candidates_by_date.get(r, [])
        if max_half_life is not None:
            candidates = [c for c in candidates if c["half_life"] <= max_half_life]
        if entry_z > 0:
            candidates = [c for c in candidates if abs(c["z"]) >= entry_z]
        selected = []
        used = set()
        for c in candidates:
            if unique_assets and (c["i"] in used or c["j"] in used):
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
    # Each row of open_returns is open t -> open t+1.
    gross = (weights * open_returns).sum(axis=1)
    previous = np.vstack([np.zeros((1, n_assets)), weights[:-1]])
    turnover = np.abs(weights - previous).sum(axis=1)
    net = gross - turnover * (cost_bps / 10_000.0)
    held = np.abs(weights).sum(axis=1)
    return pd.Series(net), pd.Series(held), pd.Series(turnover)


def main(args: argparse.Namespace) -> None:
    closes, opens = load_daily(EXPANDED_UNIVERSE, refresh=args.refresh)
    symbols = list(closes.columns)
    logp = np.log(closes.to_numpy(dtype=float))
    open_returns = (opens.to_numpy(dtype=float)[1:] / opens.to_numpy(dtype=float)[:-1] - 1.0)
    dates = closes.index[:-1]
    T = len(logp)

    results = []
    for formation in [int(x) for x in args.formations.split(",") if x.strip()]:
        min_corr = float(args.min_corr)
        min_phi = float(args.min_phi)
        max_phi = float(args.max_phi)
        signal_dates = list(range(formation - 1, T - 1, args.rebalance))
        if not signal_dates:
            continue
        candidates_by_date = {}
        for r in signal_dates:
            candidates_by_date[r] = pair_candidates(
                logp[r - formation + 1 : r + 1], min_corr, min_phi, max_phi
            )
        period_ends = signal_dates[1:] + [len(open_returns)]
        for top_k in [int(x) for x in args.top_k.split(",") if x.strip()]:
            for entry_z in [float(x) for x in args.entry_z.split(",") if x.strip()]:
                net, held, turnover = simulate_pairs(
                    len(symbols),
                    open_returns,
                    candidates_by_date,
                    signal_dates,
                    period_ends,
                    top_k=top_k,
                    entry_z=entry_z,
                    unique_assets=args.unique_assets,
                    cost_bps=args.cost_bps,
                    max_half_life=args.max_half_life,
                    direction=args.direction,
                )
                net.index = dates
                held.index = dates
                turnover.index = dates
                summary = summarize(
                    net, held, turnover, periods_per_year=252.0
                )
                summary["name"] = f"f{formation} K{top_k} z{entry_z:g}"
                summary["formation"] = formation
                summary["top_k"] = top_k
                summary["entry_z"] = entry_z
                summary["direction"] = args.direction
                results.append(summary)
                print(
                    f"f={formation:3d} K={top_k:2d} z={entry_z:4.1f} "
                    f"CAGR={summary['cagr'] * 100:6.2f}% "
                    f"vol={summary['vol'] * 100:5.2f}% "
                    f"Sharpe={summary['sharpe']:5.2f} "
                    f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
                    f"turn={summary['turnover_per_year']:6.1f}/y"
                )
    frame = pd.DataFrame(results).sort_values("cagr", ascending=False)
    print("\nTop 10 by CAGR:")
    print(frame.head(10)[["name", "cagr", "vol", "sharpe", "max_drawdown"]].to_string(index=False))
    if args.out:
        frame.to_csv(args.out, index=False)
        print("saved", args.out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formations", default="126,252")
    parser.add_argument("--top-k", default="5,10,20")
    parser.add_argument("--entry-z", default="0,1,1.5,2")
    parser.add_argument("--min-corr", type=float, default=0.5)
    parser.add_argument("--min-phi", type=float, default=0.0)
    parser.add_argument("--max-phi", type=float, default=0.995)
    parser.add_argument("--max-half-life", type=float, default=120.0)
    parser.add_argument("--rebalance", type=int, default=21)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--unique-assets", action="store_true")
    parser.add_argument(
        "--direction", type=float, default=1.0,
        help="+1 = spread reversion, -1 = spread momentum",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
