"""Evaluate stock strategies on the expanded wider-market panel.

- US: 300 long-history S&P 500 names, monthly 10y (common 2017-07..2026-12)
- UK: 19 usable FTSE 100 names from Alpha Vantage quota (common 2019-07..2026-11)
Strategies: equal-weight buyhold, top-N 12m momentum, and the ranker trained on
the 100-stock US panel evaluated on 300 names.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backtest_market import summarize
from market_data import load_ohlc_csv
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import (
    FEATURES,
    Ranker,
    build_panels,
    evaluate,
    make_weights,
    teacher_selection,
    valid_dates,
)

ROOT = Path(__file__).resolve().parents[1]


def load_monthly_panel(paths: dict[str, Path], drop_last_partial: bool = False):
    frames = {}
    for name, path in paths.items():
        try:
            df = load_ohlc_csv(path).set_index("date")
        except Exception:
            continue
        if len(df) < 24:
            continue
        df.index = df.index.to_period("M")
        df = df[~df.index.duplicated(keep="last")]
        frames[name] = df
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    if drop_last_partial and common:
        common = common[:-1]
    adj = pd.DataFrame({n: f.loc[common, "adj_close"] for n, f in frames.items()}).dropna()
    adjusted_open = pd.DataFrame(
        {n: f.loc[common, "open"] * f.loc[common, "adj_close"] / f.loc[common, "close"]
         for n, f in frames.items()}
    ).dropna()
    normal_open = pd.DataFrame({n: f.loc[common, "open"] for n, f in frames.items()}).dropna()
    return adj, adjusted_open, normal_open


def ew_weights(adj: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(1.0 / adj.shape[1], index=adj.index, columns=adj.columns)


def momentum_weights(adj: pd.DataFrame, top_n: int, lookback: int = 12) -> pd.DataFrame:
    ret = adj / adj.shift(lookback) - 1.0
    w = pd.DataFrame(0.0, index=adj.index, columns=adj.columns)
    for date in adj.index:
        top = ret.loc[date].dropna().sort_values(ascending=False).head(top_n)
        if len(top):
            w.loc[date, top.index] = 1.0 / len(top)
    return w


def eval_weights(
    adj: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    weights: pd.DataFrame,
    start: pd.Period,
    end: pd.Period,
    label: str,
) -> dict:
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, 25.0)
    mask = (net.index >= start) & (net.index <= end) & net.notna()
    summary = summarize(
        net.loc[mask],
        held.loc[net.index[mask]].abs().sum(axis=1),
        turnover.loc[net.index[mask]],
        periods_per_year=12.0,
    )
    print(
        f"{label:36s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"turn={summary['turnover_per_year']:4.1f}/y"
    )
    return summary


def run_us(refresh: bool = False) -> None:
    tickers = json.loads((ROOT / "data/market/panel/us300_tickers.json").read_text())
    cache = ROOT / "data/market/stocks"
    adj, adjusted_open, _ = load_monthly_panel(
        {t: cache / f"{t}_monthly.csv" for t in tickers}
    )
    print(
        f"\nUS wider panel: {adj.shape[1]} names, "
        f"{adj.index.min()}..{adj.index.max()}"
    )
    start = pd.Period("2018-08", "M")
    end = adj.index[-1]
    eval_weights(adj, adjusted_open, ew_weights(adj), start, end, "US300 EW buyhold")
    for n in (12, 20, 30, 50):
        eval_weights(
            adj, adjusted_open, momentum_weights(adj, n), start, end,
            f"US300 top{n} 12m momentum",
        )

    # Trained on 100-name panel, applied to the 300-name panel (top12 by score).
    artifact = json.loads(
        (ROOT / "weights/stock_momentum_policy_wide.json").read_text()
    )
    model = Ranker(len(FEATURES), artifact["hidden"])
    model.load_state_dict(
        {k: torch.tensor(v) for k, v in artifact["state"].items()}
    )
    mean = np.asarray(artifact["feature_mean"])
    std = np.asarray(artifact["feature_std"])
    symbols = list(adj.columns)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    model_weights = make_weights(model, panels, dates, symbols, mean, std, 12)
    eval_weights(
        adj, adjusted_open, model_weights, start, end,
        "US300 trained ranker (top12)",
    )
    # Recent test slice for all rules.
    print("\nUS recent 2024-2026:")
    recent_start = pd.Period("2024-01", "M")
    recent_end = adj.index[-1]
    eval_weights(adj, adjusted_open, ew_weights(adj), recent_start, recent_end, "US300 EW buyhold")
    for n in (12, 20, 30):
        eval_weights(
            adj, adjusted_open, momentum_weights(adj, n), recent_start, recent_end,
            f"US300 top{n} 12m momentum",
        )
    eval_weights(
        adj, adjusted_open, model_weights, recent_start, recent_end,
        "US300 trained ranker (top12)",
    )


def run_uk() -> None:
    frames = {
        p.name.replace(".LON_monthly.csv", ""): p
        for p in sorted((ROOT / "data/market/stocks_global").glob("*_monthly.csv"))
    }
    # Drop the tiny two-row AMC sample; require common history.
    adj, adjusted_open, _ = load_monthly_panel(frames, drop_last_partial=True)
    print(
        f"\nUK panel (partial, 20 fetched -> {adj.shape[1]} usable): "
        f"{adj.index.min()}..{adj.index.max()}"
    )
    start = pd.Period("2020-08", "M")
    end = adj.index[-1]
    eval_weights(adj, adjusted_open, ew_weights(adj), start, end, "UK19 EW buyhold")
    for n in (3, 5, 8):
        eval_weights(
            adj, adjusted_open, momentum_weights(adj, n), start, end,
            f"UK19 top{n} 12m momentum",
        )
    recent_start = pd.Period("2024-01", "M")
    print("\nUK recent 2024-2026:")
    eval_weights(adj, adjusted_open, ew_weights(adj), recent_start, end, "UK19 EW buyhold")
    for n in (3, 5, 8):
        eval_weights(
            adj, adjusted_open, momentum_weights(adj, n), recent_start, end,
            f"UK19 top{n} 12m momentum",
        )


if __name__ == "__main__":
    run_us()
    run_uk()
