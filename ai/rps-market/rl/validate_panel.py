"""Confirm the two teachers transfer to unseen names/time.

1) Stock ranker trained on original 50 names -> evaluate on the 50 new unseen
   stocks, 2024-2026, top-12 momentum selection.
2) Commodity breakout rule (trained/validated on FRED 17 commodities) -> test on
   the 17 commodity ETFs, 2020-2026 next-open fills with 25 bps costs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backtest_market import print_summary, summarize
from market_data import fetch_stockanalysis_history
from market_panel import EXTRA_STOCKS
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from systematic_strategy import breakout_positions, portfolio_backtest_next_open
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


def load_extra_monthly(symbols: list[str]):
    frames = {}
    for ticker in symbols:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=ROOT / "data" / "market" / "stocks",
            kind="s",
        ).set_index("date")
        frames[ticker] = frame
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    adj = pd.DataFrame({t: f.loc[common, "adj_close"] for t, f in frames.items()}).dropna()
    adjusted_open = pd.DataFrame(
        {t: f.loc[common, "open"] * f.loc[common, "adj_close"] / f.loc[common, "close"]
         for t, f in frames.items()}
    ).dropna()
    return adj, adjusted_open


def check_unseen_stocks() -> None:
    artifact = json.loads((ROOT / "weights" / "stock_momentum_policy.json").read_text())
    model = Ranker(len(FEATURES), artifact["hidden"])
    model.load_state_dict(
        {k: torch.tensor(v) for k, v in artifact["state"].items()}
    )
    mean = np.asarray(artifact["feature_mean"])
    std = np.asarray(artifact["feature_std"])
    adj, adjusted_open = load_extra_monthly(EXTRA_STOCKS)
    symbols = list(adj.columns)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    test_dates = [d for d in dates if pd.Timestamp("2024-01-01") <= d <= pd.Timestamp("2026-12-31")]
    weights = make_weights(model, panels, test_dates, symbols, mean, std, 12)
    summary, returns = evaluate(
        weights, adjusted_open, "2024-01-01", "2026-12-31", 25.0
    )
    teacher_weights = pd.DataFrame(0.0, index=adj.index, columns=symbols)
    for date in test_dates:
        for ticker in teacher_selection(panels["ret_12"].loc[date], 12):
            teacher_weights.loc[date, ticker] = 1.0 / 12
    teacher, _ = evaluate(teacher_weights, adjusted_open, "2024-01-01", "2026-12-31", 25.0)
    ew = pd.DataFrame(1.0 / len(symbols), index=adj.index, columns=symbols)
    ew_summary, _ = evaluate(ew, adjusted_open, "2024-01-01", "2026-12-31", 25.0)
    print(f"unseen stocks={len(symbols)} dates={len(test_dates)} (2024-2026)")
    print_summary("ranker on unseen 50 stocks", summary, returns)
    print(
        f"teacher top12 on unseen: CAGR={teacher['cagr'] * 100:.2f}% "
        f"vol={teacher['vol'] * 100:.2f}% Sharpe={teacher['sharpe']:.2f} "
        f"maxDD={teacher['max_drawdown'] * 100:.1f}%"
    )
    print(
        f"EW unseen 50: CAGR={ew_summary['cagr'] * 100:.2f}% "
        f"vol={ew_summary['vol'] * 100:.2f}% Sharpe={ew_summary['sharpe']:.2f} "
        f"maxDD={ew_summary['max_drawdown'] * 100:.1f}%"
    )


def check_unseen_commodities() -> None:
    close, adjusted_open = load_etf_universe(COMMODITY_ETFS)
    positions = breakout_positions(
        close,
        lookbacks=(24,),
        target_vol=0.20,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, positions, 25.0)
    mask = (net.index >= pd.Timestamp("2020-01-01")) & net.notna()
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    print("\ncommodity breakout on 17 unseen commodity ETFs (2020-2026, 25 bps next-open)")
    print_summary("breakout 24m on commodity ETFs", summary, net)


if __name__ == "__main__":
    check_unseen_stocks()
    check_unseen_commodities()
