"""Simple rule-based multi-asset trend portfolio (no trained meta-allocator).

Sleeves:
- commodity breakout (17 commodity ETFs, 24m breakout, risk parity, 20% vol)
- US300 top20 12m momentum equal weight
- liquid crypto trend (BTC/ETH long/flat on 12m time-series momentum)

All sleeves use next-open monthly fills and 25 bps/side internal costs.
Allocation across sleeves is walk-forward: inverse-vol weights from trailing
sleeve returns only, optionally scaled to a 12% or 15% portfolio vol target.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_point_in_time import (
    load_components,
    load_pit_panel,
    membership_matrix,
    run_backtest as run_pit_backtest,
)
from research_stock_robustness import momentum_weights
from research_wider_market import load_monthly_panel
from stage0_tradable import COMMODITY_ETFS
from systematic_strategy import breakout_positions, portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0
CRYPTO = ["BTCUSDT", "ETHUSDT"]
BONDS = ["TLT", "IEF"]


def load_etf_monthly(symbols: list[str]):
    frames = {}
    for symbol in symbols:
        path = ROOT / "data/market/etf" / f"{symbol}_monthly.csv"
        if not path.exists():
            continue
        frame = load_ohlc_csv(path).set_index("date")
        frame.index = frame.index.to_period("M")
        frame = frame[~frame.index.duplicated(keep="last")]
        frames[symbol] = frame
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    adj_close = pd.DataFrame(
        {s: f.loc[common, "adj_close"] for s, f in frames.items()}
    ).dropna()
    adj_open = pd.DataFrame(
        {
            s: f.loc[common, "open"] * f.loc[common, "adj_close"] / f.loc[common, "close"]
            for s, f in frames.items()
        }
    ).dropna()
    return adj_close, adj_open


def load_crypto_monthly(symbols: list[str]):
    closes, opens = {}, {}
    for symbol in symbols:
        path = ROOT / "data/market" / f"{symbol}_1d.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        period = frame.index.to_period("M")
        close = frame["close"].groupby(period).last()
        open_ = frame["open"].groupby(period).first()
        closes[symbol] = close
        opens[symbol] = open_
    close_df = pd.DataFrame(closes)
    open_df = pd.DataFrame(opens).reindex(close_df.index)
    valid = close_df.notna().all(axis=1)
    return close_df.loc[valid], open_df.loc[valid]


def sleeve_returns(stock_universe: str = "pit") -> tuple[pd.DataFrame, dict[str, object]]:
    commodity_close, commodity_open = load_etf_monthly(COMMODITY_ETFS)
    commodity_positions = breakout_positions(
        commodity_close,
        lookbacks=(24,),
        target_vol=0.20,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    commodity_net, _, _ = portfolio_backtest_next_open(
        commodity_open, commodity_positions, COST_BPS
    )

    if stock_universe == "pit":
        component_dates, component_sets, _ = load_components()
        stock_close, stock_open = load_pit_panel()
        membership = membership_matrix(
            component_dates, component_sets, stock_close.index, stock_close.columns
        )
        stock_weights = momentum_weights(
            stock_close, top_n=20, membership=membership
        )
        stock_net, _, _, _ = run_pit_backtest(
            stock_open, stock_weights, fill_missing=0.0
        )
    else:
        tickers = json.loads(
            (ROOT / "data/market/panel/us300_tickers.json").read_text()
        )
        stock_close, stock_open, _ = load_monthly_panel(
            {t: ROOT / "data/market/stocks" / f"{t}_monthly.csv" for t in tickers}
        )
        stock_weights = momentum_weights(stock_close, top_n=20)
        stock_net, _, _ = portfolio_backtest_next_open(
            stock_open, stock_weights, COST_BPS
        )

    crypto_close, crypto_open = load_crypto_monthly(CRYPTO)
    trend = (crypto_close / crypto_close.shift(12) - 1.0) > 0.0
    active = trend.astype(float).sum(axis=1).replace(0.0, np.nan)
    crypto_weights = trend.astype(float).div(active, axis=0).fillna(0.0)
    crypto_net, _, _ = portfolio_backtest_next_open(
        crypto_open, crypto_weights, COST_BPS
    )

    bond_close, bond_open = load_etf_monthly(BONDS)
    bond_trend = (bond_close / bond_close.shift(12) - 1.0) > 0.0
    bond_active = bond_trend.astype(float).sum(axis=1).replace(0.0, np.nan)
    bond_weights = bond_trend.astype(float).div(bond_active, axis=0).fillna(0.0)
    bond_net, _, _ = portfolio_backtest_next_open(
        bond_open, bond_weights, COST_BPS
    )

    sleeves = pd.DataFrame(
        {
            "commodity": commodity_net,
            "stocks": stock_net,
            "bonds": bond_net,
            "crypto": crypto_net,
        }
    ).dropna()
    details = {
        "stock_universe": stock_universe,
        "commodity_names": commodity_close.shape[1],
        "stock_names": stock_close.shape[1],
        "bond_names": bond_close.shape[1],
        "crypto_names": crypto_close.shape[1],
        "sleeve_start": str(sleeves.index.min()),
        "sleeve_end": str(sleeves.index.max()),
    }
    return sleeves, details


def inverse_vol_weights(
    sleeve_net: pd.DataFrame,
    *,
    lookback: int = 12,
    min_periods: int = 6,
    target_vol: float | None = None,
    max_gross: float = 1.0,
) -> pd.DataFrame:
    """Allocation at signal date t uses sleeve returns through t-1 only."""
    weights = pd.DataFrame(np.nan, index=sleeve_net.index, columns=sleeve_net.columns)
    for index, date in enumerate(sleeve_net.index):
        history = sleeve_net.iloc[max(0, index - lookback) : index]
        if len(history) < min_periods:
            continue
        vol = history.std() * np.sqrt(12.0)
        inverse = 1.0 / vol.replace(0.0, np.nan)
        if inverse.isna().any() or not np.isfinite(inverse).all():
            continue
        base = inverse / inverse.sum()
        if target_vol is not None:
            covariance = history.cov() * 12.0
            base_values = base.to_numpy(dtype=float)
            predicted = float(
                np.sqrt(base_values @ covariance.to_numpy(dtype=float) @ base_values)
            )
            if predicted <= 0:
                continue
            scale = min(target_vol / predicted, max_gross / float(base.sum()))
            base = base * scale
        weights.loc[date] = base
    return weights


def combine_sleeves(
    sleeve_net: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = COST_BPS,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    aligned = weights.dropna().reindex(sleeve_net.index).dropna()
    returns = sleeve_net.loc[aligned.index]
    gross = (aligned * returns).sum(axis=1)
    turnover = aligned.diff().fillna(aligned).abs().sum(axis=1)
    net = gross - turnover * cost_bps / 10_000.0
    return net, aligned.sum(axis=1), turnover


def evaluate_series(
    net: pd.Series,
    *,
    start: str,
    end: str,
    held: pd.Series | None = None,
    turnover: pd.Series | None = None,
):
    start_period, end_period = pd.Period(start, "M"), pd.Period(end, "M")
    mask = (net.index >= start_period) & (net.index <= end_period) & net.notna()
    net = net.loc[mask]
    return summarize(
        net,
        held.loc[net.index] if held is not None else None,
        turnover.loc[net.index] if turnover is not None else None,
        periods_per_year=12.0,
    ), net


def print_row(name: str, summary: dict) -> None:
    print(
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )


def main() -> None:
    sleeves, details = sleeve_returns("pit")
    print(
        f"multi-asset sleeves {details['sleeve_start']}..{details['sleeve_end']} "
        f"(stock universe={details['stock_universe']}, "
        f"commodity ETFs={details['commodity_names']}, stocks={details['stock_names']}, "
        f"bonds={details['bond_names']}, crypto={details['crypto_names']})"
    )

    def static_combo(columns: list[str]):
        subset = sleeves[columns]
        weights = pd.DataFrame(
            1.0 / len(columns), index=subset.index, columns=columns
        )
        return combine_sleeves(subset, weights)

    rows_spec = [
        ("50/50 commodity+stocks", static_combo(["commodity", "stocks"])),
        ("50/50 commodity+bonds", static_combo(["commodity", "bonds"])),
        ("1/3 commodity/stocks/crypto", static_combo(["commodity", "stocks", "crypto"])),
        ("1/3 commodity/bonds/crypto", static_combo(["commodity", "bonds", "crypto"])),
        ("1/4 each all sleeves", static_combo(["commodity", "stocks", "bonds", "crypto"])),
    ]
    three = sleeves[["commodity", "stocks", "crypto"]]
    four = sleeves[["commodity", "stocks", "bonds", "crypto"]]
    for name, data, target in [
        ("3-sleeve inverse-vol 12%", three, 0.12),
        ("3-sleeve inverse-vol 15%", three, 0.15),
        ("4-sleeve inverse-vol 12%", four, 0.12),
        ("4-sleeve inverse-vol 15%", four, 0.15),
    ]:
        weights = inverse_vol_weights(data, target_vol=target, max_gross=1.0)
        rows_spec.append((name, combine_sleeves(data, weights)))
    warmup_start = str(
        max(
            inverse_vol_weights(three, target_vol=0.15, max_gross=1.0).dropna().index.min(),
            inverse_vol_weights(four, target_vol=0.15, max_gross=1.0).dropna().index.min(),
        )
    )
    end = str(sleeves.index.max())

    spy_close, spy_open = load_etf_monthly(["SPY"])
    spy_weights = pd.DataFrame(1.0, index=spy_close.index, columns=["SPY"])
    spy_net, _, _ = portfolio_backtest_next_open(spy_open, spy_weights, COST_BPS)

    rows = [("SPY buyhold", (spy_net, None, None))]
    rows.extend(rows_spec)

    print(f"evaluation {warmup_start}..{end} (allocation warmup excluded)\n")
    results = {}
    for name, (net, held, turnover) in rows:
        summary, _ = evaluate_series(
            net, start=warmup_start, end=end, held=held, turnover=turnover
        )
        results[name] = summary
        print_row(name, summary)

    print("\nSleeve-only returns over the same window:")
    for column in sleeves.columns:
        summary, _ = evaluate_series(
            sleeves[column], start=warmup_start, end=end
        )
        results[f"sleeve_{column}"] = summary
        print_row(f"sleeve {column}", summary)

    print("\nRecent 2024-2026:")
    for name, (net, held, turnover) in rows:
        summary, _ = evaluate_series(
            net, start="2024-01", end=end, held=held, turnover=turnover
        )
        print_row(name, summary)

    robust = ROOT / "data/market/panel/multi_asset_trend.json"
    robust.write_text(
        json.dumps(
            {
                key: {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in summary.items()
                }
                for key, summary in results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
