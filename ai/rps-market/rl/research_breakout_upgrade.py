"""Upgrade research for commodity breakout: lower turnover + signal hysteresis.

Tests the same variants on three panels:
1. 17 commodity ETFs, monthly adjusted open/close, next-open fills (2016-12..2026-12)
2. 20 continuous CME commodity futures from cached daily Yahoo OHLC
   (monthly first-open -> next-open, 2016-12..2026-12)
3. 17 long-history FRED/IMF commodity series, monthly close-to-close
   (1997-2026; OOS 2015+)

Design window 2020-2023 and holdout 2024-2026 are reported separately.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from systematic_strategy import (
    breakout_signal,
    portfolio_backtest,
    portfolio_backtest_next_open,
    risk_parity_positions_from_signal,
)
from train_market_ppo import load_commodities

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0
FUTURES = [
    "CL_F", "BZ_F", "NG_F", "GC_F", "SI_F", "PL_F", "PA_F", "HG_F",
    "ZC_F", "ZS_F", "ZW_F", "KC_F", "SB_F", "CT_F", "LE_F", "HE_F",
    "ZL_F", "ZM_F", "RB_F", "HO_F",
]


def hysteresis_signal(
    close: pd.DataFrame,
    *,
    entry_lookback: int = 24,
    exit_ma: int = 12,
) -> pd.DataFrame:
    prior_high = close.shift(1).rolling(entry_lookback).max()
    ma = close.rolling(exit_ma).mean()
    state = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    state.iloc[:] = 0.0
    for i in range(len(close)):
        for j, col in enumerate(close.columns):
            px = close.iloc[i, j]
            high = prior_high.iloc[i, j]
            if not np.isfinite(px):
                continue
            if i == 0:
                continue
            was_on = state.iloc[i - 1, j] > 0.5
            if not was_on:
                if np.isfinite(high) and px >= high:
                    state.iloc[i, j] = 1.0
            else:
                ma_val = ma.iloc[i, j]
                if np.isfinite(ma_val) and px < ma_val:
                    state.iloc[i, j] = 0.0
                else:
                    state.iloc[i, j] = 1.0
    return state


def rebalance_every(positions: pd.DataFrame, months: int) -> pd.DataFrame:
    if months <= 1:
        return positions
    out = positions.copy()
    last = positions.iloc[0].copy()
    for i in range(len(positions)):
        if i % months == 0:
            last = positions.iloc[i].copy()
        else:
            out.iloc[i] = last
    return out


def apply_trade_band(positions: pd.DataFrame, band: float) -> pd.DataFrame:
    """Only change a sleeve's weight when target differs by >= band (no-trade band)."""
    if band <= 0:
        return positions
    held = pd.Series(0.0, index=positions.columns)
    out = pd.DataFrame(0.0, index=positions.index, columns=positions.columns)
    for i in range(len(positions)):
        target = positions.iloc[i]
        delta = target - held
        held = held + delta.where(delta.abs() >= band, 0.0)
        out.iloc[i] = held
    return out


def build_positions(
    close: pd.DataFrame,
    *,
    mode: str,
    lookback: int = 24,
    rebalance_months: int = 1,
    entry_lookback: int = 24,
    exit_ma: int = 12,
    cov_window: int = 36,
    trade_band: float = 0.0,
) -> pd.DataFrame:
    if mode == "baseline":
        signal = breakout_signal(close, (lookback,))
        positions = risk_parity_positions_from_signal(
            close,
            signal,
            target_vol=0.20,
            vol_window=12,
            cov_window=cov_window,
            max_gross=2.0,
            periods_per_year=12.0,
        )
    elif mode == "equal_weight":
        signal = breakout_signal(close, (lookback,))
        active = signal.gt(0.0)
        count = active.sum(axis=1).replace(0, np.nan)
        raw = signal.div(count, axis=0).fillna(0.0)
        returns = close.pct_change()
        covariance = returns.rolling(36).cov()
        positions = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for i, date in enumerate(close.index):
            if i < 37:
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
            variance = float(raw_values @ cov_values @ raw_values * 12.0)
            gross = float(np.abs(raw_values).sum())
            if variance <= 0 or gross <= 1e-12:
                continue
            scale = min(0.20 / np.sqrt(variance), 2.0 / gross)
            positions.loc[date] = raw_values * scale
    elif mode == "hysteresis":
        signal = hysteresis_signal(
            close, entry_lookback=entry_lookback, exit_ma=exit_ma
        )
        positions = risk_parity_positions_from_signal(
            close,
            signal,
            target_vol=0.20,
            vol_window=12,
            cov_window=cov_window,
            max_gross=2.0,
            periods_per_year=12.0,
        )
    else:
        raise ValueError(mode)
    positions = rebalance_every(positions, rebalance_months)
    return apply_trade_band(positions, trade_band)


def load_futures_monthly(
    data_dir: str = "futures_daily",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    opens, closes = {}, {}
    base = ROOT / "data/market" / data_dir
    for name in FUTURES:
        path = base / f"{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        if len(frame) < 250:
            continue
        frame = frame[["open", "high", "low", "close"]].astype(float)
        period = frame.index.to_period("M")
        monthly = frame.groupby(period).agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
            }
        )
        opens[name] = monthly["open"]
        closes[name] = monthly["close"]
    close_df = pd.DataFrame(closes).sort_index()
    open_df = pd.DataFrame(opens).reindex(close_df.index)
    valid = close_df.notna().all(axis=1) & open_df.notna().all(axis=1)
    return close_df.loc[valid], open_df.loc[valid]


def evaluate_panel(
    close: pd.DataFrame,
    open_: pd.DataFrame | None,
    *,
    mode: str,
    start: str,
    end: str,
    cost_bps: float = COST_BPS,
    **kwargs,
) -> tuple[dict, pd.DataFrame]:
    positions = build_positions(close, mode=mode, **kwargs)
    if open_ is not None:
        net, held, turnover = portfolio_backtest_next_open(
            open_, positions, cost_bps
        )
    else:
        net, held, turnover = portfolio_backtest(close, positions, cost_bps)
    start_p, end_p = pd.Period(start, "M"), pd.Period(end, "M")
    if isinstance(net.index, pd.DatetimeIndex):
        net.index = net.index.to_period("M")
        held.index = held.index.to_period("M")
        turnover.index = turnover.index.to_period("M")
    mask = (net.index >= start_p) & (net.index <= end_p) & net.notna()
    summary = summarize(
        net.loc[mask],
        held.loc[mask].abs().sum(axis=1),
        turnover.loc[mask],
        periods_per_year=12.0,
    )
    return summary, positions


def print_row(label: str, summary: dict) -> None:
    print(
        f"{label:32s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )


def main() -> None:
    variants = [
        ("baseline 24m monthly", {"mode": "baseline", "lookback": 24}),
        ("baseline trade band 1%", {"mode": "baseline", "lookback": 24, "trade_band": 0.01}),
        ("baseline trade band 2%", {"mode": "baseline", "lookback": 24, "trade_band": 0.02}),
        ("baseline trade band 5%", {"mode": "baseline", "lookback": 24, "trade_band": 0.05}),
        ("baseline cov 24m", {"mode": "baseline", "lookback": 24, "cov_window": 24}),
        ("lookback 36m monthly", {"mode": "baseline", "lookback": 36}),
        ("equal-weight 24m monthly", {"mode": "equal_weight", "lookback": 24}),
        ("baseline 24m quarterly", {"mode": "baseline", "lookback": 24, "rebalance_months": 3}),
        ("hysteresis 24-entry/12MA", {"mode": "hysteresis", "exit_ma": 12}),
        ("hysteresis 24-entry/12MA qtr", {"mode": "hysteresis", "exit_ma": 12, "rebalance_months": 3}),
        ("hysteresis 24-entry/24MA", {"mode": "hysteresis", "exit_ma": 24}),
        ("lookback 36m quarterly", {"mode": "baseline", "lookback": 36, "rebalance_months": 3}),
        ("equal-weight 24m quarterly", {"mode": "equal_weight", "lookback": 24, "rebalance_months": 3}),
    ]

    etf_close, etf_open = load_etf_universe(COMMODITY_ETFS)
    # stage0 returns Timestamp index; normalise to Period for consistent slicing.
    etf_close.index = etf_close.index.to_period("M")
    etf_open.index = etf_open.index.to_period("M")
    print(
        f"ETF panel: {etf_close.shape[1]} ETFs {etf_close.index.min()}..{etf_close.index.max()}"
    )

    futures_close, futures_open = load_futures_monthly()
    print(
        f"Futures panel: {futures_close.shape[1]} continuous futures "
        f"{futures_close.index.min()}..{futures_close.index.max()}"
    )

    fred_close = load_commodities()
    fred_close.index = fred_close.index.to_period("M")
    print(
        f"FRED panel: {fred_close.shape[1]} series {fred_close.index.min()}..{fred_close.index.max()}"
    )

    results: dict[str, dict] = {}
    for name, kwargs in variants:
        print(f"\n=== {name} ===")
        row = {}
        for panel_name, close, open_ in (
            ("etf", etf_close, etf_open),
            ("futures", futures_close, futures_open),
        ):
            design, _ = evaluate_panel(
                close, open_, **kwargs, start="2020-01", end="2023-12"
            )
            holdout, _ = evaluate_panel(
                close, open_, **kwargs, start="2024-01", end="2026-12"
            )
            full, _ = evaluate_panel(
                close, open_, **kwargs, start="2020-01", end="2026-12"
            )
            row[panel_name] = {
                "design_2020_23": design,
                "holdout_2024_26": holdout,
                "full_2020_26": full,
            }
            print_row(f"{panel_name} design 2020-23", design)
            print_row(f"{panel_name} holdout 2024-26", holdout)
        fred_full, _ = evaluate_panel(
            fred_close, None, **kwargs, start="1998-01", end="2026-11"
        )
        fred_oos, _ = evaluate_panel(
            fred_close, None, **kwargs, start="2015-01", end="2026-11"
        )
        row["fred"] = {"full_1998_2026": fred_full, "oos_2015_2026": fred_oos}
        print_row("FRED full 1998-2026", fred_full)
        print_row("FRED OOS 2015-2026", fred_oos)
        results[name] = row

    baseline = results["baseline 24m monthly"]
    for panel_name in ("etf", "futures"):
        for period in ("design_2020_23", "holdout_2024_26"):
            base = baseline[panel_name][period]
            print(f"\nCost sensitivity {panel_name} {period} (baseline):")
            parts = []
            for cost in (25.0, 50.0, 100.0):
                summary, _ = evaluate_panel(
                    etf_close if panel_name == "etf" else futures_close,
                    etf_open if panel_name == "etf" else futures_open,
                    mode="baseline",
                    lookback=24,
                    start="2020-01" if period.startswith("design") else "2024-01",
                    end="2023-12" if period.startswith("design") else "2026-12",
                    cost_bps=cost,
                )
                parts.append(
                    f"{int(cost)}bps {summary['cagr'] * 100:.1f}%/{summary['sharpe']:.2f}"
                )
                # keep only baseline cost run in output
                _ = base
            print("  " + " | ".join(parts))

    out = ROOT / "data/market/panel/breakout_upgrade_results.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
