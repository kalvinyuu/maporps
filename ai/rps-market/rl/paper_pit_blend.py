"""Active Stage 1 paper ledgers for PIT stock + commodity breakout blends.

Two modes:
- static50: 50% PIT S&P500 top-12 12m momentum EW + 50% commodity breakout
- inverse_vol: inverse 6m trailing vol of the two sleeve return streams

Paper implementation uses tradable commodity ETFs (next-open) and PIT stocks
(top-12 momentum, next-open); research blend numbers used a FRED close-to-close
commodity proxy, so forward paper levels can differ.

Forward-only start: use --init-only once; first real fill is at next month's
open after a completed signal month.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import DATA_DIR
from market_data import fetch_stockanalysis_history
from paper_rebalance import (
    compute_target_weights,
    load_ledger,
    mark_to_market,
    month_start,
    next_month,
    process_pending,
    save_ledger,
)
from research_breakout_upgrade import build_positions
from research_point_in_time import (
    load_components,
    load_pit_panel,
    membership_matrix,
    run_backtest,
)
from research_stock_robustness import momentum_weights
from stage0_tradable import COMMODITY_ETFS, ETF_CACHE, load_etf_universe
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
PANEL = DATA_DIR / "panel"
PIT_CACHE = DATA_DIR / "stocks_pit"
COMPONENTS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components.csv"
)


def strategy_name(mode: str) -> str:
    return "pit_inverse_vol_blend" if mode == "inverse_vol" else "pit_static50_blend"


def refresh_components() -> None:
    tmp = PANEL / "sp500_historical_components.csv.tmp"
    proc = subprocess.run(
        [
            "curl", "-sS", "-L", "--fail", "--max-time", "30",
            "-A", "Mozilla/5.0", COMPONENTS_URL, "-o", str(tmp),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10000:
        tmp.replace(PANEL / "sp500_historical_components.csv")
    elif tmp.exists():
        tmp.unlink()


def refresh_current_pit() -> None:
    from fetch_pit_panel import load_components

    frame = pd.read_csv(PANEL / "sp500_historical_components.csv", parse_dates=["date"])
    latest = frame.sort_values("date").iloc[-1]["tickers"]
    tickers = [t.strip() for t in str(latest).split(",") if t.strip()]
    failures = 0

    def fetch(ticker: str) -> int:
        try:
            fetch_stockanalysis_history(
                ticker,
                period="Monthly",
                range_="10Y",
                cache_dir=PIT_CACHE,
                refresh=True,
                kind="s",
            )
            return 0
        except Exception:
            return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(fetch, tickers):
            failures += result
    print(f"refreshed PIT current constituents={len(tickers)} failed={failures}")


def commodity_target_weights(close_completed: pd.DataFrame) -> pd.Series:
    return compute_target_weights(
        close_completed,
        strategy="breakout",
        lookbacks=(24,),
        target_vol=0.20,
        max_gross=2.0,
    )


def stock_target_weights(
    adj_completed: pd.DataFrame,
    members: pd.DataFrame,
    signal_month: pd.Period,
    *,
    top_n: int = 12,
    lookback: int = 12,
) -> pd.Series:
    momentum = adj_completed / adj_completed.shift(lookback) - 1.0
    scores = momentum.loc[signal_month]
    if signal_month not in members.index:
        raise RuntimeError(f"No membership row for {signal_month}")
    eligible = members.loc[signal_month].reindex(scores.index).fillna(False).astype(bool)
    picked = scores.where(eligible).dropna().sort_values(ascending=False).head(top_n)
    if picked.empty:
        raise RuntimeError("No PIT stock momentum candidates")
    return pd.Series(1.0 / len(picked), index=picked.index)


def sleeve_return_history(
    etf_close: pd.DataFrame,
    etf_open: pd.DataFrame,
    adj: pd.DataFrame,
    opn: pd.DataFrame,
    members: pd.DataFrame,
) -> pd.DataFrame:
    commodity_pos = build_positions(etf_close, mode="baseline", lookback=24)
    commodity_net, _, _ = portfolio_backtest_next_open(
        etf_open, commodity_pos, 25.0
    )
    stock_weights = momentum_weights(adj, top_n=12, membership=members)
    stock_net, _, _, _ = run_backtest(opn, stock_weights, fill_missing=0.0)
    frame = pd.DataFrame({"commodity": commodity_net, "stocks": stock_net}).dropna()
    return frame


def inverse_vol_sleeve_weights(
    sleeves: pd.DataFrame,
    signal_month: pd.Period,
    *,
    window: int = 6,
) -> tuple[float, float, str]:
    history = sleeves.loc[sleeves.index < signal_month].tail(window)
    if len(history) < window:
        return 0.5, 0.5, "fallback_50_50_insufficient_history"
    vol = history.std()
    if not np.isfinite(vol).all() or (vol <= 0).any():
        return 0.5, 0.5, "fallback_50_50_zero_vol"
    inv = 1.0 / vol
    stock_w = float(inv["stocks"] / inv.sum())
    commodity_w = float(inv["commodity"] / inv.sum())
    return stock_w, commodity_w, "inverse_vol"


def run(args: argparse.Namespace) -> None:
    name = strategy_name(args.mode)
    config = {
        "strategy": name,
        "mode": args.mode,
        "stock_universe": "PIT S&P500 members",
        "stock_top_n": 12,
        "stock_lookback": 12,
        "stock_cost_bps": 25.0,
        "commodity_etfs": COMMODITY_ETFS,
        "commodity_lookbacks": [24],
        "commodity_target_vol": 0.20,
        "commodity_max_gross": 2.0,
        "commodity_cost_bps": 25.0,
        "inverse_vol_window": 6,
        "cost_bps": args.cost_bps,
        "note": "Paper uses tradable ETF commodity sleeve; research blend used FRED close-to-close commodity proxy.",
    }
    ledger_path = Path(args.ledger)
    if args.init_only:
        if ledger_path.exists():
            print(f"ledger already exists {ledger_path}")
            return
        ledger = load_ledger(ledger_path, name, config)
        save_ledger(ledger_path, ledger)
        print(f"initialized forward paper ledger {ledger_path}")
        return

    if args.refresh:
        refresh_components()
        refresh_current_pit()

    as_of = (
        pd.Timestamp(args.as_of)
        if args.as_of
        else pd.Timestamp.today().normalize()
    )
    limit_period = pd.Period(as_of, "M")
    dates, sets, _ = load_components()
    adj_p, opn_p = load_pit_panel()
    members = membership_matrix(dates, sets, adj_p.index, adj_p.columns)
    etf_close_p, etf_open_p = load_etf_universe(COMMODITY_ETFS, refresh=args.refresh)
    etf_close_p.index = etf_close_p.index.to_period("M")
    etf_open_p.index = etf_open_p.index.to_period("M")
    adj_p = adj_p.loc[adj_p.index <= limit_period]
    opn_p = opn_p.loc[opn_p.index <= limit_period]
    etf_close_p = etf_close_p.loc[etf_close_p.index <= limit_period]
    etf_open_p = etf_open_p.loc[etf_open_p.index <= limit_period]
    if set(etf_close_p.columns) & set(adj_p.columns):
        raise RuntimeError("ETF and PIT stock columns overlap; rename before combining")

    combined_close = pd.concat([etf_close_p, adj_p], axis=1).sort_index()
    combined_open = pd.concat([etf_open_p, opn_p], axis=1).sort_index()
    combined_close_ts = combined_close.copy()
    combined_open_ts = combined_open.copy()
    combined_close_ts.index = combined_close_ts.index.to_timestamp()
    combined_open_ts.index = combined_open_ts.index.to_timestamp()

    ledger = load_ledger(ledger_path, name, config)
    ledger.setdefault("config", config)
    process_pending(ledger, combined_close_ts, combined_open_ts, args.cost_bps)

    current_month = month_start(as_of)
    completed_periods = etf_close_p.index[etf_close_p.index < limit_period]
    if len(completed_periods) < 14:
        raise RuntimeError("Need at least 13 completed months for stock momentum")
    signal_period = completed_periods[-1]
    signal_month = signal_period.to_timestamp()
    etf_completed = etf_close_p.loc[etf_close_p.index < limit_period]
    adj_completed = adj_p.loc[adj_p.index < limit_period]

    if ledger.get("last_signal_month") != str(signal_month.date()):
        commodity_targets = commodity_target_weights(etf_completed)
        stock_targets = stock_target_weights(
            adj_completed, members, signal_period, top_n=12, lookback=12
        )
        if args.mode == "static50":
            stock_blend, commodity_blend = 0.5, 0.5
            blend_reason = "static_50_50"
        else:
            sleeve_hist = sleeve_return_history(
                etf_close_p.loc[etf_close_p.index < limit_period],
                etf_open_p.loc[etf_open_p.index < limit_period],
                adj_completed,
                opn_p.loc[opn_p.index < limit_period],
                members,
            )
            stock_blend, commodity_blend, blend_reason = inverse_vol_sleeve_weights(
                sleeve_hist, signal_period
            )
        target = stock_targets * stock_blend
        commodity_weighted = commodity_targets * commodity_blend
        target = target.add(commodity_weighted, fill_value=0.0)
        target = target[target.abs() > 1e-9].sort_values(ascending=False)
        targets_dict = {k: round(float(v), 8) for k, v in target.items()}
        execution_month = next_month(signal_month)
        ledger["pending"] = {
            "signal_month": str(signal_month.date()),
            "execution_month": str(execution_month.date()),
            "blend": {
                "mode": args.mode,
                "reason": blend_reason,
                "stock_weight": round(float(stock_blend), 6),
                "commodity_weight": round(float(commodity_blend), 6),
                "stock_targets": {
                    k: round(float(v), 8) for k, v in stock_targets.items()
                },
                "commodity_targets": {
                    k: round(float(v), 8) for k, v in commodity_targets.items()
                },
            },
            "target_weights": targets_dict,
        }
        ledger["last_signal_month"] = str(signal_month.date())
        ledger["signals"].append(
            {
                "signal_month": str(signal_month.date()),
                "blend": ledger["pending"]["blend"],
                "targets": targets_dict,
                "gross_target": round(float(target.abs().sum()), 6),
            }
        )
        process_pending(ledger, combined_close_ts, combined_open_ts, args.cost_bps)

    nav = mark_to_market(ledger, combined_close_ts, combined_open_ts, as_of)
    save_ledger(ledger_path, ledger)
    pending = ledger.get("pending")
    print(
        f"strategy={name} as_of={as_of.date()} completed_through={signal_month.date()}"
    )
    print(
        f"paper equity={ledger['equity']:.4f} nav={nav:.4f} "
        f"positions={len(ledger.get('positions', {}))} fills={len(ledger.get('fills', []))}"
    )
    if pending:
        blend = pending["blend"]
        print(
            f"PENDING signal={pending['signal_month']} fill={pending['execution_month']} "
            f"mode={args.mode} reason={blend['reason']} "
            f"stock={blend['stock_weight']:.3f} commodity={blend['commodity_weight']:.3f}"
        )
    elif ledger.get("fills"):
        last = ledger["fills"][-1]
        print(
            f"filled signal={last['signal_month']} at {last['fill_month']} open "
            f"turnover={last['turnover']:.3f} cost={last['cost_bps']}bps"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("static50", "inverse_vol"), required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
