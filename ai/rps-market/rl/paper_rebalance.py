"""Stage 1 paper rebalancer for the long/flat commodity breakout strategy.

Monthly cadence:
1. Use only completed monthly bars through the prior month-end for the signal.
2. Compute long/flat 24-month breakout + risk-parity + 20% vol target weights
   (or `--strategy trend` for the old 3/6/12 trend ensemble).
3. Record the target as a pending order.
4. Fill at the following month's open using cached adjusted monthly OHLC.
5. Mark the paper book to the latest adjusted close and persist a JSON ledger.

Run monthly (or rerun safely; already-processed signal months are idempotent):
  python3 rl/paper_rebalance.py
  python3 rl/paper_rebalance.py --as-of 2026-12-23 --cost-bps 25
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest_market import DATA_DIR
from market_data import fetch_stockanalysis_history
from stage0_tradable import COMMODITY_ETFS, ETF_CACHE
from systematic_strategy import (
    breakout_positions,
    risk_parity_trend_positions,
)

LEDGER_PATH = DATA_DIR / "paper" / "ledger.json"


def month_start(date: pd.Timestamp) -> pd.Timestamp:
    return date.to_period("M").to_timestamp()


def next_month(date: pd.Timestamp) -> pd.Timestamp:
    return (date.to_period("M") + 1).to_timestamp()


def load_etf_monthly(
    symbols: list[str], as_of: pd.Timestamp, refresh: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = {}
    for symbol in symbols:
        frame = fetch_stockanalysis_history(
            symbol,
            period="Monthly",
            range_="10Y",
            cache_dir=ETF_CACHE,
            refresh=refresh,
        )
        frame = frame[frame["date"] <= as_of].set_index("date")
        frames[symbol] = frame
    common = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    close = {}
    adjusted_open = {}
    for symbol, frame in frames.items():
        indexed = frame.loc[common]
        close[symbol] = indexed["adj_close"]
        adjusted_open[symbol] = indexed["open"] * indexed["adj_close"] / indexed["close"]
    close_df = pd.DataFrame(close).dropna()
    open_df = pd.DataFrame(adjusted_open).loc[close_df.index]
    return close_df, open_df


def compute_target_weights(
    close_completed: pd.DataFrame,
    *,
    strategy: str = "breakout",
    lookbacks: tuple[int, ...] = (24,),
    target_vol: float | None = None,
    max_gross: float = 2.0,
) -> pd.Series:
    if strategy == "breakout":
        vol = 0.20 if target_vol is None else target_vol
        positions = breakout_positions(
            close_completed,
            lookbacks=lookbacks,
            target_vol=vol,
            vol_window=12,
            cov_window=36,
            max_gross=max_gross,
            periods_per_year=12.0,
        )
    else:
        vol = 0.10 if target_vol is None else target_vol
        positions = risk_parity_trend_positions(
            close_completed,
            lookbacks=lookbacks,
            target_vol=vol,
            vol_window=12,
            cov_window=36,
            max_gross=max_gross,
            periods_per_year=12.0,
            long_only=True,
        )
    return positions.iloc[-1].clip(lower=0.0)


def load_ledger(path: Path, strategy: str, config: dict) -> dict:
    if path.exists():
        existing = json.loads(path.read_text())
        previous_strategy = existing.get("strategy", "trend")
        if previous_strategy != strategy:
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            backup = path.with_name(
                f"{path.stem}_{previous_strategy}_{stamp}.json"
            )
            path.rename(backup)
            print(f"Archived previous {previous_strategy} ledger to {backup}")
            existing = None
        if existing is not None:
            return existing
    return {
        "created": pd.Timestamp.today().isoformat(),
        "strategy": strategy,
        "config": config,
        "positions": {},
        "equity": 1.0,
        "last_fill_open": None,
        "last_signal_month": None,
        "pending": None,
        "signals": [],
        "fills": [],
        "marks": [],
    }


def save_ledger(path: Path, ledger: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2, sort_keys=True))


def process_pending(
    ledger: dict,
    close_df: pd.DataFrame,
    open_df: pd.DataFrame,
    cost_bps: float,
) -> None:
    pending = ledger.get("pending")
    if not pending:
        return
    execution_month = pd.Timestamp(pending["execution_month"])
    if execution_month not in open_df.index:
        return
    targets = pd.Series(pending["target_weights"], dtype=float).reindex(
        close_df.columns
    ).fillna(0.0)
    previous = pd.Series(ledger.get("positions", {}), dtype=float).reindex(
        close_df.columns
    ).fillna(0.0)
    # Realize the previously held book from its fill open to this fill open.
    if ledger.get("last_fill_open"):
        previous_open = pd.Timestamp(ledger["last_fill_open"])
        open_returns = open_df.loc[execution_month] / open_df.loc[previous_open] - 1.0
        realized = float((previous * open_returns).sum())
    else:
        realized = 0.0
    equity = float(ledger.get("equity", 1.0)) * (1.0 + realized)
    turnover = float((targets - previous).abs().sum())
    cost = turnover * cost_bps / 10_000.0
    equity *= 1.0 - cost
    ledger["equity"] = equity
    ledger["positions"] = {
        symbol: round(float(weight), 8)
        for symbol, weight in targets.items()
        if abs(weight) > 1e-12
    }
    ledger["last_fill_open"] = str(execution_month.date())
    ledger["pending"] = None
    ledger["fills"].append(
        {
            "signal_month": pending["signal_month"],
            "fill_month": str(execution_month.date()),
            "turnover": round(turnover, 6),
            "cost_bps": cost_bps,
            "realized_return": round(realized, 8),
            "equity_after_cost": round(equity, 8),
            "targets": ledger["positions"],
        }
    )


def mark_to_market(
    ledger: dict,
    close_df: pd.DataFrame,
    open_df: pd.DataFrame,
    as_of: pd.Timestamp,
) -> float:
    if not ledger.get("positions") or not ledger.get("last_fill_open"):
        nav = float(ledger.get("equity", 1.0))
    else:
        fill_open = pd.Timestamp(ledger["last_fill_open"])
        latest = close_df.index[-1]
        positions = pd.Series(ledger["positions"], dtype=float).reindex(
            close_df.columns
        ).fillna(0.0)
        unrealized = float(
            (
                positions
                * (close_df.loc[latest] / open_df.loc[fill_open] - 1.0)
            ).sum()
        )
        nav = float(ledger["equity"]) * (1.0 + unrealized)
    ledger.setdefault("marks", []).append(
        {
            "as_of": str(as_of.date()),
            "last_close_date": str(close_df.index[-1].date()),
            "nav": round(nav, 8),
            "positions": len(ledger.get("positions", {})),
        }
    )
    return nav


def run(args: argparse.Namespace) -> None:
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    symbols = [
        part.strip().upper()
        for part in args.symbols.split(",")
        if part.strip()
    ]
    close_df, open_df = load_etf_monthly(symbols, as_of, refresh=args.refresh)
    current_month = month_start(as_of)
    completed_mask = close_df.index < current_month
    close_completed = close_df.loc[completed_mask]
    if len(close_completed) < 38:
        raise RuntimeError(
            f"Need at least 38 completed months for covariance warmup, got {len(close_completed)}"
        )
    signal_month = close_completed.index[-1]
    lookbacks = tuple(
        int(part.strip()) for part in args.lookbacks.split(",") if part.strip()
    )
    resolved_target_vol = (
        args.target_vol
        if args.target_vol is not None
        else (0.20 if args.strategy == "breakout" else 0.10)
    )
    targets = compute_target_weights(
        close_completed,
        strategy=args.strategy,
        lookbacks=lookbacks,
        target_vol=resolved_target_vol,
        max_gross=args.max_gross,
    )

    config = {
        "strategy": args.strategy,
        "lookbacks": list(lookbacks),
        "target_vol": resolved_target_vol,
        "max_gross": args.max_gross,
        "cost_bps": args.cost_bps,
    }
    ledger = load_ledger(Path(args.ledger), args.strategy, config)
    process_pending(ledger, close_df, open_df, args.cost_bps)

    if ledger.get("last_signal_month") != str(signal_month.date()):
        ledger["pending"] = {
            "signal_month": str(signal_month.date()),
            "execution_month": str(next_month(signal_month).date()),
            "target_weights": {
                symbol: round(float(weight), 8)
                for symbol, weight in targets.items()
                if abs(weight) > 1e-12
            },
        }
        ledger["last_signal_month"] = str(signal_month.date())
        ledger["signals"].append(
            {
                "signal_month": str(signal_month.date()),
                "gross_target": round(float(targets.abs().sum()), 6),
                "targets": ledger["pending"]["target_weights"],
            }
        )
        process_pending(ledger, close_df, open_df, args.cost_bps)

    nav = mark_to_market(ledger, close_df, open_df, as_of)
    save_ledger(Path(args.ledger), ledger)

    print(
        f"strategy={args.strategy} target_vol={config['target_vol']} max_gross={args.max_gross}"
    )
    print(f"as_of={as_of.date()} completed_through={close_completed.index[-1].date()}")
    print(
        f"target gross={targets.abs().sum():.3f} "
        f"positions={int((targets.abs() > 1e-9).sum())}/{len(targets)}"
    )
    nonzero = targets[targets.abs() > 1e-9].sort_values(ascending=False)
    print("target weights:")
    for symbol, weight in nonzero.items():
        print(f"  {symbol:5s} {weight:+.3f}")
    pending = ledger.get("pending")
    if pending:
        print(
            f"PENDING signal={pending['signal_month']} "
            f"fill_month={pending['execution_month']}"
        )
    elif ledger.get("fills"):
        last = ledger["fills"][-1]
        print(
            f"filled signal={last['signal_month']} at {last['fill_month']} open "
            f"turnover={last['turnover']:.3f} cost={last['cost_bps']}bps"
        )
    print(
        f"paper equity={ledger['equity']:.4f} nav={nav:.4f} "
        f"fills={len(ledger['fills'])} ledger={args.ledger}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--ledger", default=str(LEDGER_PATH))
    parser.add_argument("--symbols", default=",".join(COMMODITY_ETFS))
    parser.add_argument(
        "--strategy", choices=("breakout", "trend"), default="breakout"
    )
    parser.add_argument("--lookbacks", default="24")
    parser.add_argument("--target-vol", type=float, default=None)
    parser.add_argument("--max-gross", type=float, default=2.0)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
