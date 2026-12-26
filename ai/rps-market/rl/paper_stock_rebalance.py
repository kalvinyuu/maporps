"""Stage 1 paper rebalancer for stock momentum rules or the trained ranker.

Monthly cadence:
1. Use only completed monthly bars through the prior month-end.
2. Rank the universe by trailing 12-month return (rule) or model score.
3. Hold the top N in equal weight (full rebalance), 25 bps/side.
4. Record pending order -> fill at next month's adjusted open -> mark to latest.

Separate ledgers from the commodity breakout paper book:
  data/market/paper/stock_momentum_ledger.json
  data/market/paper/stock_momentum_us300_ranker_ledger.json
  data/market/paper/stock_momentum_us300_top20_ledger.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backtest_market import DATA_DIR
from market_data import fetch_stockanalysis_history
from paper_rebalance import (
    load_ledger,
    mark_to_market,
    month_start,
    next_month,
    process_pending,
    save_ledger,
)
from research_smart_rebalance import EXPANDED_UNIVERSE
from train_stock_momentum import FEATURES, Ranker, build_panels, feature_matrix

STOCK_CACHE = DATA_DIR / "stocks"
LEDGER_PATH = DATA_DIR / "paper" / "stock_momentum_ledger.json"


def load_monthly(
    symbols: list[str], as_of: pd.Timestamp, refresh: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = {}
    for ticker in symbols:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=STOCK_CACHE,
            refresh=refresh,
            kind="s",
        )
        frame = frame[frame["date"] <= as_of].set_index("date")
        frames[ticker] = frame
    common = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    raw = {}
    adj = {}
    adj_open = {}
    for ticker, frame in frames.items():
        indexed = frame.loc[common]
        raw[ticker] = indexed["close"]
        adj[ticker] = indexed["adj_close"]
        adj_open[ticker] = indexed["open"] * indexed["adj_close"] / indexed["close"]
    return (
        pd.DataFrame(raw).dropna(),
        pd.DataFrame(adj).dropna(),
        pd.DataFrame(adj_open).dropna(),
    )


def target_weights(
    adj_close: pd.DataFrame, top_n: int, lookback: int = 12
) -> pd.Series:
    momentum = adj_close / adj_close.shift(lookback) - 1.0
    last = momentum.iloc[-1].dropna()
    if last.empty:
        raise RuntimeError("No 12-month momentum values available")
    chosen = last.sort_values(ascending=False).head(top_n)
    weight = 1.0 / len(chosen)
    return pd.Series(weight, index=chosen.index)


def model_target_weights(
    adj_close: pd.DataFrame, weights_path: str | Path, top_n: int
) -> pd.Series:
    artifact = json.loads(Path(weights_path).read_text())
    model = Ranker(len(FEATURES), artifact["hidden"])
    model.load_state_dict(
        {key: torch.tensor(value) for key, value in artifact["state"].items()}
    )
    model.eval()
    panels = build_panels(adj_close)
    symbols = list(adj_close.columns)
    signal_date = adj_close.index[-1]
    matrix = feature_matrix(panels, signal_date, symbols)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Not enough finite features for model signal date")
    mean = np.asarray(artifact["feature_mean"])
    std = np.asarray(artifact["feature_std"])
    x = (matrix - mean) / std
    with torch.no_grad():
        scores = model(torch.tensor(x, dtype=torch.float32)).numpy()
    chosen = np.argsort(-scores)[: min(top_n, len(symbols))]
    weight = 1.0 / len(chosen)
    return pd.Series(weight, index=[symbols[i] for i in chosen])


def run(args: argparse.Namespace) -> None:
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    if args.symbols is not None:
        symbols = [
            part.strip().upper() for part in args.symbols.split(",") if part.strip()
        ]
    elif args.universe == "us300":
        symbols = json.loads(
            (DATA_DIR / "panel" / "us300_tickers.json").read_text()
        )
    else:
        symbols = list(EXPANDED_UNIVERSE)
    config = {
        "strategy": "stock_momentum",
        "universe": args.universe,
        "model": args.model,
        "top_n": args.top_n,
        "lookback": args.lookback,
        "cost_bps": args.cost_bps,
    }
    ledger_path = Path(args.ledger)
    if args.init_only:
        if ledger_path.exists():
            print(f"ledger already exists {ledger_path}")
            return
        ledger = load_ledger(ledger_path, "stock_momentum", config)
        save_ledger(ledger_path, ledger)
        print(f"initialized forward paper ledger {ledger_path}")
        return
    raw, adj, adj_open = load_monthly(symbols, as_of, refresh=args.refresh)
    current_month = month_start(as_of)
    completed_mask = adj.index < current_month
    adj_completed = adj.loc[completed_mask]
    if len(adj_completed) < 13:
        raise RuntimeError("Need at least 13 completed months for 12m momentum")
    signal_month = adj_completed.index[-1]
    if args.model:
        targets = model_target_weights(adj_completed, args.model, args.top_n)
    else:
        targets = target_weights(adj_completed, args.top_n, args.lookback)

    ledger = load_ledger(ledger_path, "stock_momentum", config)
    # load_ledger keys on strategy; this separate file is always stock_momentum.
    ledger.setdefault("config", config)
    process_pending(ledger, adj, adj_open, args.cost_bps)

    if ledger.get("last_signal_month") != str(signal_month.date()):
        ledger["pending"] = {
            "signal_month": str(signal_month.date()),
            "execution_month": str(next_month(signal_month).date()),
            "target_weights": {
                ticker: round(float(weight), 8)
                for ticker, weight in targets.sort_values(ascending=False).items()
            },
        }
        ledger["last_signal_month"] = str(signal_month.date())
        ledger["signals"].append(
            {
                "signal_month": str(signal_month.date()),
                "targets": ledger["pending"]["target_weights"],
                "gross_target": round(float(targets.abs().sum()), 6),
            }
        )
        process_pending(ledger, adj, adj_open, args.cost_bps)

    nav = mark_to_market(ledger, adj, adj_open, as_of)
    save_ledger(ledger_path, ledger)

    print(
        f"strategy=stock_momentum universe={args.universe} model={args.model} "
        f"top_n={args.top_n} lookback={args.lookback}m cost={args.cost_bps}bps"
    )
    print(
        f"as_of={as_of.date()} completed_through={signal_month.date()} "
        f"universe={len(symbols)}"
    )
    print("target weights:")
    for ticker, weight in targets.sort_values(ascending=False).items():
        print(f"  {ticker:5s} {weight:.4f}")
    if ledger.get("pending"):
        pending = ledger["pending"]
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
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--ledger", default=str(LEDGER_PATH))
    parser.add_argument("--universe", choices=("expanded", "us300"), default="expanded")
    parser.add_argument("--model", default=None)
    parser.add_argument("--symbols", default=None)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
