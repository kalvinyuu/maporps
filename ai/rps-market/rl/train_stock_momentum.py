"""Train a cross-sectional stock ranker on the expanded 50-stock 12m momentum teacher.

The model scores all 50 stocks each month; the top 12 scores are equal-weighted
and filled at the next month's adjusted open. Training uses only the train
window, checkpoint selection uses validation, test is scored once.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from backtest_market import print_summary, summarize
from market_data import fetch_stockanalysis_history
from market_panel import WIDER_STOCKS
from research_smart_rebalance import EXPANDED_UNIVERSE, equal_weight
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "mom3_pct",
    "mom6_pct",
    "mom12_pct",
    "vol12",
    "vol_pct",
    "ma10_dist",
    "ma12_dist",
    "brk12",
    "high12_dist",
    "rsi14",
]


class Ranker(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def rsi_panel(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def build_panels(adj: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ret = adj.pct_change(fill_method=None)
    ret3 = adj.pct_change(3, fill_method=None)
    ret6 = adj.pct_change(6, fill_method=None)
    ret12 = adj.pct_change(12, fill_method=None)
    vol12 = ret.rolling(12).std() * np.sqrt(12.0)
    ma10 = adj.rolling(10).mean()
    ma12 = adj.rolling(12).mean()
    max12 = adj.rolling(12).max()
    return {
        "ret_1": ret,
        "ret_3": ret3,
        "ret_6": ret6,
        "ret_12": ret12,
        "mom3_pct": ret3.rank(axis=1, pct=True),
        "mom6_pct": ret6.rank(axis=1, pct=True),
        "mom12_pct": ret12.rank(axis=1, pct=True),
        "vol12": vol12,
        "vol_pct": vol12.rank(axis=1, pct=True),
        "ma10_dist": adj / ma10 - 1.0,
        "ma12_dist": adj / ma12 - 1.0,
        "brk12": (adj >= adj.shift(1).rolling(12).max()).astype(float),
        "high12_dist": adj / max12 - 1.0,
        "rsi14": rsi_panel(adj, 14),
    }


def feature_matrix(
    panels: dict[str, pd.DataFrame],
    date: pd.Timestamp,
    symbols: list[str],
) -> np.ndarray:
    blocks = [panels[name].loc[date, symbols].to_numpy(dtype=float) for name in FEATURES]
    return np.column_stack(blocks)


def valid_dates(panels: dict[str, pd.DataFrame], index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    dates = []
    for date in index:
        matrix = feature_matrix(panels, date, list(panels[FEATURES[0]].columns))
        if np.isfinite(matrix).all():
            dates.append(date)
    return dates


def teacher_selection(ret12: pd.Series, top_n: int) -> list[str]:
    return list(ret12.dropna().sort_values(ascending=False).head(top_n).index)


def make_weights(
    model: Ranker,
    panels: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    symbols: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    top_n: int,
) -> pd.DataFrame:
    weights = pd.DataFrame(0.0, index=panels["ret_12"].index, columns=symbols)
    with torch.no_grad():
        for date in dates:
            x = (feature_matrix(panels, date, symbols) - mean) / std
            scores = model(torch.tensor(x, dtype=torch.float32)).numpy()
            chosen = np.argsort(-scores)[:top_n]
            weights.loc[date, [symbols[i] for i in chosen]] = 1.0 / top_n
    return weights


def evaluate(
    weights: pd.DataFrame,
    adjusted_open: pd.DataFrame,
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
    return summary, net


def load_panel_prices(symbols: list[str], refresh: bool = False):
    raw_close = {}
    adj_close = {}
    adj_open = {}
    for ticker in symbols:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=ROOT / "data" / "market" / "stocks",
            refresh=refresh,
            kind="s",
        )
        frame = frame.set_index("date")
        frame.index = frame.index.to_period("M").to_timestamp()
        frame = frame[~frame.index.duplicated(keep="last")]
        raw_close[ticker] = frame["close"]
        adj_close[ticker] = frame["adj_close"]
        adj_open[ticker] = frame["open"] * frame["adj_close"] / frame["close"]
    common = sorted(
        set.intersection(*(set(series.index) for series in raw_close.values()))
    )
    return (
        pd.DataFrame(raw_close).loc[common].dropna(),
        pd.DataFrame(adj_close).loc[common].dropna(),
        pd.DataFrame(adj_open).loc[common].dropna(),
    )


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.universe == "us300":
        universe = json.loads(
            (ROOT / "data" / "market" / "panel" / "us300_tickers.json").read_text()
        )
    else:
        universe = WIDER_STOCKS if args.universe == "wider" else EXPANDED_UNIVERSE
    raw, adj, adjusted_open = load_panel_prices(universe, refresh=args.refresh)
    symbols = list(adj.columns)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    train_dates = [d for d in dates if d <= pd.Timestamp(args.train_end) and d >= pd.Timestamp(args.train_start)]
    val_dates = [d for d in dates if d >= pd.Timestamp(args.val_start) and d <= pd.Timestamp(args.val_end)]
    test_dates = [d for d in dates if d >= pd.Timestamp(args.test_start) and d <= pd.Timestamp(args.test_end)]
    print(
        f"stocks={len(symbols)} train_dates={len(train_dates)} "
        f"val_dates={len(val_dates)} test_dates={len(test_dates)} "
        f"({pd.Timestamp(args.train_start).date()}..{pd.Timestamp(args.test_end).date()})"
    )

    # Standardize using train rows only.
    train_rows = np.concatenate(
        [feature_matrix(panels, date, symbols) for date in train_dates], axis=0
    )
    mean = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std[std < 1e-8] = 1.0

    model = Ranker(len(FEATURES), args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    batches = []
    for date in train_dates:
        x = torch.tensor(
            (feature_matrix(panels, date, symbols) - mean) / std,
            dtype=torch.float32,
        )
        target = teacher_selection(panels["ret_12"].loc[date], args.top_n)
        idx = torch.tensor([symbols.index(s) for s in target], dtype=torch.long)
        batches.append((x, idx))

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1e9
    best_epoch = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = np.random.permutation(len(batches))
        for index in permutation:
            x, target_idx = batches[int(index)]
            scores = model(x)
            # Cross-entropy between softmax scores and uniform top-N teacher.
            loss = torch.logsumexp(scores, dim=0) - scores[target_idx].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_weights = make_weights(
                model, panels, val_dates, symbols, mean, std, args.top_n
            )
            val_summary, _ = evaluate(
                val_weights, adjusted_open, args.val_start, args.val_end, args.cost_bps
            )
            score = float(val_summary["sharpe"])
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
            print(
                f"epoch {epoch:03d} valSharpe={score:.3f} "
                f"valCAGR={val_summary['cagr'] * 100:.2f}% "
                f"valDD={val_summary['max_drawdown'] * 100:.1f}% "
                f"best={best_score:.3f}@{best_epoch} elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    test_weights = make_weights(
        model, panels, test_dates, symbols, mean, std, args.top_n
    )
    test_summary, test_returns = evaluate(
        test_weights, adjusted_open, args.test_start, args.test_end, args.cost_bps
    )
    # Exact teacher baseline on the same unseen test period.
    teacher_weights = pd.DataFrame(0.0, index=adj.index, columns=symbols)
    for date in test_dates:
        for ticker in teacher_selection(panels["ret_12"].loc[date], args.top_n):
            teacher_weights.loc[date, ticker] = 1.0 / args.top_n
    teacher_summary, _ = evaluate(
        teacher_weights, adjusted_open, args.test_start, args.test_end, args.cost_bps
    )
    print(
        f"\nbest epoch={best_epoch} valSharpe={best_score:.3f}"
    )
    print_summary("trained stock momentum ranker (test)", test_summary, test_returns)
    print(
        f"\nExact top-{args.top_n} momentum teacher test: "
        f"CAGR={teacher_summary['cagr'] * 100:.2f}% "
        f"vol={teacher_summary['vol'] * 100:.2f}% "
        f"Sharpe={teacher_summary['sharpe']:.2f} "
        f"maxDD={teacher_summary['max_drawdown'] * 100:.1f}%"
    )

    out = Path(args.out) if args.out else (
        ROOT / "weights" / (
            f"stock_momentum_policy_{args.universe}.json"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "feature_columns": FEATURES,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "hidden": args.hidden,
        "state": {
            key: value.detach().cpu().tolist()
            for key, value in best_state.items()
        },
        "config": vars(args),
        "validation": {"best_epoch": best_epoch, "best_sharpe": best_score},
        "test": test_summary,
        "teacher_test": teacher_summary,
    }
    out.write_text(json.dumps(artifact, indent=2))
    print(f"\nSaved stock ranker artifact to {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-start", default="2018-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-start", default="2022-01-01")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--test-end", default="2026-12-31")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--universe", choices=("base", "wider", "us300"), default="wider")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
