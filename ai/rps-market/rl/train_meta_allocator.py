"""Train a monthly meta-allocator over commodity breakout + stock top-12 momentum + cash.

Sleeves are built from the validated rule strategies, aligned monthly. A tiny
linear softmax policy maps prior-month sleeve features to weights in
(stock, commodity, cash). Training maximizes log utility on the train period
with L2 regularization; the best validation Sharpe is frozen and scored once
on test. Static 50/50 and inverse-vol blends are shown for comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backtest_market import summarize
from market_data import load_local_universe
from research_fundamentals import load_stock_prices
from research_smart_rebalance import EXPANDED_UNIVERSE
from systematic_strategy import (
    breakout_positions,
    portfolio_backtest,
    portfolio_backtest_next_open,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "mom_spread_1",
    "mom_spread_3",
    "mom_spread_6",
    "vol_spread_6",
    "corr_6",
]


def build_sleeves() -> pd.DataFrame:
    universe = load_local_universe("data/market/fred-monthly")
    fred = pd.DataFrame(
        {k: v.set_index("date")["close"] for k, v in universe.items()}
    ).sort_index().dropna()
    commodity_pos = breakout_positions(
        fred,
        lookbacks=(24,),
        target_vol=0.20,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    commodity_net, _, _ = portfolio_backtest(fred, commodity_pos, 10.0)

    raw, close, adjusted_open = load_stock_prices(EXPANDED_UNIVERSE)
    ret12 = close / close.shift(12) - 1.0
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for date in close.index:
        top = ret12.loc[date].dropna().sort_values(ascending=False).head(12)
        if len(top):
            weights.loc[date, top.index] = 1.0 / len(top)
    stock_net, _, _ = portfolio_backtest_next_open(adjusted_open, weights, 25.0)

    def by_month(series: pd.Series) -> pd.Series:
        out = series.copy()
        out.index = out.index.to_period("M")
        return out.dropna()

    commodity = by_month(commodity_net)
    stock = by_month(stock_net)
    common = commodity.index.intersection(stock.index)
    frame = pd.DataFrame({"commodity": commodity.loc[common], "stock": stock.loc[common]})
    return frame.loc[frame.index >= pd.Period("2018-02", freq="M")]


def state_features(sleeves: pd.DataFrame) -> pd.DataFrame:
    """Features at close of t use sleeve returns through t; applied to t+1."""
    r = sleeves.pct_change().fillna(0.0)
    # Actually sleeve values are monthly returns, not price levels.
    r = sleeves.copy()
    mom1_c = slices(r["commodity"], 1)
    mom1_s = slices(r["stock"], 1)
    mom3_c = slices(r["commodity"], 3)
    mom3_s = slices(r["stock"], 3)
    mom6_c = slices(r["commodity"], 6)
    mom6_s = slices(r["stock"], 6)
    vol6_c = r["commodity"].rolling(6).std() * np.sqrt(12.0)
    vol6_s = r["stock"].rolling(6).std() * np.sqrt(12.0)
    corr6 = r["commodity"].rolling(6).corr(r["stock"])
    frame = pd.DataFrame(
        {
            "mom_spread_1": mom1_s - mom1_c,
            "mom_spread_3": mom3_s - mom3_c,
            "mom_spread_6": mom6_s - mom6_c,
            "vol_spread_6": vol6_s - vol6_c,
            "corr_6": corr6,
        },
        index=sleeves.index,
    )
    # Allocate next month using data through this month-end.
    return frame.shift(1)


def slices(returns: pd.Series, window: int) -> pd.Series:
    """Cumulative simple return over the trailing window ending at row."""
    return (1.0 + returns).rolling(window).apply(np.prod, raw=True) - 1.0


def static_weights(
    sleeves: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    if mode == "50/50":
        return pd.DataFrame(
            {"stock": 0.5, "commodity": 0.5, "cash": 0.0},
            index=sleeves.index,
        )
    if mode == "inverse-vol":
        vol_c = sleeves["commodity"].rolling(6).std().replace(0, np.nan)
        vol_s = sleeves["stock"].rolling(6).std().replace(0, np.nan)
        inv_c = 1.0 / vol_c
        inv_s = 1.0 / vol_s
        total = inv_c + inv_s
        return pd.DataFrame(
            {
                "stock": (inv_s / total).fillna(0.5),
                "commodity": (inv_c / total).fillna(0.5),
                "cash": 0.0,
            },
            index=sleeves.index,
        )
    raise ValueError(mode)


def sleeve_returns(
    weights: pd.DataFrame,
    sleeves: pd.DataFrame,
    cost_bps: float = 10.0,
) -> pd.Series:
    aligned = weights.reindex(sleeves.index).fillna(0.0)
    gross = (
        aligned["stock"].to_numpy() * sleeves["stock"].to_numpy()
        + aligned["commodity"].to_numpy() * sleeves["commodity"].to_numpy()
    )
    turnover = aligned.diff().abs().sum(axis=1).fillna(0.0).to_numpy()
    return pd.Series(gross - turnover * (cost_bps / 10_000.0), index=sleeves.index)


class SoftmaxPolicy(torch.nn.Module):
    def __init__(self, input_dim: int, n_assets: int = 3):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, n_assets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.linear(x), dim=-1)


def policy_weights(
    model: SoftmaxPolicy,
    features: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    columns: list[str],
) -> pd.DataFrame:
    x = (features.to_numpy(dtype=float) - mean) / std
    with torch.no_grad():
        weights = model(torch.tensor(x, dtype=torch.float32)).numpy()
    return pd.DataFrame(weights, index=features.index, columns=columns)


def fit_policy(
    features: pd.DataFrame,
    sleeves: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
    *,
    l2: float,
    epochs: int,
    lr: float,
    cost_bps: float,
    seed: int,
    n_assets: int = 3,
) -> tuple[SoftmaxPolicy, np.ndarray, np.ndarray, float, int]:
    torch.manual_seed(seed)
    train_features = features.loc[train_mask].dropna()
    mean = train_features.mean().to_numpy()
    std = train_features.std().replace(0, 1).to_numpy()
    std = np.where(std < 1e-8, 1.0, std)

    # Only months after enough feature history are trainable; align returns.
    train_index = train_features.index
    x_train = torch.tensor(
        ((train_features.to_numpy(dtype=float) - mean) / std), dtype=torch.float32
    )
    r_stock = torch.tensor(sleeves.loc[train_index, "stock"].to_numpy(), dtype=torch.float32)
    r_comm = torch.tensor(sleeves.loc[train_index, "commodity"].to_numpy(), dtype=torch.float32)
    n = len(train_index)
    model = SoftmaxPolicy(x_train.shape[1], n_assets=n_assets)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_state = None
    best_score = -1e9
    best_epoch = 0
    val_features = features.loc[val_mask].dropna()
    val_index = val_features.index
    val_x = torch.tensor(
        ((val_features.to_numpy(dtype=float) - mean) / std), dtype=torch.float32
    )
    val_r_stock = sleeves.loc[val_index, "stock"].to_numpy()
    val_r_comm = sleeves.loc[val_index, "commodity"].to_numpy()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        w = model(x_train)
        gross = w[:, 0] * r_stock + w[:, 1] * r_comm
        turnover = torch.cat(
            [w[:1].abs().sum(dim=1), (w[1:] - w[:-1]).abs().sum(dim=1)]
        )
        net = gross - turnover * (cost_bps / 10_000.0)
        loss = -torch.log(torch.clamp(1.0 + net, min=1e-6)).mean()
        loss = loss + l2 * (model.linear.weight.pow(2).sum() + model.linear.bias.pow(2).sum())
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0 or epoch == epochs:
            with torch.no_grad():
                val_w = model(val_x).numpy()
                gross_v = val_w[:, 0] * val_r_stock + val_w[:, 1] * val_r_comm
                turnover_v = np.concatenate(
                    [
                        [np.abs(val_w[0]).sum()],
                        np.abs(np.diff(val_w, axis=0)).sum(axis=1),
                    ]
                )
                net_v = gross_v - turnover_v * (cost_bps / 10_000.0)
                vol = float(np.std(net_v) * np.sqrt(12.0))
                sharpe = float(np.mean(net_v) / np.std(net_v) * np.sqrt(12.0)) if vol > 0 else 0.0
            if sharpe > best_score:
                best_score = sharpe
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
                best_epoch = epoch
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, mean, std, best_score, best_epoch


def metric_summary(returns: pd.Series, start: str, end: str) -> dict:
    r = returns.loc[(returns.index >= pd.Period(start, freq="M")) & (returns.index <= pd.Period(end, freq="M"))]
    return summarize(r, periods_per_year=12.0)


def fmt(label: str, summary: dict) -> None:
    print(
        f"{label:28s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}%"
    )


def main(args: argparse.Namespace) -> None:
    sleeves = build_sleeves()
    features = state_features(sleeves)
    feature_dates = features.dropna().index
    feature_dates = feature_dates[feature_dates >= pd.Period(args.start, freq="M")]
    features = features.loc[feature_dates]
    r = sleeves.loc[feature_dates]

    train_mask = (feature_dates >= pd.Period(args.train_start, freq="M")) & (
        feature_dates <= pd.Period(args.train_end, freq="M")
    )
    val_mask = (feature_dates >= pd.Period(args.val_start, freq="M")) & (
        feature_dates <= pd.Period(args.val_end, freq="M")
    )
    print(
        f"overlap months={len(feature_dates)} "
        f"train={train_mask.sum()} val={val_mask.sum()} "
        f"test={(feature_dates > pd.Period(args.val_end, freq='M')).sum()}"
    )

    best = None
    columns = ["stock", "commodity"] if args.no_cash else ["stock", "commodity", "cash"]
    for l2 in [0.01, 0.1, 1.0]:
        model, mean, std, val_sharpe, best_epoch = fit_policy(
            features,
            sleeves,
            train_mask,
            val_mask,
            l2=l2,
            epochs=args.epochs,
            lr=args.lr,
            cost_bps=args.cost_bps,
            seed=args.seed,
            n_assets=len(columns),
        )
        print(f"l2={l2:g} valSharpe={val_sharpe:.3f} best_epoch={best_epoch}")
        if best is None or val_sharpe > best[0]:
            best = (val_sharpe, l2, model, mean, std, best_epoch)
    val_sharpe, l2, model, mean, std, best_epoch = best
    weights = policy_weights(model, features, mean, std, columns)
    meta_returns = sleeve_returns(weights, sleeves, args.cost_bps)

    print(f"\nchosen l2={l2} best_epoch={best_epoch} valSharpe={val_sharpe:.3f}")
    print("\nTrain / Val / Test")
    for label, start, end in [
        ("train", args.train_start, args.train_end),
        ("val", args.val_start, args.val_end),
        ("test", args.test_start, args.test_end),
    ]:
        print(f"\n{label} ({start}..{end})")
        meta = metric_summary(meta_returns, start, end)
        fmt("meta allocator", meta)
        for mode in ("50/50", "inverse-vol"):
            sw = static_weights(sleeves, mode)
            sr = sleeve_returns(sw, sleeves, args.cost_bps)
            fmt(mode, metric_summary(sr, start, end))
        fmt("commodity only", metric_summary(sleeves["commodity"], start, end))
        fmt("stock only", metric_summary(sleeves["stock"], start, end))

    # Save reusable policy artifact and summary.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "feature_columns": FEATURES,
        "asset_columns": columns,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "state": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()},
        "config": vars(args),
        "chosen_l2": l2,
        "best_epoch": best_epoch,
        "val_sharpe": val_sharpe,
        "test": metric_summary(meta_returns, args.test_start, args.test_end),
    }
    out.write_text(json.dumps(artifact, indent=2))
    print(f"\nSaved {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-09-01")
    parser.add_argument("--train-start", default="2018-09-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-start", default="2022-01-01")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--test-end", default="2026-12-31")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cash", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "weights" / "meta_allocator.json"))
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
