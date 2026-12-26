"""Quant-focused PyTorch experiment: a GRU time-series stats model emits a
3-quantile (10/50/90) forecast of each stock's next-month cross-sectional return
rank; a decision layer turns the forecast into a risk-sized top-N portfolio.

Same walk-forward split and 25 bps next-open cost as train_stock_momentum.py.
Train 2018-2021, pick epoch + weighting on val 2022-2023, score test once.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from backtest_market import print_summary, summarize
from market_panel import WIDER_STOCKS
from research_smart_rebalance import EXPANDED_UNIVERSE
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import (
    FEATURES,
    ROOT,
    build_panels,
    feature_matrix,
    load_panel_prices,
    valid_dates,
)

QUANTILES = (0.1, 0.5, 0.9)


def universe_symbols(name: str) -> list[str]:
    if name == "us300":
        return json.loads(
            (ROOT / "data" / "market" / "panel" / "us300_tickers.json").read_text()
        )
    return WIDER_STOCKS if name == "wider" else EXPANDED_UNIVERSE


def pinball(pred, target):
    losses = []
    for k, q in enumerate(QUANTILES):
        e = target - pred[:, k]
        losses.append(torch.maximum(q * e, (q - 1.0) * e).mean())
    return sum(losses) / len(losses)


class QuantGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, len(QUANTILES))

    def forward(self, x):  # x: [N, L, F]
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def evaluate(weights, adjusted_open, start, end, cost_bps):
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, cost_bps)
    mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
    net = net.loc[mask]
    summary = summarize(
        net, held.loc[net.index].abs().sum(axis=1), turnover.loc[net.index], periods_per_year=12.0
    )
    return summary, net


def weights_from_scores(scores: np.ndarray, dates, symbols, top_n, mode):
    out = pd.DataFrame(0.0, index=dates, columns=symbols)
    q50 = scores[:, :, 1]
    q90 = scores[:, :, 2]
    q10 = scores[:, :, 0]
    for i, d in enumerate(dates):
        chosen = np.argsort(-q50[i], kind="stable")[:top_n]
        if mode == "equal":
            w = np.ones(len(chosen)) / len(chosen)
        else:
            # inverse forecast uncertainty weighting; small spread = more confidence
            spread = np.maximum(q90[i, chosen] - q10[i, chosen], 1e-3)
            raw = 1.0 / spread
            w = raw / raw.sum()
        out.loc[d, [symbols[k] for k in chosen]] = w
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=("base", "wider", "us300"), default="wider")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    symbols = universe_symbols(args.universe)
    raw, adj, adjusted_open = load_panel_prices(symbols)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    fwd = (adjusted_open.shift(-2) / adjusted_open.shift(-1) - 1.0).loc[dates, symbols]
    date_pos = {d: i for i, d in enumerate(dates)}
    feats = np.stack(
        [feature_matrix(panels, d, symbols) for d in dates], axis=0
    )  # [D, N, F]
    D, N, Fdim = feats.shape
    ret_rank = fwd.rank(axis=1, pct=True).to_numpy()  # [D, N]
    splits = {
        "train": ("2018-01-01", "2021-12-31"),
        "val": ("2022-01-01", "2023-12-31"),
        "test": ("2024-01-01", "2026-12-31"),
    }
    idx = {}
    for name, (a, b) in splits.items():
        idx[name] = [
            date_pos[d]
            for d in dates
            if pd.Timestamp(a) <= d <= pd.Timestamp(b)
        ]
    # Drop last 2 train dates so the forward-return label stays within train.
    train_idx = [i for i in idx["train"] if fwd.iloc[i].notna().all()][:-2]
    # Standardize features on train rows only.
    train_matrix = feats[train_idx].reshape(-1, Fdim)
    mean = train_matrix.mean(axis=0)
    std = train_matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    feats = (feats - mean) / std

    x = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor(np.nan_to_num(ret_rank, nan=0.5), dtype=torch.float32)

    def seq_batch(date_indices):
        seqs = []
        targets = []
        for di in date_indices:
            start = max(0, di - args.lookback + 1)
            chunk = x[start : di + 1]  # [L, N, F]
            if chunk.shape[0] < args.lookback:
                pad = chunk[0:1].repeat(args.lookback - chunk.shape[0], 1, 1)
                chunk = torch.cat([pad, chunk], dim=0)
            seqs.append(chunk.permute(1, 0, 2))  # [N, L, F]
            targets.append(y[di])
        return torch.stack(seqs), torch.stack(targets)  # [T, N, L, F], [T, N]

    x_train, y_train = seq_batch(train_idx)
    x_val, y_val = seq_batch(idx["val"])
    x_test, y_test = seq_batch(idx["test"])
    val_dates = [dates[i] for i in idx["val"]]
    test_dates = [dates[i] for i in idx["test"]]

    model = QuantGRU(Fdim, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1e9
    best_epoch = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_idx))
        total_loss = 0.0
        for b in range(0, len(perm), 8):
            batch_idx = perm[b : b + 8]
            xb = x_train[batch_idx].reshape(-1, args.lookback, Fdim)
            yb = y_train[batch_idx].reshape(-1)
            pred = model(xb)
            loss = pinball(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(batch_idx)
        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val.reshape(-1, args.lookback, Fdim)).reshape(
                    len(idx["val"]), N, len(QUANTILES)
                ).numpy()
                val_loss = pinball(
                    torch.tensor(val_pred.reshape(-1, len(QUANTILES))),
                    y_val.reshape(-1),
                ).item()
            val_scores = {}
            for mode in ("equal", "inv_vol"):
                w = weights_from_scores(val_pred, val_dates, symbols, args.top_n, mode)
                summary, _ = evaluate(
                    w, adjusted_open, splits["val"][0], splits["val"][1], args.cost_bps
                )
                val_scores[mode] = float(summary["sharpe"])
            score = max(val_scores.values())
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"epoch {epoch:03d} trainPinball={total_loss / len(train_idx):.4f} "
                f"valPinball={val_loss:.4f} valSharpe={val_scores} best={best_score:.3f}@{best_epoch} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val.reshape(-1, args.lookback, Fdim)).reshape(
            len(idx["val"]), N, len(QUANTILES)
        ).numpy()
        test_pred = model(x_test.reshape(-1, args.lookback, Fdim)).reshape(
            len(idx["test"]), N, len(QUANTILES)
        ).numpy()
    # Choose weighting mode on val only.
    mode_scores = {}
    for mode in ("equal", "inv_vol"):
        w = weights_from_scores(val_pred, val_dates, symbols, args.top_n, mode)
        s, _ = evaluate(w, adjusted_open, splits["val"][0], splits["val"][1], args.cost_bps)
        mode_scores[mode] = s
    mode = max(mode_scores, key=lambda m: mode_scores[m]["sharpe"])
    w_test = weights_from_scores(test_pred, test_dates, symbols, args.top_n, mode)
    test_summary, test_ret = evaluate(
        w_test, adjusted_open, splits["test"][0], splits["test"][1], args.cost_bps
    )
    # Quantile coverage on test: realized rank should sit inside [q10, q90] ~80%.
    y_test_np = y_test.numpy()
    covered = np.mean((y_test_np >= test_pred[:, :, 0]) & (y_test_np <= test_pred[:, :, 2]))
    print(
        f"\nchosen mode={mode} best_epoch={best_epoch} "
        f"val={ {m: round(s['sharpe'], 3) for m, s in mode_scores.items()} } "
        f"testQuantileCoverage={covered:.3f} (target 0.8)"
    )
    print_summary("torch quant GRU test", test_summary, test_ret)
    out = ROOT / "data" / "market" / "panel" / f"torch_quant_{args.universe}.json"
    out.write_text(
        json.dumps(
            {
                "universe": args.universe,
                "best_epoch": best_epoch,
                "weight_mode": mode,
                "val": {m: {k: float(v) for k, v in s.items()} for m, s in mode_scores.items()},
                "test": {k: float(v) for k, v in test_summary.items()},
                "test_quantile_coverage": float(covered),
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
