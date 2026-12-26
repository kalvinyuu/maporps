"""Walk-forward validation of the quant GRU stats model.

For each test year Y (2022..2026): train on data through Y-2, validate epoch and
weighting on Y-1, predict Y. Predictions are averaged over seeds (quantile
ensemble). The assembled 2022-2026 weights are then backtested with 25 bps
next-open costs and compared with the teacher rule and the fixed torch ranker.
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

from backtest_market import print_summary, summarize
from research_torch_quant import QUANTILES, QuantGRU, evaluate, pinball, weights_from_scores
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import (
    FEATURES,
    ROOT,
    build_panels,
    feature_matrix,
    load_panel_prices,
    valid_dates,
)


def universe_symbols(name: str) -> list[str]:
    if name == "us300":
        return json.loads(
            (ROOT / "data" / "market" / "panel" / "us300_tickers.json").read_text()
        )
    from market_panel import WIDER_STOCKS
    from research_smart_rebalance import EXPANDED_UNIVERSE

    return WIDER_STOCKS if name == "wider" else EXPANDED_UNIVERSE


def train_one(x_train, y_train, lookback, hidden, epochs, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = QuantGRU(x_train.shape[-1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1e9
    best_epoch = 0
    T = x_train.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(T)
        for b in range(0, T, 8):
            idx = perm[b : b + 8]
            xb = x_train[idx].reshape(-1, lookback, x_train.shape[-1])
            yb = y_train[idx].reshape(-1)
            loss = pinball(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_train[:1].reshape(-1, lookback, x_train.shape[-1]))
            # only a smoke forward; real val is done by the caller after training.
            best_epoch = epoch
    best_state = copy.deepcopy(model.state_dict())
    return model, best_epoch


def train_with_val(x_train, y_train, x_val, val_dates, y_val, symbols, adjusted_open, val_start, val_end, args):
    best = None
    for seed in range(args.seeds):
        torch.manual_seed(args.seed + seed)
        np.random.seed(args.seed + seed)
        model = QuantGRU(x_train.shape[-1], args.hidden)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_seed = (-1e9, None, 0)
        for epoch in range(1, args.epochs + 1):
            model.train()
            T = x_train.shape[0]
            perm = torch.randperm(T)
            for b in range(0, T, 8):
                idx = perm[b : b + 8]
                xb = x_train[idx].reshape(-1, args.lookback, x_train.shape[-1])
                yb = y_train[idx].reshape(-1)
                loss = pinball(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if epoch % 10 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    vp = model(x_val.reshape(-1, args.lookback, x_train.shape[-1])).reshape(
                        len(val_dates), len(symbols), len(QUANTILES)
                    ).numpy()
                scores = {}
                for mode in ("equal", "inv_vol"):
                    w = weights_from_scores(vp, val_dates, symbols, args.top_n, mode)
                    s, _ = evaluate(w, adjusted_open, val_start, val_end, args.cost_bps)
                    scores[mode] = float(s["sharpe"])
                score = max(scores.values())
                if score > best_seed[0]:
                    best_seed = (score, copy.deepcopy(model.state_dict()), epoch)
        model.load_state_dict(best_seed[1])
        model.eval()
        yield model, best_seed[0], best_seed[2]


def seq_batch(x_all, y_all, date_indices, lookback):
    seqs, targets = [], [y_all[i] for i in date_indices]
    for di in date_indices:
        start = max(0, di - lookback + 1)
        chunk = x_all[start : di + 1]
        if chunk.shape[0] < lookback:
            pad = chunk[0:1].repeat(lookback - chunk.shape[0], 1, 1)
            chunk = torch.cat([pad, chunk], dim=0)
        seqs.append(chunk.permute(1, 0, 2))
    return torch.stack(seqs), torch.stack(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=("base", "wider", "us300"), default="us300")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    symbols = universe_symbols(args.universe)
    raw, adj, adjusted_open = load_panel_prices(symbols)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    N = len(symbols)
    fwd = (adjusted_open.shift(-2) / adjusted_open.shift(-1) - 1.0).loc[dates, symbols]
    ret_rank = fwd.rank(axis=1, pct=True).to_numpy()
    y_all = torch.tensor(np.nan_to_num(ret_rank, nan=0.5), dtype=torch.float32)
    feats_raw = np.stack([feature_matrix(panels, d, symbols) for d in dates], axis=0)
    date_ts = pd.DatetimeIndex(dates)
    print(
        f"walk-forward universe={args.universe} symbols={N} dates={len(dates)} "
        f"seeds={args.seeds} epochs={args.epochs}",
        flush=True,
    )

    all_weights = pd.DataFrame(0.0, index=adjusted_open.index, columns=symbols)
    coverage_hits = 0
    coverage_n = 0
    fold_log = []
    pred_dates = []
    pred_blocks = []
    t0 = time.time()
    for year in range(2022, 2027):
        train_idx = [
            i for i, d in enumerate(dates)
            if d <= pd.Timestamp(f"{year - 2}-12-31") and fwd.iloc[i].notna().all()
        ][:-2]
        val_idx = [i for i, d in enumerate(dates) if d.year == year - 1]
        test_idx = [i for i, d in enumerate(dates) if d.year == year]
        # Standardize with train rows only.
        train_rows = feats_raw[train_idx].reshape(-1, feats_raw.shape[-1])
        mean = train_rows.mean(axis=0)
        std = train_rows.std(axis=0)
        std[std < 1e-8] = 1.0
        x_all = torch.tensor((feats_raw - mean) / std, dtype=torch.float32)
        x_train, y_train = seq_batch(x_all, y_all, train_idx, args.lookback)
        x_val, y_val = seq_batch(x_all, y_all, val_idx, args.lookback)
        x_test, y_test = seq_batch(x_all, y_all, test_idx, args.lookback)
        val_dates = [dates[i] for i in val_idx]
        test_dates = [dates[i] for i in test_idx]
        models = []
        seeds_val = []
        for model, vscore, vepoch in train_with_val(
            x_train, y_train, x_val, val_dates, y_val, symbols, adjusted_open,
            f"{year - 1}-01-01", f"{year - 1}-12-31", args,
        ):
            models.append((model, vscore, vepoch))
            seeds_val.append(round(vscore, 3))
        with torch.no_grad():
            val_pred = np.mean(
                [
                    m(x_val.reshape(-1, args.lookback, x_all.shape[-1])).reshape(
                        len(val_dates), N, len(QUANTILES)
                    ).numpy()
                    for m, _, _ in models
                ],
                axis=0,
            )
            test_pred = np.mean(
                [
                    m(x_test.reshape(-1, args.lookback, x_all.shape[-1])).reshape(
                        len(test_dates), N, len(QUANTILES)
                    ).numpy()
                    for m, _, _ in models
                ],
                axis=0,
            )
        val_scores = {}
        for mode in ("equal", "inv_vol"):
            w = weights_from_scores(val_pred, val_dates, symbols, args.top_n, mode)
            s, _ = evaluate(w, adjusted_open, f"{year - 1}-01-01", f"{year - 1}-12-31", args.cost_bps)
            val_scores[mode] = float(s["sharpe"])
        mode = max(val_scores, key=lambda m: val_scores[m])
        w_year = weights_from_scores(test_pred, test_dates, symbols, args.top_n, mode)
        all_weights.loc[w_year.index] = w_year
        pred_dates.extend(test_dates)
        pred_blocks.append(test_pred)
        y_test_np = y_test.numpy()
        hit = int(np.sum((y_test_np >= test_pred[:, :, 0]) & (y_test_np <= test_pred[:, :, 2])))
        coverage_hits += hit
        coverage_n += y_test_np.size
        fold_log.append(
            {
                "year": year,
                "train_dates": len(train_idx),
                "val_dates": len(val_idx),
                "test_dates": len(test_idx),
                "seed_val": seeds_val,
                "val_mode_sharpe": {k: round(v, 3) for k, v in val_scores.items()},
                "mode": mode,
            }
        )
        print(f"fold {year}: {fold_log[-1]} elapsed={time.time() - t0:.1f}s", flush=True)

    start, end = "2022-01-01", "2026-12-31"
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, all_weights, args.cost_bps)
    mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
    net = net.loc[mask]
    wf_summary = summarize(
        net, held.loc[net.index].abs().sum(axis=1), turnover.loc[net.index], periods_per_year=12.0
    )
    print(
        f"\nwalk-forward {args.universe} ({len(net)} months) "
        f"quantileCoverage={coverage_hits / coverage_n:.3f} (target 0.8)"
    )
    print_summary("walk-forward quant GRU ensemble", wf_summary, net)

    # Teacher baseline over the same 2022-2026 period (weights on every signal date).
    teacher_w = pd.DataFrame(0.0, index=adjusted_open.index, columns=symbols)
    for d in dates:
        if pd.Timestamp(start) <= d <= pd.Timestamp(end):
            chosen = panels["ret_12"].loc[d].nlargest(args.top_n).index
            for s in chosen:
                teacher_w.loc[d, s] = 1.0 / args.top_n
    tnet, theld, tturn = portfolio_backtest_next_open(adjusted_open, teacher_w, args.cost_bps)
    tmask = (tnet.index >= pd.Timestamp(start)) & (tnet.index <= pd.Timestamp(end)) & tnet.notna()
    tnet = tnet.loc[tmask]
    teacher_summary = summarize(
        tnet, theld.loc[tnet.index].abs().sum(axis=1), tturn.loc[tnet.index], periods_per_year=12.0
    )
    print(
        f"\nteacher same period: CAGR={teacher_summary['cagr']*100:.2f}% "
        f"Sharpe={teacher_summary['sharpe']:.2f} maxDD={teacher_summary['max_drawdown']*100:.1f}%"
    )
    np.savez(
        ROOT / "data" / "market" / "panel" / f"torch_quant_wf_preds_{args.universe}.npz",
        dates=np.array([np.datetime64(pd.Timestamp(d)) for d in pred_dates]),
        preds=np.concatenate(pred_blocks, axis=0),
    )
    out = ROOT / "data" / "market" / "panel" / f"torch_quant_wf_{args.universe}.json"
    out.write_text(
        json.dumps(
            {
                "universe": args.universe,
                "folds": fold_log,
                "walk_forward": {k: float(v) for k, v in wf_summary.items()},
                "teacher": {k: float(v) for k, v in teacher_summary.items()},
                "quantile_coverage": coverage_hits / coverage_n,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
