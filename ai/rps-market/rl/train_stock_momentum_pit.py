"""Train the stock ranker on the point-in-time S&P 500 membership universe.

Unlike train_stock_momentum.py, selection is masked to actual historical S&P
500 members each month using the cleaned historical-components panel. Features
are computed from adjusted prices with NaNs (no forward-fill); training uses
only 2019-2021, validation 2022-2023, test 2024-2026. Also checks transfer to
unseen UK and US mid-cap names.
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

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_point_in_time import (
    load_components,
    load_pit_panel,
    membership_matrix,
    run_backtest,
)
from research_wider_market import load_monthly_panel
from train_stock_momentum import (
    FEATURES,
    Ranker,
    build_panels,
    make_weights,
    feature_matrix,
)

ROOT = Path(__file__).resolve().parents[1]


def date_eligible(panels: dict[str, pd.DataFrame], date) -> tuple[np.ndarray, list[str]]:
    symbols = list(panels["ret_12"].columns)
    values = np.column_stack(
        [panels[name].loc[date, symbols].to_numpy(dtype=float) for name in FEATURES]
    )
    finite = np.isfinite(values).all(axis=1)
    return values[finite], [symbols[i] for i in np.where(finite)[0]]


def evaluate_weights(
    weights: pd.DataFrame,
    adj_open: pd.DataFrame,
    *,
    start: str,
    end: str,
    cost_bps: float = 25.0,
) -> tuple[dict, pd.Series]:
    net, held, turnover, missing = run_backtest(
        adj_open, weights, fill_missing=0.0
    )
    start_period, end_period = pd.Period(start, "M"), pd.Period(end, "M")
    mask = (net.index >= start_period) & (net.index <= end_period) & net.notna()
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return summary, net


def make_pit_weights(
    model: Ranker,
    panels: dict[str, pd.DataFrame],
    dates: list,
    membership: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    top_n: int,
) -> pd.DataFrame:
    symbols = list(panels["ret_12"].columns)
    weights = pd.DataFrame(0.0, index=panels["ret_12"].index, columns=symbols)
    with torch.no_grad():
        for date in dates:
            matrix, eligible = date_eligible(panels, date)
            member_mask = (
                membership.loc[date]
                .reindex(eligible)
                .fillna(False)
                .astype(bool)
                .to_numpy()
            )
            if member_mask.sum() < top_n:
                continue
            x = (matrix[member_mask] - mean) / std
            scores = model(torch.tensor(x, dtype=torch.float32)).numpy()
            eligible_members = [s for s, ok in zip(eligible, member_mask) if ok]
            chosen = np.argsort(-scores)[:top_n]
            weights.loc[date, [eligible_members[i] for i in chosen]] = 1.0 / top_n
    return weights


def print_row(name: str, summary: dict) -> None:
    print(
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}%"
    )


def evaluate_unseen_names(
    model: Ranker,
    mean: np.ndarray,
    std: np.ndarray,
    top_n: int,
    start: str = "2024-01",
    end: str = "2026-12",
) -> dict:
    results = {}
    uk_frames = {
        p.name.replace(".LON_monthly.csv", ""): p
        for p in sorted((ROOT / "data/market/stocks_global").glob("*_monthly.csv"))
    }
    uk_adj, uk_open, _ = load_monthly_panel(uk_frames, drop_last_partial=True)
    us_tickers = json.loads(
        (ROOT / "data/market/panel/us_unseen_sp400_tickers.json").read_text()
    )
    us_adj, us_open, _ = load_monthly_panel(
        {
            t: ROOT / "data/market/stocks" / f"{t}_monthly.csv"
            for t in us_tickers
        }
    )
    for label, adj, open_, choose_n in [
        ("UK21 unseen", uk_adj, uk_open, 8),
        ("US80 midcap unseen", us_adj, us_open, 20),
    ]:
        panels = build_panels(adj)
        dates = [
            d
            for d in adj.index
            if pd.Period(start, "M") <= d <= pd.Period(end, "M")
        ]
        weights = make_weights(
            model, panels, dates, list(adj.columns), mean, std, choose_n
        )
        net, held, turnover = run_backtest(open_, weights, fill_missing=0.0)[:3]
        mask = (
            (net.index >= pd.Period(start, "M"))
            & (net.index <= pd.Period(end, "M"))
            & net.notna()
        )
        summary = summarize(
            net[mask],
            held.loc[net.index[mask]].abs().sum(axis=1),
            turnover.loc[net.index[mask]],
            periods_per_year=12.0,
        )
        ew_weights = pd.DataFrame(
            1.0 / adj.shape[1], index=adj.index, columns=adj.columns
        )
        ew_net, _, _ = run_backtest(open_, ew_weights, fill_missing=0.0)[:3]
        ew_summary = summarize(
            ew_net[
                (ew_net.index >= pd.Period(start, "M"))
                & (ew_net.index <= pd.Period(end, "M"))
                & ew_net.notna()
            ],
            periods_per_year=12.0,
        )
        results[label] = {"model": summary, "equal_weight": ew_summary}
        print_row(f"{label} top{choose_n} model", summary)
        print_row(f"{label} EW", ew_summary)
    return results


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    dates, sets, _ = load_components()
    adj, adj_open = load_pit_panel()
    membership = membership_matrix(dates, sets, adj.index, adj.columns)
    panels = build_panels(adj)
    batch_dates = []
    for date in adj.index:
        matrix, eligible = date_eligible(panels, date)
        member_mask = (
            membership.loc[date]
            .reindex(eligible)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        if member_mask.sum() >= 20:
            batch_dates.append((date, matrix, eligible, member_mask))
    print(
        f"PIT training panel tickers={adj.shape[1]} dates_with_>=20_members="
        f"{len(batch_dates)}"
    )
    train = [
        b for b in batch_dates if pd.Period("2019-01", "M") <= b[0] <= pd.Period("2021-12", "M")
    ]
    val_dates = [
        b[0] for b in batch_dates if pd.Period("2022-01", "M") <= b[0] <= pd.Period("2023-12", "M")
    ]
    test_dates = [
        b[0] for b in batch_dates if pd.Period("2024-01", "M") <= b[0] <= pd.Period("2026-12", "M")
    ]
    print(f"train={len(train)} val={len(val_dates)} test={len(test_dates)}")

    train_rows = np.concatenate(
        [matrix[mask] for _, matrix, _, mask in train], axis=0
    )
    mean = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std[std < 1e-8] = 1.0

    model = Ranker(len(FEATURES), 64)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = []
    for date, matrix, eligible, mask in train:
        x = torch.tensor((matrix[mask] - mean) / std, dtype=torch.float32)
        members = [s for s, ok in zip(eligible, mask) if ok]
        ret12 = panels["ret_12"].loc[date, members].to_numpy(dtype=float)
        target_idx = np.argsort(-ret12)[:20]
        batches.append((x, torch.tensor(target_idx, dtype=torch.long)))

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1e9
    best_epoch = 0
    started = time.time()
    for epoch in range(1, 201):
        model.train()
        for index in np.random.permutation(len(batches)):
            x, target_idx = batches[int(index)]
            scores = model(x)
            loss = torch.logsumexp(scores, dim=0) - scores[target_idx].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 20 == 0 or epoch == 200:
            model.eval()
            val_weights = make_pit_weights(
                model, panels, val_dates, membership, mean, std, 20
            )
            val_summary, _ = evaluate_weights(
                val_weights, adj_open, start="2022-01", end="2023-12"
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
    model.eval()
    test_weights = make_pit_weights(
        model, panels, test_dates, membership, mean, std, 20
    )
    test_summary, _ = evaluate_weights(
        test_weights, adj_open, start="2024-01", end="2026-12"
    )
    teacher_weights = pd.DataFrame(
        0.0, index=adj.index, columns=adj.columns
    )
    for date in test_dates:
        matrix, eligible = date_eligible(panels, date)
        member_mask = (
            membership.loc[date]
            .reindex(eligible)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        members = [s for s, ok in zip(eligible, member_mask) if ok]
        ret12 = panels["ret_12"].loc[date, members].dropna()
        chosen = ret12.sort_values(ascending=False).head(20)
        if len(chosen) == 20:
            teacher_weights.loc[date, list(chosen.index)] = 1.0 / 20
    teacher_summary, _ = evaluate_weights(
        teacher_weights, adj_open, start="2024-01", end="2026-12"
    )
    print(f"\nbest epoch={best_epoch} valSharpe={best_score:.3f}")
    print_row("PIT trained ranker top20 (test)", test_summary)
    print_row("PIT top20 teacher (test)", teacher_summary)

    unseen = evaluate_unseen_names(model, mean, std, 20)
    artifact = {
        "feature_columns": FEATURES,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "hidden": 64,
        "state": {
            key: value.detach().cpu().tolist()
            for key, value in best_state.items()
        },
        "config": {
            "universe": "pit_sp500_historical_members",
            "top_n": 20,
            "train": "2019-01..2021-12",
            "val": "2022-01..2023-12",
            "test": "2024-01..2026-12",
            "cost_bps": 25.0,
        },
        "validation": {"best_epoch": best_epoch, "best_sharpe": best_score},
        "test": test_summary,
        "teacher_test": teacher_summary,
        "unseen_names": unseen,
    }
    out = ROOT / "weights/stock_momentum_policy_pit.json"
    out.write_text(json.dumps(artifact, indent=2))
    (ROOT / "data/market/panel/pit_ranker_results.json").write_text(
        json.dumps(
            {
                "validation": artifact["validation"],
                "test": test_summary,
                "teacher_test": teacher_summary,
                "unseen_names": unseen,
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
