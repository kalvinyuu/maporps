"""Unified model v1: shared trunk trained on RPS + futures + FRED + PIT stocks.

One model, multiple market panels and RPS task head:
- RPS expert BC (op/contract/stake head)
- 20y commodity futures monthly asset panel (market gate head)
- FRED/IMF long-history commodity monthly panel
- point-in-time S&P 500 member stock-month panel
Train <=2017, val 2018-21, test 2022-26 (market); external ETF 2020-26 check.
Old weights remain untouched; this writes weights/unified_model_v1.json.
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

from experiment_rps_pretrain_market import (
    FEATURE_NAMES,
    baseline_metrics,
    build_market_dataset,
    collect_rps,
    feature_frames,
    gate_metrics,
    roc_auc,
)
from research_breakout_upgrade import build_positions, load_futures_monthly
from research_point_in_time import (
    load_components,
    load_pit_panel,
    membership_matrix,
)
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from train_market_ppo import load_commodities
from train_ppo import factor_ce
from train_unified_model import (
    predict_market_panel,
    rps_op_accuracy,
    train_seed,
)

ROOT = Path(__file__).resolve().parents[1]


def vector_dataset(
    close: pd.DataFrame,
    forward: pd.DataFrame,
    mask: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dates, symbols, X, y) from close/forward panels."""
    frames = feature_frames(close)
    arr = np.stack([frames[name].to_numpy(dtype=np.float32) for name in FEATURE_NAMES], axis=-1)
    fwd = forward.to_numpy(dtype=np.float32)
    valid = np.isfinite(arr).all(axis=2) & np.isfinite(fwd)
    if mask is not None:
        valid &= mask.to_numpy(dtype=bool)
    ii, jj = np.where(valid)
    dates = np.asarray(close.index[ii])
    symbols = np.asarray([close.columns[j] for j in jj])
    X = arr[ii, jj]
    y = (fwd[ii, jj] > 0.0).astype(np.float32)
    return dates, symbols, X, y


def build_fred_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    close = load_commodities()
    close.index = close.index.to_period("M")
    forward = close.shift(-1) / close - 1.0
    return vector_dataset(close, forward)


def build_stock_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    comp_dates, sets, _ = load_components()
    adj, opn = load_pit_panel()
    members = membership_matrix(comp_dates, sets, adj.index, adj.columns)
    forward = opn.shift(-2) / opn.shift(-1) - 1.0
    return vector_dataset(adj, forward, members)


def eval_auc_panel(model, mean, std, X, y) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.market_logits(
            torch.tensor((X - mean) / std, dtype=torch.float32)
        )
        p = torch.sigmoid(logits).numpy()
    return roc_auc(y, p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rps-episodes", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    started = time.time()

    print(f"collecting RPS expert data ({args.rps_episodes} episodes)...", flush=True)
    rps_data = collect_rps(args.rps_episodes)
    n_rps = rps_data["obs"].shape[0]
    perm = torch.randperm(n_rps)
    split = int(n_rps * 0.85)
    rps_train_idx, rps_val_idx = perm[:split], perm[split:]
    print(f"RPS steps={n_rps} elapsed={time.time() - started:.1f}s", flush=True)

    fut_close, fut_open = load_futures_monthly("futures_daily_20y")
    fut_meta, fut_X, fut_y, _ = build_market_dataset(fut_close, fut_open)
    fut_dates = fut_meta["date"].to_numpy()

    fred_dates, fred_sym, fred_X, fred_y = build_fred_dataset()
    stock_dates, stock_sym, stock_X, stock_y = build_stock_dataset()
    print(
        f"datasets: futures={len(fut_y)} fred={len(fred_y)} "
        f"pit_stocks={len(stock_y)} total={len(fut_y)+len(fred_y)+len(stock_y)}",
        flush=True,
    )

    all_dates = np.concatenate(
        [fut_dates, fred_dates, stock_dates]
    )
    all_X = np.concatenate([fut_X, fred_X, stock_X], axis=0)
    all_y = np.concatenate([fut_y, fred_y, stock_y], axis=0)
    panels = np.concatenate(
        [
            np.array(["futures"] * len(fut_y)),
            np.array(["fred"] * len(fred_y)),
            np.array(["stocks"] * len(stock_y)),
        ]
    )
    train_mask = all_dates <= pd.Period("2021-12", "M")
    val_mask = (all_dates >= pd.Period("2022-01", "M")) & (
        all_dates <= pd.Period("2023-12", "M")
    )
    test_mask = all_dates >= pd.Period("2024-01", "M")
    print(
        f"pooled train={train_mask.sum()} val={val_mask.sum()} test={test_mask.sum()}",
        flush=True,
    )

    etf_close, etf_open = load_etf_universe(COMMODITY_ETFS)
    etf_close.index = etf_close.index.to_period("M")
    etf_open.index = etf_open.index.to_period("M")
    etf_frames = feature_frames(etf_close)
    etf_forward = etf_open.shift(-2) / etf_open.shift(-1) - 1.0
    etf_X = np.stack(
        [etf_frames[name].to_numpy(dtype=np.float32) for name in FEATURE_NAMES],
        axis=-1,
    )
    etf_fwd = etf_forward.to_numpy(dtype=np.float32)
    etf_valid = np.isfinite(etf_X).all(axis=2) & np.isfinite(etf_fwd)
    etf_Xv = etf_X[etf_valid]
    etf_yv = (etf_fwd[etf_valid] > 0).astype(np.float32)
    etf_positions = build_positions(etf_close, mode="baseline", lookback=24)
    fut_positions = build_positions(fut_close, mode="baseline", lookback=24)
    base_fut = baseline_metrics(fut_close, fut_open, fut_positions, "2024-01", "2026-12")
    base_etf = baseline_metrics(etf_close, etf_open, etf_positions, "2020-01", "2026-12")

    thresholds = [0.45, 0.50, 0.55]
    runs = []
    best_seed = None
    best_bundle = None
    for seed in range(args.seeds):
        model, mean, std, val_info = train_seed(
            seed,
            rps_data,
            rps_train_idx,
            rps_val_idx,
            all_X[train_mask],
            all_y[train_mask],
            all_X[val_mask],
            all_y[val_mask],
            epochs=args.epochs,
        )
        model.eval()
        with torch.no_grad():
            logits = model.market_logits(
                torch.tensor(
                    (all_X[test_mask] - mean) / std, dtype=torch.float32
                )
            )
            probs_test = torch.sigmoid(logits).numpy()
        test_auc = roc_auc(all_y[test_mask], probs_test)
        panel_auc = {}
        for panel in ("futures", "fred", "stocks"):
            m = test_mask & (panels == panel)
            if m.any():
                with torch.no_grad():
                    lp = model.market_logits(
                        torch.tensor((all_X[m] - mean) / std, dtype=torch.float32)
                    )
                    pp = torch.sigmoid(lp).numpy()
                panel_auc[panel] = roc_auc(all_y[m], pp)
        etf_auc = eval_auc_panel(model, mean, std, etf_Xv, etf_yv)
        fut_probs = predict_market_panel(model, fut_close, mean, std)
        etf_probs = predict_market_panel(model, etf_close, mean, std)
        best_threshold, best_val_sharpe = thresholds[0], -1e9
        for threshold in thresholds:
            gm = gate_metrics(
                fut_close, fut_open, fut_positions, fut_probs, threshold, "2022-01", "2023-12"
            )
            if gm["sharpe"] > best_val_sharpe:
                best_val_sharpe, best_threshold = gm["sharpe"], threshold
        fut_gated = gate_metrics(
            fut_close, fut_open, fut_positions, fut_probs, best_threshold, "2024-01", "2026-12"
        )
        etf_gated = gate_metrics(
            etf_close, etf_open, etf_positions, etf_probs, best_threshold, "2020-01", "2026-12"
        )
        run = {
            "seed": seed,
            **val_info,
            "test_auc_all": test_auc,
            "test_auc_panels": panel_auc,
            "etf_auc": etf_auc,
            "threshold": best_threshold,
            "val_gated_sharpe": best_val_sharpe,
            "futures_gated": fut_gated,
            "etf_gated": etf_gated,
        }
        runs.append(run)
        print(
            f"seed={seed} epoch={val_info['best_epoch']:02d} "
            f"RPS_acc={val_info['rps_val_op_accuracy']:.3f} "
            f"AUC all={test_auc:.3f} fut={panel_auc.get('futures',0):.3f} "
            f"fred={panel_auc.get('fred',0):.3f} stk={panel_auc.get('stocks',0):.3f} "
            f"etf={etf_auc:.3f} thr={best_threshold:.2f} "
            f"futCAGR={fut_gated['cagr']*100:.1f}% Sh={fut_gated['sharpe']:.2f} "
            f"etfCAGR={etf_gated['cagr']*100:.1f}% Sh={etf_gated['sharpe']:.2f}",
            flush=True,
        )
        if best_seed is None or val_info["selection_score"] > best_seed["selection_score"]:
            best_seed = run
            best_bundle = (
                copy.deepcopy(model.state_dict()),
                mean,
                std,
                best_threshold,
                fut_gated,
                etf_gated,
                test_auc,
                etf_auc,
                panel_auc,
                val_info,
            )

    assert best_seed is not None and best_bundle is not None
    (
        best_state,
        mean,
        std,
        best_threshold,
        best_fut_gated,
        best_etf_gated,
        best_test_auc,
        best_etf_auc,
        best_panel_auc,
        best_val_info,
    ) = best_bundle
    promotion = {
        "futures_auc_ge_0.55": best_panel_auc.get("futures", 0.0) >= 0.55,
        "etf_auc_ge_0.55": best_etf_auc >= 0.55,
        "beats_baseline_futures_sharpe": best_fut_gated["sharpe"] > base_fut["sharpe"],
        "beats_baseline_etf_sharpe": best_etf_gated["sharpe"] > base_etf["sharpe"],
    }
    promoted = all(promotion.values())
    summary = {}
    for key in (
        "val_auc", "rps_val_op_accuracy", "test_auc_all", "etf_auc"
    ):
        summary[key + "_mean"] = float(np.mean([r[key] for r in runs]))
    for panel in ("futures", "fred", "stocks"):
        vals = [r["test_auc_panels"].get(panel) for r in runs if panel in r["test_auc_panels"]]
        summary[f"{panel}_auc_mean"] = float(np.mean(vals)) if vals else None
    for field, name in (
        ("futures_gated", "futures_test"),
        ("etf_gated", "etf_test"),
    ):
        for metric in ("cagr", "sharpe", "max_drawdown"):
            summary[f"{name}_{metric}_mean"] = float(
                np.mean([r[field][metric] for r in runs])
            )
    artifact = {
        "schema": "unified_model_v1",
        "args": vars(args),
        "architecture": {
            "rps_dim": int(rps_data["obs"].shape[1]),
            "market_dim": len(FEATURE_NAMES),
            "hidden": model.trunk.fc1.out_features,
            "shared_trunk": "two-layer tanh MLP",
            "heads": ["rps_op_contract_stake", "market_gate"],
        },
        "feature_names": FEATURE_NAMES,
        "market_mean": mean.tolist(),
        "market_std": std.tolist(),
        "state": {k: v.detach().cpu().tolist() for k, v in best_state.items()},
        "best_seed": best_seed,
        "runs": runs,
        "summary": summary,
        "dataset_counts": {
            "rps_steps": int(n_rps),
            "futures_rows": int(len(fut_y)),
            "fred_rows": int(len(fred_y)),
            "pit_stock_rows": int(len(stock_y)),
            "train_rows": int(train_mask.sum()),
            "val_rows": int(val_mask.sum()),
            "test_rows": int(test_mask.sum()),
        },
        "baseline": {"futures_test": base_fut, "etf_test": base_etf},
        "promotion_gates": promotion,
        "status": "promoted_candidate" if promoted else "research_only",
        "active": False,
        "note": "Unified v1 pooled 4-source training; old weights untouched. Rule commodity breakout remains active until gates pass.",
    }
    out = ROOT / "weights/unified_model_v1.json"
    out.write_text(json.dumps(artifact, indent=2))
    results = ROOT / "data/market/panel/unified_model_v1_results.json"
    results.write_text(
        json.dumps(
            {
                "summary": summary,
                "gates": promotion,
                "status": artifact["status"],
                "dataset_counts": artifact["dataset_counts"],
                "runs": runs,
            },
            indent=2,
            default=str,
        )
    )
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    print("gates:", json.dumps(promotion, indent=2), "promoted=", promoted)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
