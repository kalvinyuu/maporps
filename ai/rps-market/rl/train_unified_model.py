"""Train unified v0 multi-task model: one shared trunk, RPS + market heads.

Data:
- RPS expert BC trajectories from arena env (task head: op/contract/stake)
- Pooled 20y commodity futures monthly asset panel (task head: sign of
  next-open forward return; train 2007-17, val 2018-21, test 2022-26)
- External ETF gate check 2020-26.

Old weights are untouched; this writes a new research artifact
`weights/unified_model_v0.json`. Rule breakout remains active paper.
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
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from train_ppo import factor_ce
from unified_model_v0 import UnifiedMultiTaskNet

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 64


def rps_op_accuracy(net: UnifiedMultiTaskNet, data: dict, idx: torch.Tensor) -> float:
    with torch.no_grad():
        op, _, _ = net.rps_forward(data["obs"][idx])
        return float((op.argmax(-1) == data["op"][idx]).float().mean())


def predict_market_panel(
    model: UnifiedMultiTaskNet,
    close: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    frames = feature_frames(close)
    out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    with torch.no_grad():
        for date in close.index:
            rows, cols = [], []
            for asset in close.columns:
                vals = [frames[name].loc[date, asset] for name in FEATURE_NAMES]
                if all(np.isfinite(vals)):
                    rows.append(vals)
                    cols.append(asset)
            if not rows:
                continue
            x = (np.asarray(rows, dtype=np.float32) - mean) / std
            probs = torch.sigmoid(
                model.market_logits(torch.tensor(x, dtype=torch.float32))
            ).numpy()
            for asset, prob in zip(cols, probs):
                out.loc[date, asset] = float(prob)
    return out


def eval_panel_predictions(
    model: UnifiedMultiTaskNet,
    close: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    return predict_market_panel(model, close, mean, std)


def market_val_metrics(
    model: UnifiedMultiTaskNet,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model.market_logits(X_val)
        loss = float(nn.functional.binary_cross_entropy_with_logits(logits, y_val))
        auc = roc_auc(y_val.numpy(), torch.sigmoid(logits).numpy())
    return auc, loss


def train_seed(
    seed: int,
    rps_data: dict,
    rps_train_idx: torch.Tensor,
    rps_val_idx: torch.Tensor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 60,
) -> tuple[UnifiedMultiTaskNet, np.ndarray, np.ndarray, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    Xtr = torch.tensor((X_train - mean) / std, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor((X_val - mean) / std, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    model = UnifiedMultiTaskNet(rps_data["obs"].shape[1], X_train.shape[1], HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    val_auc = val_ce = rps_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        m_order = torch.randperm(len(Xtr))
        r_order = rps_train_idx[torch.randperm(len(rps_train_idx))]
        m_steps = (len(Xtr) + 255) // 256
        r_steps = (len(r_order) + 255) // 256
        for step in range(max(m_steps, r_steps)):
            opt.zero_grad()
            loss = torch.tensor(0.0)
            if step < m_steps:
                mb = m_order[step * 256 : (step + 1) * 256]
                loss = loss + bce(model.market_logits(Xtr[mb]), ytr[mb])
            if step < r_steps:
                rb = r_order[step * 256 : (step + 1) * 256]
                op, contract, stake = model.rps_forward(rps_data["obs"][rb])
                loss = loss + factor_ce(op, contract, stake, rps_data, rb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        if epoch % 2 == 0 or epoch == 1 or epoch == epochs:
            val_auc, val_ce = market_val_metrics(model, Xv, yv)
            rps_acc = rps_op_accuracy(model, rps_data, rps_val_idx)
            score = val_auc + 0.05 * rps_acc
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
    model.load_state_dict(best_state)
    model.eval()
    final_auc, final_ce = market_val_metrics(model, Xv, yv)
    final_rps = rps_op_accuracy(model, rps_data, rps_val_idx)
    return model, mean, std, {
        "best_epoch": best_epoch,
        "val_auc": final_auc,
        "val_ce": final_ce,
        "rps_val_op_accuracy": final_rps,
        "selection_score": best_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rps-episodes", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    started = time.time()

    print(f"collecting RPS expert data ({args.rps_episodes} episodes)...", flush=True)
    rps_data = collect_rps(args.rps_episodes)
    n_rps = rps_data["obs"].shape[0]
    perm = torch.randperm(n_rps)
    split = int(n_rps * 0.85)
    rps_train_idx, rps_val_idx = perm[:split], perm[split:]
    print("RPS steps", n_rps, "elapsed", round(time.time() - started, 1))

    fut_close, fut_open = load_futures_monthly("futures_daily_20y")
    meta, X, y, _ = build_market_dataset(fut_close, fut_open)
    dates = meta["date"].to_numpy()
    train_mask = dates <= pd.Period("2017-12", "M")
    val_mask = (dates >= pd.Period("2018-01", "M")) & (dates <= pd.Period("2021-12", "M"))
    test_mask = (dates >= pd.Period("2022-01", "M")) & (dates <= pd.Period("2026-12", "M"))
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    print(
        f"market rows={len(y)} train={train_mask.sum()} val={val_mask.sum()} "
        f"test={test_mask.sum()} features={len(FEATURE_NAMES)}"
    )

    etf_close, etf_open = load_etf_universe(COMMODITY_ETFS)
    etf_close.index = etf_close.index.to_period("M")
    etf_open.index = etf_open.index.to_period("M")
    fut_positions = build_positions(fut_close, mode="baseline", lookback=24)
    etf_positions = build_positions(etf_close, mode="baseline", lookback=24)
    etf_meta, _, _, _ = build_market_dataset(etf_close, etf_open)
    base_fut = baseline_metrics(fut_close, fut_open, fut_positions, "2022-01", "2026-12")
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
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=args.epochs,
        )
        with torch.no_grad():
            test_logits = model.market_logits(
                torch.tensor((X_test - mean) / std, dtype=torch.float32)
            )
            test_p = torch.sigmoid(test_logits).numpy()
        test_auc = roc_auc(y_test, test_p)
        fut_probs = predict_market_panel(model, fut_close, mean, std)
        etf_probs = predict_market_panel(model, etf_close, mean, std)
        best_threshold, best_val_sharpe = thresholds[0], -1e9
        for threshold in thresholds:
            gm = gate_metrics(
                fut_close, fut_open, fut_positions, fut_probs, threshold, "2018-01", "2021-12"
            )
            if gm["sharpe"] > best_val_sharpe:
                best_val_sharpe, best_threshold = gm["sharpe"], threshold
        fut_gated = gate_metrics(
            fut_close, fut_open, fut_positions, fut_probs, best_threshold, "2022-01", "2026-12"
        )
        etf_gated = gate_metrics(
            etf_close, etf_open, etf_positions, etf_probs, best_threshold, "2020-01", "2026-12"
        )
        with torch.no_grad():
            etf_preds = []
            etf_ys = []
            for _, row in etf_meta.iterrows():
                p = etf_probs.loc[row["date"], row["asset"]]
                if np.isfinite(p):
                    etf_preds.append(float(p))
                    etf_ys.append(float(row["label"]))
        etf_auc = roc_auc(np.asarray(etf_ys), np.asarray(etf_preds)) if etf_preds else 0.5
        run = {
            "seed": seed,
            **val_info,
            "test_auc": test_auc,
            "etf_auc": etf_auc,
            "threshold": best_threshold,
            "val_gated_sharpe": best_val_sharpe,
            "futures_gated": fut_gated,
            "etf_gated": etf_gated,
            "selection_score": val_info["selection_score"],
        }
        runs.append(run)
        print(
            f"seed={seed} epoch={val_info['best_epoch']:02d} "
            f"RPS_acc={val_info['rps_val_op_accuracy']:.3f} "
            f"AUC val/test/etf={val_info['val_auc']:.3f}/{test_auc:.3f}/{etf_auc:.3f} "
            f"thr={best_threshold:.2f} "
            f"fut_test CAGR={fut_gated['cagr']*100:.1f}% Sh={fut_gated['sharpe']:.2f} "
            f"ETF CAGR={etf_gated['cagr']*100:.1f}% Sh={etf_gated['sharpe']:.2f}"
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
        best_val_info,
    ) = best_bundle

    promotion_gates = {
        "min_oos_auc": 0.55,
        "futures_test_auc_ge_0.55": best_test_auc >= 0.55,
        "etf_auc_ge_0.55": best_etf_auc >= 0.55,
        "beats_baseline_futures_sharpe": best_fut_gated["sharpe"]
        > base_fut["sharpe"],
        "beats_baseline_etf_sharpe": best_etf_gated["sharpe"]
        > base_etf["sharpe"],
    }
    promoted = (
        promotion_gates["futures_test_auc_ge_0.55"]
        and promotion_gates["etf_auc_ge_0.55"]
        and promotion_gates["beats_baseline_futures_sharpe"]
        and promotion_gates["beats_baseline_etf_sharpe"]
    )
    summary = {
        "val_auc_mean": float(np.mean([r["val_auc"] for r in runs])),
        "test_auc_mean": float(np.mean([r["test_auc"] for r in runs])),
        "etf_auc_mean": float(np.mean([r["etf_auc"] for r in runs])),
        "rps_val_acc_mean": float(np.mean([r["rps_val_op_accuracy"] for r in runs])),
        "futures_test_cagr_mean": float(
            np.mean([r["futures_gated"]["cagr"] for r in runs])
        ),
        "futures_test_sharpe_mean": float(
            np.mean([r["futures_gated"]["sharpe"] for r in runs])
        ),
        "etf_cagr_mean": float(np.mean([r["etf_gated"]["cagr"] for r in runs])),
        "etf_sharpe_mean": float(np.mean([r["etf_gated"]["sharpe"] for r in runs])),
    }
    artifact = {
        "schema": "unified_model_v0",
        "created": args.__dict__,
        "architecture": {
            "rps_dim": int(rps_data["obs"].shape[1]),
            "market_dim": int(len(FEATURE_NAMES)),
            "hidden": HIDDEN,
            "shared_trunk": "two-layer tanh MLP after task-specific input projection",
            "heads": ["rps_op_contract_stake", "market_gate"],
        },
        "feature_names": FEATURE_NAMES,
        "market_mean": mean.tolist(),
        "market_std": std.tolist(),
        "state": {k: v.detach().cpu().tolist() for k, v in best_state.items()},
        "best_seed": best_seed,
        "runs": runs,
        "summary": summary,
        "baseline": {"futures_test": base_fut, "etf_test": base_etf},
        "promotion_gates": promotion_gates,
        "status": "research_only" if not promoted else "promoted_candidate",
        "active": False,
        "note": "Unified multi-task v0 research artifact; old weights preserved. Rule commodity breakout remains active paper.",
    }
    out = ROOT / "weights/unified_model_v0.json"
    out.write_text(json.dumps(artifact, indent=2))
    metrics_out = ROOT / "data/market/panel/unified_model_v0_results.json"
    metrics_out.write_text(
        json.dumps(
            {
                "summary": summary,
                "gates": promotion_gates,
                "status": artifact["status"],
                "best_seed": best_seed,
                "runs": runs,
            },
            indent=2,
            default=str,
        )
    )
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    print("gates:", json.dumps(promotion_gates, indent=2), "promoted=", promoted)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
