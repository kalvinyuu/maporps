"""Controlled experiment: RPS pretraining -> pooled futures market gate model.

Stage 1: collect RPS expert trajectories (arena environment), behavior-clone an
actor with an input projection + shared tanh trunk, and keep the trunk weights.
Stage 2: train an identical market-gate model on 20y pooled commodity futures
features (predict next-month forward return sign), either with the RPS trunk
initialization or random initialization (same seed/architecture/data).
Evaluate walk-forward on futures (val 2018-21, test 2022-26) and external ETFs.

Run:
  python3 rl/experiment_rps_pretrain_market.py --rps-episodes 30 --seeds 5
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
from torch.distributions import Categorical

from research_breakout_upgrade import build_positions, load_futures_monthly
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from systematic_strategy import portfolio_backtest_next_open
from train_ppo import EnvClient, collect_expert, factor_ce
from backtest_market import summarize

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 64

FEATURE_NAMES = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "vol_3",
    "vol_12",
    "high_dist_24",
    "ma12_dist",
    "ma24_dist",
    "dd_12",
    "ret12_excess",
    "mom12_rank",
    "vol12_rank",
    "breadth_12",
    "eq_ret_12",
    "eq_vol_12",
    "eq_dd_12",
    "breakout",
]


class SharedTrunk(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))


class RPSPretrainNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.input_proj = nn.Linear(obs_dim, hidden)
        self.trunk = SharedTrunk(hidden)
        self.op = nn.Linear(hidden, 6)
        self.contract = nn.Linear(hidden, 62)
        self.stake = nn.Linear(hidden, 8)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.input_proj(x))
        h = self.trunk(h)
        return self.op(h), self.contract(h), self.stake(h)


class MarketGateNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = HIDDEN):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden)
        self.trunk = SharedTrunk(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.input_proj(x))
        h = self.trunk(h)
        return self.head(h).squeeze(-1)


def concat_expert(datasets: list[dict]) -> dict:
    return {
        key: torch.cat([dataset[key] for dataset in datasets], dim=0)
        for key in datasets[0]
    }


def collect_rps(episodes: int) -> dict:
    env = EnvClient("scripts/arena-env-server.ts")
    datasets = []
    try:
        per = max(1, episodes // 3)
        for difficulty, prefix in (
            ("easy", "rps-easy"),
            ("medium", "rps-medium"),
            ("hard", "rps-hard"),
        ):
            datasets.append(
                collect_expert(env, per, difficulty, prefix)
            )
    finally:
        env.close()
    return concat_expert(datasets)


@torch.no_grad()
def rps_accuracy(net: RPSPretrainNet, data: dict, indices: torch.Tensor) -> float:
    op_l, c_l, s_l = net(data["obs"][indices])
    op_ok = (op_l.argmax(-1) == data["op"][indices]).float()
    return float(op_ok.mean())


def pretrain_rps(data: dict, seed: int = 0, epochs: int = 80) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = data["obs"].shape[0]
    perm = torch.randperm(n)
    split = int(n * 0.85)
    train_idx, val_idx = perm[:split], perm[split:]
    net = RPSPretrainNet(data["obs"].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best_val = 1e9
    best_state = copy.deepcopy(net.state_dict())
    for epoch in range(epochs):
        net.train()
        order = train_idx[torch.randperm(len(train_idx))]
        for start in range(0, len(order), 256):
            idx = order[start : start + 256]
            op_l, c_l, s_l = net(data["obs"][idx])
            loss = factor_ce(op_l, c_l, s_l, data, idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
        net.eval()
        with torch.no_grad():
            op_l, c_l, s_l = net(data["obs"][val_idx])
            val_loss = float(factor_ce(op_l, c_l, s_l, data, val_idx))
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    info = {
        "steps": n,
        "epochs": epochs,
        "best_val_ce": best_val,
        "train_op_accuracy": rps_accuracy(net, data, train_idx),
        "val_op_accuracy": rps_accuracy(net, data, val_idx),
    }
    trunk_state = {
        "fc1.weight": best_state["trunk.fc1.weight"].clone(),
        "fc1.bias": best_state["trunk.fc1.bias"].clone(),
        "fc2.weight": best_state["trunk.fc2.weight"].clone(),
        "fc2.bias": best_state["trunk.fc2.bias"].clone(),
    }
    return trunk_state, info


def feature_frames(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ret = close.pct_change(fill_method=None)
    ret3 = close.pct_change(3, fill_method=None)
    ret6 = close.pct_change(6, fill_method=None)
    ret12 = close.pct_change(12, fill_method=None)
    ret24 = close.pct_change(24, fill_method=None)
    vol3 = ret.rolling(3).std() * np.sqrt(12.0)
    vol12 = ret.rolling(12).std() * np.sqrt(12.0)
    prior_high = close.shift(1).rolling(24).max()
    breakout = (close >= prior_high).astype(float)
    high_dist = close / prior_high - 1.0
    ma12 = close.rolling(12).mean()
    ma24 = close.rolling(24).mean()
    dd12 = close / close.rolling(12).max() - 1.0
    eq = (1.0 + ret.mean(axis=1)).cumprod()
    eq_ret = eq.pct_change(fill_method=None)
    eq_ret12 = eq.pct_change(12, fill_method=None)
    eq_vol12 = eq_ret.rolling(12).std() * np.sqrt(12.0)
    eq_dd12 = eq / eq.rolling(12).max() - 1.0
    breadth = ret12.gt(0.0).mean(axis=1)
    extra = {
        "ret_1": ret,
        "ret_3": ret3,
        "ret_6": ret6,
        "ret_12": ret12,
        "ret_24": ret24,
        "vol_3": vol3,
        "vol_12": vol12,
        "high_dist_24": high_dist,
        "ma12_dist": close / ma12 - 1.0,
        "ma24_dist": close / ma24 - 1.0,
        "dd_12": dd12,
        "ret12_excess": ret12.sub(ret12.mean(axis=1), axis=0),
        "mom12_rank": ret12.rank(axis=1, pct=True),
        "vol12_rank": vol12.rank(axis=1, pct=True),
        "breadth_12": pd.DataFrame(
            np.repeat(breadth.to_numpy()[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        ),
        "eq_ret_12": pd.DataFrame(
            np.repeat(eq_ret12.to_numpy()[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        ),
        "eq_vol_12": pd.DataFrame(
            np.repeat(eq_vol12.to_numpy()[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        ),
        "eq_dd_12": pd.DataFrame(
            np.repeat(eq_dd12.to_numpy()[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        ),
        "breakout": breakout,
    }
    return extra


def build_market_dataset(
    close: pd.DataFrame, open_: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Long panel rows with features, date, asset, forward return and label."""
    frames = feature_frames(close)
    forward = open_.shift(-2) / open_.shift(-1) - 1.0
    rows = []
    for date in close.index:
        for asset in close.columns:
            values = [frames[name].loc[date, asset] for name in FEATURE_NAMES]
            fwd = forward.loc[date, asset]
            if not np.isfinite(fwd) or not all(np.isfinite(values)):
                continue
            rows.append(
                {
                    "date": date,
                    "asset": asset,
                    "forward_return": float(fwd),
                    "label": float(fwd > 0.0),
                    "features": [float(v) for v in values],
                }
            )
    meta = pd.DataFrame([{k: r[k] for k in ("date", "asset", "forward_return", "label")} for r in rows])
    X = np.asarray([r["features"] for r in rows], dtype=np.float32)
    y = meta["label"].to_numpy(dtype=np.float32)
    return meta, X, y, forward


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    pos = s[y > 0.5]
    neg = s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and abs(sorted_s[j] - sorted_s[i]) < 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum = ranks[y > 0.5].sum()
    return float(
        (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    )


def train_market_gate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    trunk_state: dict | None,
    seed: int,
    epochs: int = 60,
) -> tuple[MarketGateNet, float, float, int, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    Xtr = torch.tensor((X_train - mean) / std, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor((X_val - mean) / std, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    model = MarketGateNet(X_train.shape[1])
    if trunk_state is not None:
        model.trunk.load_state_dict(trunk_state)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc = -1.0
    best_loss = 1e9
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for start in range(0, len(Xtr), 256):
            idx = perm[start : start + 256]
            opt.zero_grad()
            logits = model(Xtr[idx])
            loss = loss_fn(logits, ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xv), yv))
            vp = torch.sigmoid(model(Xv)).numpy()
        vauc = roc_auc(y_val, vp)
        if vauc > best_auc + 1e-6 or (abs(vauc - best_auc) <= 1e-6 and vl < best_loss):
            best_auc, best_loss, best_epoch = vauc, vl, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, float(mean[0]), float(std[0]), best_epoch, mean, std


def predict_panel(
    model: MarketGateNet,
    close: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    frames = feature_frames(close)
    out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    with torch.no_grad():
        for date in close.index:
            rows = []
            valid_cols = []
            for asset in close.columns:
                vals = [frames[name].loc[date, asset] for name in FEATURE_NAMES]
                if all(np.isfinite(vals)):
                    rows.append(vals)
                    valid_cols.append(asset)
            if not rows:
                continue
            x = (np.asarray(rows, dtype=np.float32) - mean) / std
            probs = torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).numpy()
            for asset, prob in zip(valid_cols, probs):
                out.loc[date, asset] = float(prob)
    return out


def gate_metrics(
    close: pd.DataFrame,
    open_: pd.DataFrame,
    positions: pd.DataFrame,
    probs: pd.DataFrame,
    threshold: float,
    start: str,
    end: str,
    cost_bps: float = 25.0,
) -> dict:
    gate = (probs >= threshold).astype(float)
    gate = gate.where(probs.notna(), 1.0)
    gated = positions * gate.reindex(positions.index).fillna(1.0)
    net, held, turnover = portfolio_backtest_next_open(open_, gated, cost_bps)
    mask = (
        (net.index >= pd.Period(start, "M"))
        & (net.index <= pd.Period(end, "M"))
        & net.notna()
    )
    summary = summarize(
        net.loc[mask],
        held.loc[mask].abs().sum(axis=1),
        turnover.loc[mask],
        periods_per_year=12.0,
    )
    return summary


def baseline_metrics(
    close: pd.DataFrame,
    open_: pd.DataFrame,
    positions: pd.DataFrame,
    start: str,
    end: str,
    cost_bps: float = 25.0,
) -> dict:
    net, held, turnover = portfolio_backtest_next_open(open_, positions, cost_bps)
    mask = (
        (net.index >= pd.Period(start, "M"))
        & (net.index <= pd.Period(end, "M"))
        & net.notna()
    )
    return summarize(
        net.loc[mask],
        held.loc[mask].abs().sum(axis=1),
        turnover.loc[mask],
        periods_per_year=12.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rps-episodes", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    started = time.time()
    print(f"collecting RPS expert data ({args.rps_episodes} episodes)...", flush=True)
    rps_data = collect_rps(args.rps_episodes)
    print("RPS data", rps_data["obs"].shape, "elapsed", round(time.time() - started, 1))
    trunk_state, rps_info = pretrain_rps(rps_data, seed=0)
    print("RPS pretrain:", rps_info)
    trunk_payload = {
        "schema": "rps_pretrained_trunk_v1",
        "obs_dim": int(rps_data["obs"].shape[1]),
        "hidden": HIDDEN,
        "state": {k: v.detach().cpu().tolist() for k, v in trunk_state.items()},
        "rps_info": rps_info,
    }
    (ROOT / "weights/rps_pretrained_trunk.json").write_text(
        json.dumps(trunk_payload, indent=2)
    )

    fut_close, fut_open = load_futures_monthly("futures_daily_20y")
    meta, X, y, forward = build_market_dataset(fut_close, fut_open)
    dates = meta["date"].to_numpy()
    train_mask = (dates <= pd.Period("2017-12", "M"))
    val_mask = (dates >= pd.Period("2018-01", "M")) & (dates <= pd.Period("2021-12", "M"))
    test_mask = (dates >= pd.Period("2022-01", "M")) & (dates <= pd.Period("2026-12", "M"))
    print(
        f"market rows={len(y)} train={train_mask.sum()} val={val_mask.sum()} "
        f"test={test_mask.sum()} features={len(FEATURE_NAMES)}"
    )
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    etf_close, etf_open = load_etf_universe(COMMODITY_ETFS)
    etf_close.index = etf_close.index.to_period("M")
    etf_open.index = etf_open.index.to_period("M")
    fut_positions = build_positions(fut_close, mode="baseline", lookback=24)
    etf_positions = build_positions(etf_close, mode="baseline", lookback=24)
    etf_meta, etf_X, etf_y, _ = build_market_dataset(etf_close, etf_open)

    base_fut_val = baseline_metrics(fut_close, fut_open, fut_positions, "2018-01", "2021-12")
    base_fut_test = baseline_metrics(fut_close, fut_open, fut_positions, "2022-01", "2026-12")
    base_etf_test = baseline_metrics(etf_close, etf_open, etf_positions, "2020-01", "2026-12")
    print(
        "baseline futures val Sharpe=%.2f test CAGR=%.2f%% Sharpe=%.2f; ETF test CAGR=%.2f%% Sharpe=%.2f"
        % (
            base_fut_val["sharpe"],
            base_fut_test["cagr"] * 100,
            base_fut_test["sharpe"],
            base_etf_test["cagr"] * 100,
            base_etf_test["sharpe"],
        )
    )

    thresholds = [0.45, 0.50, 0.55]
    results: dict[str, list[dict]] = {"random": [], "rps": []}
    for mode in ("random", "rps"):
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model, mean0, std0, best_epoch, mean, std = train_market_gate(
                X_train,
                y_train,
                X_val,
                y_val,
                trunk_state=trunk_state if mode == "rps" else None,
                seed=seed,
                epochs=args.epochs,
            )
            with torch.no_grad():
                val_p = torch.sigmoid(
                    model(
                        torch.tensor(
                            (X_val - mean) / std, dtype=torch.float32
                        )
                    )
                ).numpy()
                test_p = torch.sigmoid(
                    model(
                        torch.tensor(
                            (X_test - mean) / std, dtype=torch.float32
                        )
                    )
                ).numpy()
            val_auc = roc_auc(y_val, val_p)
            test_auc = roc_auc(y_test, test_p)
            fut_probs = predict_panel(model, fut_close, mean, std)
            etf_probs = predict_panel(model, etf_close, mean, std)
            # threshold chosen on validation only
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
            etf_with_probs, etf_y_match = [], []
            for _, row in etf_meta.iterrows():
                p = etf_probs.loc[row["date"], row["asset"]]
                if np.isfinite(p):
                    etf_with_probs.append(float(p))
                    etf_y_match.append(float(row["label"]))
            etf_auc = roc_auc(
                np.asarray(etf_y_match), np.asarray(etf_with_probs)
            ) if etf_with_probs else 0.5
            result = {
                "mode": mode,
                "seed": seed,
                "best_epoch": best_epoch,
                "val_auc": val_auc,
                "test_auc": test_auc,
                "etf_auc": etf_auc,
                "threshold": best_threshold,
                "val_gated_sharpe": best_val_sharpe,
                "futures_gated": fut_gated,
                "etf_gated": etf_gated,
            }
            results[mode].append(result)
            print(
                f"{mode:6s} seed={seed} epoch={best_epoch:02d} "
                f"AUC val/test/etf={val_auc:.3f}/{test_auc:.3f}/{etf_auc:.3f} "
                f"thr={best_threshold:.2f} "
                f"fut_test CAGR={fut_gated['cagr']*100:.1f}% Sh={fut_gated['sharpe']:.2f} "
                f"ETF CAGR={etf_gated['cagr']*100:.1f}% Sh={etf_gated['sharpe']:.2f}"
            )

    summary = {}
    for mode in ("random", "rps"):
        rows = results[mode]
        summary[mode] = {
            "val_auc_mean": float(np.mean([r["val_auc"] for r in rows])),
            "test_auc_mean": float(np.mean([r["test_auc"] for r in rows])),
            "test_auc_std": float(np.std([r["test_auc"] for r in rows])),
            "etf_auc_mean": float(np.mean([r["etf_auc"] for r in rows])),
            "futures_test_cagr_mean": float(np.mean([r["futures_gated"]["cagr"] for r in rows])),
            "futures_test_sharpe_mean": float(np.mean([r["futures_gated"]["sharpe"] for r in rows])),
            "futures_test_maxdd_mean": float(np.mean([r["futures_gated"]["max_drawdown"] for r in rows])),
            "etf_cagr_mean": float(np.mean([r["etf_gated"]["cagr"] for r in rows])),
            "etf_sharpe_mean": float(np.mean([r["etf_gated"]["sharpe"] for r in rows])),
            "etf_maxdd_mean": float(np.mean([r["etf_gated"]["max_drawdown"] for r in rows])),
        }
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    payload = {
        "rps_info": rps_info,
        "baseline": {
            "futures_val": base_fut_val,
            "futures_test": base_fut_test,
            "etf_test": base_etf_test,
        },
        "summary": summary,
        "runs": results,
        "config": vars(args),
        "feature_names": FEATURE_NAMES,
        "hidden": HIDDEN,
    }
    out = ROOT / "data/market/panel/rps_pretrain_market_results.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
