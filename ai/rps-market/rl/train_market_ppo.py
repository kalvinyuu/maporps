"""Train a PPO market policy on monthly commodities after walk-forward validation.

Pipeline:
1. Load the 14 FRED/IMF commodity series.
2. Build point-in-time features and a systematic trend-ensemble teacher.
3. Behavior-clone the teacher action buckets on the train split.
4. Fine-tune with PPO on the reward model in a separate chronological train split.
5. Select checkpoints on validation portfolio Sharpe, then score test once.

Actions are target-position buckets [-1, -0.5, 0, 0.5, 1]. The trained signal is
combined with the same risk-parity/vol-target portfolio overlay used by the
systematic benchmark for evaluation.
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
from torch.distributions import Categorical

from backtest_market import DATA_DIR, FRED_MONTHLY, print_summary, summarize
from market_data import fetch_fred_series
from market_env import MarketEnv, RewardConfig
from market_teacher import FEATURE_COLUMNS, compute_teacher_features
from systematic_strategy import (
    breakout_positions,
    portfolio_backtest,
    risk_parity_positions_from_signal,
    walk_forward_returns,
)

ROOT = Path(__file__).resolve().parents[1]
ACTION_VALUES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
MONTHLY = {
    "trend_fast": 3,
    "trend_slow": 12,
    "mr_window": 6,
    "vol_window": 6,
    "efficiency_window": 6,
    "periods_per_year": 12.0,
}


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(obs), self.critic(obs).squeeze(-1)


ENERGY_SERIES = {
    "WTI": "DCOILWTICO",
    "BRENT": "DCOILBRENTEU",
    "NATGAS": "DHHNGSP",
}


def load_commodities() -> pd.DataFrame:
    frames = {}
    for symbol, series_id in FRED_MONTHLY.items():
        frame = fetch_fred_series(
            series_id, DATA_DIR / "fred-monthly", name=symbol
        )
        frames[symbol] = frame.set_index("date")["close"].astype(float)
    # Expand with monthly-resampled FRED daily energy prices.
    for symbol, series_id in ENERGY_SERIES.items():
        daily = fetch_fred_series(series_id, DATA_DIR / "fred", name=symbol)
        monthly = (
            daily.set_index("date")["close"]
            .astype(float)
            .resample("MS")
            .last()
            .dropna()
        )
        frames[symbol] = monthly
    return pd.DataFrame(frames).sort_index().dropna()


def build_features(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        symbol: compute_teacher_features(
            close[symbol], target_vol=0.2, max_leverage=1.0, **MONTHLY
        )
        for symbol in close.columns
    }


def action_bucket(signal: np.ndarray) -> np.ndarray:
    distances = np.abs(signal[:, None] - ACTION_VALUES[None, :])
    return distances.argmin(axis=1)


def build_bc_dataset(
    close: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    train_end: str,
    teacher: str = "breakout",
) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    end = pd.Timestamp(train_end)
    for symbol in close.columns:
        frame = features[symbol].loc[:end]
        if len(frame) < 24:
            continue
        active = frame["vol_scale"].to_numpy() > 0
        if teacher == "breakout":
            signal = frame["breakout_24"].to_numpy()
            active = active & (np.arange(len(frame)) >= 24)
        else:
            signal = frame["trend_ensemble"].to_numpy()
        labels = action_bucket(signal)
        previous_values = np.concatenate(
            [[0.0], ACTIONS_FROM_INDEX[labels[:-1]]]
        )
        obs = np.column_stack(
            [frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32), previous_values]
        )
        valid = active & np.isfinite(obs).all(axis=1)
        xs.append(obs[valid])
        ys.append(labels[valid])
    return np.concatenate(xs), np.concatenate(ys)


ACTIONS_FROM_INDEX = ACTION_VALUES.copy()


def make_env(
    close: pd.Series,
    features: pd.DataFrame,
    reward_config: RewardConfig,
    random_start: bool = False,
    seed: int = 0,
) -> MarketEnv:
    return MarketEnv(
        close,
        features,
        reward_config=reward_config,
        episode_length=max(1, len(close) - 1),
        periods_per_year=12.0,
        random_start=random_start,
        seed=seed,
    )


@torch.no_grad()
def generate_policy_signals(
    policy: ActorCritic,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    close: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str | None,
    reward_config: RewardConfig,
) -> pd.DataFrame:
    end = pd.Timestamp(end_date) if end_date else close.index.max()
    cutoff = close.index <= end
    dates = close.index[cutoff]
    start_ts = pd.Timestamp(start_date)
    start_pos = max(0, int(dates.searchsorted(start_ts)) - 1)
    end_pos = len(dates) - 1
    signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    mean_t = torch.tensor(obs_mean, dtype=torch.float32)
    std_t = torch.tensor(obs_std, dtype=torch.float32)

    for symbol in close.columns:
        close_s = close.loc[cutoff, symbol]
        features_s = features[symbol].loc[cutoff]
        env = make_env(close_s, features_s, reward_config, random_start=False)
        obs = env.reset(start=start_pos, episode_length=end_pos - start_pos)
        values = pd.Series(0.0, index=dates)
        while True:
            index = env.index
            obs_norm = (torch.tensor(obs, dtype=torch.float32) - mean_t) / std_t
            logits, _ = policy(obs_norm.unsqueeze(0))
            action_index = int(logits.argmax(dim=1).item())
            action_value = float(ACTION_VALUES[action_index])
            values.iloc[index] = action_value
            obs, _, done, _ = env.step(action_value)
            if done:
                break
        signal.loc[dates, symbol] = values.to_numpy()
    return signal


def evaluate_policy(
    policy: ActorCritic,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    close: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str | None,
    reward_config: RewardConfig,
    cost_bps: float = 10.0,
    target_vol: float = 0.10,
) -> tuple[dict, pd.Series]:
    signal = generate_policy_signals(
        policy,
        obs_mean,
        obs_std,
        close,
        features,
        start_date,
        end_date,
        reward_config,
    )
    end = pd.Timestamp(end_date) if end_date else close.index.max()
    close_s = close.loc[close.index <= end]
    positions = risk_parity_positions_from_signal(
        close_s,
        signal.loc[close_s.index],
        target_vol=target_vol,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    net, held, turnover = portfolio_backtest(close_s, positions, cost_bps)
    mask = net.index >= pd.Timestamp(start_date)
    if end_date:
        mask &= net.index <= end
    net_eval = net.loc[mask]
    summary = summarize(
        net_eval,
        held.loc[net_eval.index].abs().sum(axis=1),
        turnover.loc[net_eval.index],
        periods_per_year=12.0,
    )
    return summary, net_eval


def baseline_systematic(
    close: pd.DataFrame,
    start_date: str,
    end_date: str | None,
    mode: str = "walk-forward",
    target_vol: float = 0.10,
    cost_bps: float = 10.0,
) -> tuple[dict, pd.Series]:
    end = pd.Timestamp(end_date) if end_date else close.index.max()
    close_s = close.loc[close.index <= end]
    if mode == "walk-forward":
        net, _ = walk_forward_returns(
            close_s,
            [(3, 6, 12), (3, 12), (6, 12), (6, 9, 12), (12,)],
            target_vol=target_vol,
            vol_window=12,
            cov_window=36,
            max_gross=2.0,
            periods_per_year=12.0,
            cost_bps=cost_bps,
            min_train_periods=60,
            step_periods=12,
        )
    elif mode == "breakout":
        positions = breakout_positions(
            close_s,
            lookbacks=(24,),
            target_vol=target_vol,
            vol_window=12,
            cov_window=36,
            max_gross=2.0,
            periods_per_year=12.0,
        )
        net, _, _ = portfolio_backtest(close_s, positions, cost_bps)
    else:
        from systematic_strategy import risk_parity_trend_positions

        positions = risk_parity_trend_positions(
            close_s,
            target_vol=target_vol,
            vol_window=12,
            cov_window=36,
            max_gross=2.0,
            periods_per_year=12.0,
        )
        net, _, _ = portfolio_backtest(close_s, positions, cost_bps)
    mask = net.index >= pd.Timestamp(start_date)
    if end_date:
        mask &= net.index <= end
    net_eval = net.loc[mask]
    return summarize(net_eval, periods_per_year=12.0), net_eval


def collect_rollout(
    policy: ActorCritic,
    envs: list[MarketEnv],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    mean_t = torch.tensor(obs_mean, dtype=torch.float32)
    std_t = torch.tensor(obs_std, dtype=torch.float32)
    all_obs, all_actions, all_logp, all_adv, all_returns = [], [], [], [], []
    for env in envs:
        obs = env.reset()
        obs_list, actions, logprobs, rewards, values, dones = [], [], [], [], [], []
        done = False
        while not done:
            obs_norm = (torch.tensor(obs, dtype=torch.float32) - mean_t) / std_t
            with torch.no_grad():
                logits, value = policy(obs_norm.unsqueeze(0))
                dist = Categorical(logits=logits)
                action = dist.sample()
                logprob = dist.log_prob(action)
            action_index = int(action.item())
            next_obs, reward, done, _ = env.step(
                float(ACTION_VALUES[action_index])
            )
            obs_list.append(obs_norm.numpy())
            actions.append(action_index)
            logprobs.append(float(logprob.item()))
            rewards.append(float(reward) * args.reward_scale)
            values.append(float(value.item()))
            dones.append(bool(done))
            obs = next_obs
        values_arr = np.asarray(values, dtype=np.float32)
        rewards_arr = np.asarray(rewards, dtype=np.float32)
        advantages = np.zeros_like(rewards_arr)
        last_advantage = 0.0
        for t in reversed(range(len(rewards_arr))):
            next_value = 0.0 if dones[t] or t + 1 >= len(values_arr) else values_arr[t + 1]
            delta = rewards_arr[t] + args.gamma * next_value - values_arr[t]
            last_advantage = delta + args.gamma * args.gae_lambda * (
                0.0 if dones[t] else last_advantage
            )
            advantages[t] = last_advantage
        all_obs.extend(obs_list)
        all_actions.extend(actions)
        all_logp.extend(logprobs)
        all_adv.extend(advantages.tolist())
        all_returns.extend((advantages + values_arr).tolist())

    advantages_t = torch.tensor(all_adv, dtype=torch.float32)
    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
    return {
        "obs": torch.tensor(np.asarray(all_obs), dtype=torch.float32),
        "actions": torch.tensor(all_actions, dtype=torch.long),
        "logprobs": torch.tensor(all_logp, dtype=torch.float32),
        "advantages": advantages_t,
        "returns": torch.tensor(all_returns, dtype=torch.float32),
    }


def ppo_update(
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> None:
    n = rollout["obs"].shape[0]
    for _ in range(args.ppo_epochs):
        permutation = torch.randperm(n)
        for start in range(0, n, args.batch_size):
            index = permutation[start : start + args.batch_size]
            logits, values = policy(rollout["obs"][index])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(rollout["actions"][index])
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_logp - rollout["logprobs"][index])
            advantage = rollout["advantages"][index]
            surrogate1 = ratio * advantage
            surrogate2 = torch.clamp(
                ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps
            ) * advantage
            policy_loss = -torch.min(surrogate1, surrogate2).mean()
            value_loss = 0.5 * ((values - rollout["returns"][index]) ** 2).mean()
            loss = (
                policy_loss
                + args.value_coef * value_loss
                - args.entropy_coef * entropy
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    close = load_commodities()
    features = build_features(close)
    reward_config = RewardConfig(
        cost_bps=args.cost_bps,
        downside_coef=args.downside_coef,
        drawdown_coef=args.drawdown_coef,
        log_utility=True,
        ruin_penalty=args.ruin_penalty,
        ruin_wealth=args.ruin_wealth,
    )

    close_train = close.loc[close.index <= pd.Timestamp(args.train_end)]
    x_train, y_train = build_bc_dataset(
        close, features, args.train_end, teacher=args.teacher
    )
    obs_mean = x_train.mean(axis=0).astype(np.float32)
    obs_std = x_train.std(axis=0).astype(np.float32)
    obs_std[obs_std < 1e-6] = 1.0
    x_norm = (x_train - obs_mean) / obs_std

    policy = ActorCritic(
        obs_dim=x_train.shape[1],
        n_actions=len(ACTION_VALUES),
        hidden=args.hidden,
    )
    bc_optimizer = torch.optim.Adam(policy.actor.parameters(), lr=args.bc_lr)
    x_tensor = torch.tensor(x_norm, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    for _ in range(args.bc_epochs):
        bc_optimizer.zero_grad()
        logits = policy.actor(x_tensor)
        loss = nn.functional.cross_entropy(logits, y_tensor)
        loss.backward()
        bc_optimizer.step()

    # Restrict training envs to the train slice and evaluate checkpoints on validation.
    train_envs = []
    for symbol in close.columns:
        env = make_env(
            close_train[symbol],
            features[symbol].loc[: pd.Timestamp(args.train_end)],
            reward_config,
            random_start=False,
            seed=args.seed,
        )
        train_envs.append(env)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    val_summary, _ = evaluate_policy(
        policy,
        obs_mean,
        obs_std,
        close,
        features,
        args.val_start,
        args.val_end,
        reward_config,
        args.cost_bps,
        args.target_vol,
    )
    best_score = float(val_summary["sharpe"])
    best_state = copy.deepcopy(policy.state_dict())
    best_iteration = 0
    print(
        f"bc obs={x_train.shape[0]} val_sharpe={val_summary['sharpe']:.3f} "
        f"val_cagr={val_summary['cagr'] * 100:.2f}% maxDD={val_summary['max_drawdown'] * 100:.1f}%",
        flush=True,
    )

    started = time.time()
    for iteration in range(1, args.iterations + 1):
        rollout = collect_rollout(policy, train_envs, obs_mean, obs_std, args)
        ppo_update(policy, optimizer, rollout, args)
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            val_summary, _ = evaluate_policy(
                policy,
                obs_mean,
                obs_std,
                close,
                features,
                args.val_start,
                args.val_end,
                reward_config,
                args.cost_bps,
                args.target_vol,
            )
            score = float(val_summary["sharpe"])
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(policy.state_dict())
                best_iteration = iteration
            print(
                f"iter {iteration:03d} val_sharpe={score:.3f} "
                f"val_cagr={val_summary['cagr'] * 100:.2f}% "
                f"val_maxDD={val_summary['max_drawdown'] * 100:.1f}% "
                f"best={best_score:.3f}@{best_iteration} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    policy.load_state_dict(best_state)
    test_summary, test_returns = evaluate_policy(
        policy,
        obs_mean,
        obs_std,
        close,
        features,
        args.test_start,
        args.test_end,
        reward_config,
        args.cost_bps,
        args.target_vol,
    )
    test_wf_summary, _ = baseline_systematic(
        close,
        args.test_start,
        args.test_end,
        "walk-forward",
        args.target_vol,
        args.cost_bps,
    )
    test_fixed_summary, _ = baseline_systematic(
        close,
        args.test_start,
        args.test_end,
        "fixed",
        args.target_vol,
        args.cost_bps,
    )
    test_breakout_summary, _ = baseline_systematic(
        close,
        args.test_start,
        args.test_end,
        "breakout",
        args.target_vol,
        args.cost_bps,
    )

    print(
        f"\nbest iteration={best_iteration} val_sharpe={best_score:.3f}\n"
    )
    print_summary("RL PPO test", test_summary, test_returns)
    print(
        f"\nBaseline test (same period {args.test_start}..{args.test_end}):"
        f"\n  walk-forward systematic: CAGR={test_wf_summary['cagr'] * 100:.2f}% "
        f"vol={test_wf_summary['vol'] * 100:.2f}% Sharpe={test_wf_summary['sharpe']:.2f} "
        f"maxDD={test_wf_summary['max_drawdown'] * 100:.1f}%"
        f"\n  fixed 3/6/12 systematic: CAGR={test_fixed_summary['cagr'] * 100:.2f}% "
        f"vol={test_fixed_summary['vol'] * 100:.2f}% Sharpe={test_fixed_summary['sharpe']:.2f} "
        f"maxDD={test_fixed_summary['max_drawdown'] * 100:.1f}%"
        f"\n  breakout 24m: CAGR={test_breakout_summary['cagr'] * 100:.2f}% "
        f"vol={test_breakout_summary['vol'] * 100:.2f}% Sharpe={test_breakout_summary['sharpe']:.2f} "
        f"maxDD={test_breakout_summary['max_drawdown'] * 100:.1f}%"
    )

    out = Path(args.out) if args.out else (
        ROOT / "weights" / (
            "market_breakout_ppo.json" if args.teacher == "breakout" else "market_ppo.json"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "feature_columns": FEATURE_COLUMNS,
        "action_values": ACTION_VALUES.tolist(),
        "obs_mean": obs_mean.tolist(),
        "obs_std": obs_std.tolist(),
        "hidden": args.hidden,
        "actor_state": {
            key: value.detach().cpu().tolist()
            for key, value in best_state.items()
            if key.startswith("actor.")
        },
        "critic_state": {
            key: value.detach().cpu().tolist()
            for key, value in best_state.items()
            if key.startswith("critic.")
        },
        "config": vars(args),
        "validation": {
            "best_iteration": best_iteration,
            "best_sharpe": best_score,
        },
        "test": test_summary,
        "baseline_test": {
            "walk_forward": test_wf_summary,
            "fixed": test_fixed_summary,
            "breakout": test_breakout_summary,
        },
    }
    out.write_text(json.dumps(artifact, indent=2))
    print(f"\nSaved model artifact to {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-end", default="2011-12-31")
    parser.add_argument("--val-start", default="2012-01-01")
    parser.add_argument("--val-end", default="2016-12-31")
    parser.add_argument("--test-start", default="2017-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--bc-epochs", type=int, default=120)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--reward-scale", type=float, default=100.0)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--downside-coef", type=float, default=0.5)
    parser.add_argument("--drawdown-coef", type=float, default=0.5)
    parser.add_argument("--ruin-penalty", type=float, default=10.0)
    parser.add_argument("--ruin-wealth", type=float, default=0.25)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--teacher", choices=("breakout", "trend"), default="breakout"
    )
    parser.add_argument("--target-vol", type=float, default=0.20)
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
