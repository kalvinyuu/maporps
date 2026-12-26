"""First market MAPPO allocator: shared actor over 3 sleeve agents + central critic.

Agents choose weight buckets for commodity, PIT S&P 500 stocks and crypto; the
joint book is normalized to gross <= 1 (rest cash). Shared cooperative reward
is log return minus downside penalty and turnover cost (25 bps). Warm-started
by behaviour cloning the inverse-vol 15% teacher, then MAPPO fine-tuned on
2019-02..2021-12; validation 2022-2023; test 2024-2026 scored once.

Run:
  python3 rl/train_mappo_allocator.py --updates 25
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

from mappo_allocator_env import (
    CRYPTO_CAP_DEFAULT,
    FEATURE_NAMES,
    N_ACTIONS,
    SLEEVES,
    AllocatorFeatures,
    MappoAllocatorEnv,
    actions_to_weights,
    apply_crypto_cap,
    nearest_bucket,
)
from research_multi_asset_trend import (
    combine_sleeves,
    evaluate_series,
    inverse_vol_weights,
    sleeve_returns,
)

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0


class Actor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CentralCritic(nn.Module):
    def __init__(self, global_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def evaluate_policy(
    actor: Actor,
    features: AllocatorFeatures,
    first_index: int,
    start: str,
    end: str,
    crypto_cap: float | None = CRYPTO_CAP_DEFAULT,
) -> tuple[dict, pd.Series, pd.DataFrame]:
    weights_rows = []
    prev = np.zeros(len(SLEEVES), dtype=float)
    with torch.no_grad():
        for index in range(first_index, len(features.index)):
            obs = torch.tensor(
                features.all_obs(index, prev), dtype=torch.float32
            )
            actions = actor(obs).argmax(dim=-1).numpy()
            weights = actions_to_weights(actions, crypto_cap)
            weights_rows.append(weights)
            prev = weights
    weights_df = pd.DataFrame(
        weights_rows,
        index=features.index[first_index:],
        columns=SLEEVES,
    )
    net, held, turnover = combine_sleeves(
        features.sleeves, weights_df, cost_bps=COST_BPS
    )
    summary, sliced = evaluate_series(
        net, start=start, end=end, held=held, turnover=turnover
    )
    return summary, sliced, weights_df


def print_row(name: str, summary: dict) -> None:
    print(
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sleeves_all, details = sleeve_returns("pit")
    sleeves = sleeves_all[SLEEVES]
    features = AllocatorFeatures(sleeves)

    teacher = inverse_vol_weights(sleeves, target_vol=0.15, max_gross=1.0)
    alt = inverse_vol_weights(
        sleeves[["stocks", "crypto"]], target_vol=0.15, max_gross=1.0
    )
    for date in sleeves.index:
        if teacher.loc[date].isna().any():
            if date in alt.index and alt.loc[date].notna().all():
                teacher.loc[date, "commodity"] = 0.0
                teacher.loc[date, ["stocks", "crypto"]] = alt.loc[date]
    teacher = teacher.apply(
        lambda row: pd.Series(
            apply_crypto_cap(row.to_numpy(dtype=float), args.crypto_cap),
            index=teacher.columns,
        ),
        axis=1,
    )
    teacher = teacher.dropna()
    first_date = teacher.index.min()
    first_index = list(features.index).index(first_date)
    print(
        f"allocator sleeves {sleeves.index.min()}..{sleeves.index.max()} "
        f"first_teacher={first_date} first_index={first_index}"
    )

    train_start = pd.Period("2019-02", "M")
    train_end = pd.Period("2021-12", "M")
    train_dates = [
        d for d in teacher.index if train_start <= d <= train_end
    ]
    train_start_idx = list(features.index).index(train_dates[0])
    train_end_idx = list(features.index).index(train_dates[-1])

    # Behaviour-clone the inverse-vol teacher into the shared actor.
    bc_obs, bc_targets = [], []
    for date in train_dates:
        idx = list(features.index).index(date)
        prev_date = features.index[idx - 1] if idx > 0 else None
        prev = (
            teacher.loc[prev_date].to_numpy(dtype=float)
            if prev_date in teacher.index
            else np.zeros(len(SLEEVES))
        )
        obs = features.all_obs(idx, prev)
        for agent in range(len(SLEEVES)):
            bc_obs.append(obs[agent])
            bc_targets.append(nearest_bucket(float(teacher.loc[date, SLEEVES[agent]])))
    bc_x = torch.tensor(np.stack(bc_obs), dtype=torch.float32)
    bc_y = torch.tensor(bc_targets, dtype=torch.long)

    obs_dim = len(FEATURE_NAMES)
    actor = Actor(obs_dim, args.hidden)
    critic = CentralCritic(obs_dim * len(SLEEVES), args.hidden)
    bc_opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
    for _ in range(250):
        logits = actor(bc_x)
        loss = nn.functional.cross_entropy(logits, bc_y)
        bc_opt.zero_grad()
        loss.backward()
        bc_opt.step()
    with torch.no_grad():
        acc = float((actor(bc_x).argmax(dim=-1) == bc_y).float().mean())
    bc_state = copy.deepcopy(actor.state_dict())
    print(f"BC warm-start accuracy={acc * 100:.1f}% samples={len(bc_y)}")
    reference_actor = Actor(obs_dim, args.hidden)
    reference_actor.load_state_dict(bc_state)
    reference_actor.eval()
    bc_test, _, _ = evaluate_policy(
        actor, features, first_index, "2024-01", "2026-10", args.crypto_cap
    )
    bc_full, _, _ = evaluate_policy(
        actor, features, first_index, str(first_date), "2026-10", args.crypto_cap
    )
    print_row("BC inverse-vol clone full", bc_full)
    print_row("BC inverse-vol clone test 2024-26", bc_test)

    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.lr
    )
    env = MappoAllocatorEnv(
        features,
        cost_bps=COST_BPS,
        episode_length=args.episode_length,
        start_index=train_start_idx,
        end_index=train_end_idx + 1,
        seed=args.seed,
        crypto_cap=args.crypto_cap,
    )
    best_state = copy.deepcopy(actor.state_dict())
    best_critic_state = copy.deepcopy(critic.state_dict())
    bc_val, _, _ = evaluate_policy(
        actor, features, first_index, "2022-01", "2023-12", args.crypto_cap
    )
    best_score = float(bc_val["sharpe"])
    best_update = 0
    print(
        f"BC baseline valSharpe={best_score:.3f} "
        f"valCAGR={bc_val['cagr'] * 100:.2f}% "
        f"valDD={bc_val['max_drawdown'] * 100:.1f}%"
    )
    started = time.time()
    gamma, lam = 0.95, 0.95
    for update in range(1, args.updates + 1):
        actor.eval()
        critic.eval()
        all_states, all_actions, all_oldlp = [], [], []
        all_adv, all_ret, all_global = [], [], []
        for _ in range(args.episodes):
            obs = env.reset()
            ep_states, ep_actions, ep_oldlp = [], [], []
            ep_rewards, ep_values = [], []
            for _step in range(env.episode_length):
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32)
                    logits = actor(obs_t)
                    dist = Categorical(logits=logits)
                    act = dist.sample()
                    value = float(
                        critic(obs_t.reshape(1, -1)).squeeze().item()
                    )
                ep_states.append(obs)
                ep_actions.append(act.numpy())
                ep_oldlp.append(dist.log_prob(act).numpy())
                ep_rewards.append(
                    env.step(act.numpy()).reward
                )
                ep_values.append(value)
                obs = env.features.all_obs(
                    min(env.index, len(features.index) - 1),
                    env.prev_weights,
                )
                if env.t >= env.episode_length or env.index >= env.end_index:
                    break
            with torch.no_grad():
                final_value = float(
                    critic(
                        torch.tensor(obs, dtype=torch.float32).reshape(1, -1)
                    ).item()
                )
            rewards_arr = np.asarray(ep_rewards)
            values_arr = np.asarray(ep_values)
            advantages = np.zeros(len(rewards_arr))
            gae = 0.0
            next_value = final_value
            for t in reversed(range(len(rewards_arr))):
                delta = rewards_arr[t] + gamma * next_value - values_arr[t]
                gae = delta + gamma * lam * gae
                advantages[t] = gae
                next_value = values_arr[t]
            returns_arr = advantages + values_arr
            states_arr = np.stack(ep_states)
            actions_arr = np.stack(ep_actions)
            oldlp_arr = np.stack(ep_oldlp)
            global_arr = states_arr.reshape(len(ep_states), -1)
            all_states.append(states_arr.reshape(-1, obs_dim))
            all_actions.append(actions_arr.reshape(-1))
            all_oldlp.append(oldlp_arr.reshape(-1))
            all_adv.append(np.repeat(advantages, len(SLEEVES)))
            all_ret.append(np.repeat(returns_arr, len(SLEEVES)))
            all_global.append(np.repeat(global_arr, len(SLEEVES), axis=0))
        s_flat = torch.tensor(np.concatenate(all_states), dtype=torch.float32)
        a_flat = torch.tensor(np.concatenate(all_actions), dtype=torch.long)
        oldlp_flat = torch.tensor(
            np.concatenate(all_oldlp), dtype=torch.float32
        )
        adv_flat = torch.tensor(
            np.concatenate(all_adv), dtype=torch.float32
        )
        ret_flat = torch.tensor(
            np.concatenate(all_ret), dtype=torch.float32
        )
        g_flat = torch.tensor(
            np.concatenate(all_global), dtype=torch.float32
        )
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
        batch = len(a_flat)
        actor.train()
        critic.train()
        for _epoch in range(args.ppo_epochs):
            perm = torch.randperm(batch)
            for start in range(0, batch, args.minibatch):
                idx = perm[start : start + args.minibatch]
                logits = actor(s_flat[idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(a_flat[idx])
                ratio = torch.exp(logp - oldlp_flat[idx])
                surr1 = ratio * adv_flat[idx]
                surr2 = torch.clamp(
                    ratio, 1.0 - args.clip, 1.0 + args.clip
                ) * adv_flat[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = dist.entropy().mean()
                value_pred = critic(g_flat[idx])
                value_loss = nn.functional.mse_loss(value_pred, ret_flat[idx])
                with torch.no_grad():
                    ref_dist = Categorical(
                        logits=reference_actor(s_flat[idx])
                    )
                kl_penalty = torch.distributions.kl_divergence(
                    dist, ref_dist
                ).mean()
                loss = (
                    actor_loss
                    + 0.5 * value_loss
                    - args.entropy_coef * entropy
                    + args.bc_kl * kl_penalty
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), 0.5
                )
                optimizer.step()
        if update % args.eval_every == 0 or update == args.updates:
            actor.eval()
            val_summary, _, _ = evaluate_policy(
                actor, features, first_index, "2022-01", "2023-12", args.crypto_cap
            )
            score = float(val_summary["sharpe"])
            if score > best_score:
                best_score = score
                best_update = update
                best_state = copy.deepcopy(actor.state_dict())
                best_critic_state = copy.deepcopy(critic.state_dict())
            print(
                f"update {update:03d} valSharpe={score:.3f} "
                f"valCAGR={val_summary['cagr'] * 100:.2f}% "
                f"valDD={val_summary['max_drawdown'] * 100:.1f}% "
                f"best={best_score:.3f}@{best_update} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    actor.load_state_dict(best_state)
    critic.load_state_dict(best_critic_state)
    actor.eval()
    test_summary, _, policy_weights = evaluate_policy(
        actor, features, first_index, "2024-01", "2026-10", args.crypto_cap
    )
    full_summary, _, _ = evaluate_policy(
        actor, features, first_index, str(first_date), "2026-10", args.crypto_cap
    )
    teacher_weights = teacher.loc[first_date:]
    t_net, t_held, t_turn = combine_sleeves(
        sleeves, teacher_weights, cost_bps=COST_BPS
    )
    teacher_test, _ = evaluate_series(
        t_net, start="2024-01", end="2026-10", held=t_held, turnover=t_turn
    )
    teacher_full, _ = evaluate_series(
        t_net, start=str(first_date), end="2026-10", held=t_held, turnover=t_turn
    )
    print(f"\nbest update={best_update} valSharpe={best_score:.3f}")
    print_row("MAPPO allocator full", full_summary)
    print_row("inverse-vol 15% teacher full", teacher_full)
    print_row("MAPPO allocator test 2024-26", test_summary)
    print_row("inverse-vol 15% test 2024-26", teacher_test)

    last_index = len(features.index) - 1
    prev_idx = max(first_index, last_index - 1)
    prev_weights = (
        policy_weights.iloc[-2].to_numpy(dtype=float)
        if len(policy_weights) >= 2
        else np.zeros(len(SLEEVES))
    )
    latest_weights = policy_weights.iloc[-1].to_numpy(dtype=float)
    explanation = features.explain(last_index, latest_weights, prev_weights)
    print("\nlatest:", json.dumps(explanation, indent=2))

    history = policy_weights.copy()
    history["regime"] = [
        features.regime(list(features.index).index(d))["regime"]
        for d in history.index
    ]
    history.to_csv(ROOT / "data/market/panel/mappo_allocator_weights.csv")

    artifact = {
        "feature_names": FEATURE_NAMES,
        "sleeves": SLEEVES,
        "hidden": args.hidden,
        "actor_state": {
            k: v.detach().cpu().tolist() for k, v in actor.state_dict().items()
        },
        "critic_state": {
            k: v.detach().cpu().tolist() for k, v in critic.state_dict().items()
        },
        "config": vars(args),
        "validation": {"best_update": best_update, "best_sharpe": best_score},
        "full": full_summary,
        "test": test_summary,
        "teacher_full": teacher_full,
        "teacher_test": teacher_test,
        "latest_explanation": explanation,
        "bc_accuracy": acc,
    }
    out = ROOT / "weights/mappo_market_allocator.json"
    out.write_text(json.dumps(artifact, indent=2))
    (ROOT / "data/market/panel/mappo_allocator_results.json").write_text(
        json.dumps(
            {
                "validation": artifact["validation"],
                "full": full_summary,
                "test": test_summary,
                "teacher_full": teacher_full,
                "teacher_test": teacher_test,
                "latest_explanation": explanation,
                "bc_accuracy": acc,
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--episode-length", type=int, default=18)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--bc-kl", type=float, default=0.1)
    parser.add_argument("--crypto-cap", type=float, default=CRYPTO_CAP_DEFAULT)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
