"""MAPPO v2 market allocator: residual teacher adjustments + GRU memory.

- Base policy: capped inverse-vol 15% teacher (10% crypto cap).
- Three sleeve agents output bounded residual deltas [-10%, -5%, 0, +5%, +10%]
  through a shared GRU temporal encoder over a 6-month observation window.
- Deterministic coordinator projects joint weights: non-negative, crypto <=10%,
  gross <=100%.
- Central critic predicts per-agent values; each agent gets shared utility plus
  its leave-one-out difference reward.
- Walk-forward: train 2019-02..2021-12, val 2022-23, test 2024-26.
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
    SLEEVES,
    AllocatorFeatures,
    apply_crypto_cap,
)
from mappo_allocator_v2_env import (
    DELTAS,
    N_DELTAS,
    ZERO_DELTA,
    MappoAllocatorV2Env,
)
from research_multi_asset_trend import (
    combine_sleeves,
    evaluate_series,
    inverse_vol_weights,
    sleeve_returns,
)

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0


class V2ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, window: int, hidden: int = 48):
        super().__init__()
        self.window = window
        self.obs_dim = obs_dim
        self.input_proj = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.actor_head = nn.Linear(hidden, N_DELTAS)
        self.critic = nn.Sequential(
            nn.Linear(3 * window * obs_dim, hidden * 2),
            nn.Tanh(),
            nn.Linear(hidden * 2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        with torch.no_grad():
            self.actor_head.bias.zero_()
            self.actor_head.bias[ZERO_DELTA] = 1.5

    def actor_logits(self, obs: torch.Tensor) -> torch.Tensor:
        batch, agents, window, dim = obs.shape
        x = obs.reshape(batch * agents, window, dim)
        h = torch.tanh(self.input_proj(x))
        out, _ = self.gru(h)
        logits = self.actor_head(out[:, -1, :])
        return logits.reshape(batch, agents, N_DELTAS)

    def values(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs.reshape(obs.shape[0], -1))


def build_teacher(sleeves: pd.DataFrame) -> pd.DataFrame:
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
            apply_crypto_cap(row.to_numpy(dtype=float), CRYPTO_CAP_DEFAULT),
            index=teacher.columns,
        ),
        axis=1,
    )
    return teacher.dropna()


def rollout_weights(
    model: V2ActorCritic,
    env: MappoAllocatorV2Env,
    first_index: int,
    index,
) -> pd.DataFrame:
    model.eval()
    obs = env.reset(first_index)
    rows = []
    dates = []
    with torch.no_grad():
        while env.index < len(index):
            logits = model.actor_logits(
                torch.tensor(obs[None], dtype=torch.float32)
            )
            action = logits.argmax(dim=-1)[0].numpy()
            step = env.step(action)
            rows.append(step.weights)
            dates.append(index[env.index - 1])
            obs = step.obs
    return pd.DataFrame(rows, index=pd.PeriodIndex(dates, freq="M"), columns=SLEEVES)


def print_row(name: str, summary: dict) -> None:
    print(
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=16)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sleeves_all, _ = sleeve_returns("pit")
    sleeves = sleeves_all[SLEEVES]
    features = AllocatorFeatures(sleeves)
    teacher = build_teacher(sleeves)
    first_date = teacher.index.min()
    first_index = list(features.index).index(first_date)
    teacher_matrix = (
        teacher.reindex(features.index).fillna(0.0).loc[:, SLEEVES].to_numpy(dtype=float)
    )
    print(
        f"v2 sleeves {sleeves.index.min()}..{sleeves.index.max()} "
        f"first_teacher={first_date} first_index={first_index}"
    )

    train_start = pd.Period("2019-02", "M")
    train_end = pd.Period("2021-12", "M")
    train_start_idx = list(features.index).index(train_start)
    train_end_idx = list(features.index).index(train_end)
    env = MappoAllocatorV2Env(
        features,
        teacher_matrix,
        cost_bps=COST_BPS,
        episode_length=args.episode_length,
        window=args.window,
        start_index=train_start_idx,
        end_index=train_end_idx + 1,
        seed=args.seed,
    )
    eval_env = MappoAllocatorV2Env(
        features,
        teacher_matrix,
        cost_bps=COST_BPS,
        episode_length=10_000,
        window=args.window,
        start_index=first_index,
        end_index=len(features.index),
        seed=args.seed,
    )
    model = V2ActorCritic(env.obs_dim, args.window, args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gamma, lam = 0.95, 0.95

    def eval_current() -> tuple[dict, dict, pd.DataFrame]:
        weights_df = rollout_weights(model, eval_env, first_index, features.index)
        net, held, turn = combine_sleeves(sleeves, weights_df, COST_BPS)
        val_summary, _ = evaluate_series(
            net, start="2022-01", end="2023-12", held=held, turnover=turn
        )
        test_summary, _ = evaluate_series(
            net, start="2024-01", end=str(features.index.max()), held=held, turnover=turn
        )
        return val_summary, test_summary, weights_df

    best_state = copy.deepcopy(model.state_dict())
    best_val_score = -1e9
    best_update = 0
    started = time.time()
    for update in range(1, args.updates + 1):
        model.eval()
        all_obs, all_actions, all_oldlp = [], [], []
        all_adv, all_ret = [], []
        for _ in range(args.episodes):
            obs = env.reset()
            ep_obs, ep_act, ep_oldlp = [], [], []
            ep_rew, ep_val = [], []
            for _step in range(env.episode_length):
                obs_t = torch.tensor(obs[None], dtype=torch.float32)
                with torch.no_grad():
                    logits = model.actor_logits(obs_t)[0]  # (3,5)
                    dist = Categorical(logits=logits)
                    act = dist.sample()
                    logp = dist.log_prob(act)
                    val = model.values(obs_t)[0]
                step = env.step(act.numpy())
                ep_obs.append(obs)
                ep_act.append(act.numpy())
                ep_oldlp.append(logp.numpy())
                ep_rew.append(step.rewards)
                ep_val.append(val.numpy())
                obs = step.obs
                if step.done:
                    break
            with torch.no_grad():
                final_val = model.values(
                    torch.tensor(obs[None], dtype=torch.float32)
                )[0].numpy()
            rewards = np.asarray(ep_rew)
            values = np.asarray(ep_val)
            adv = np.zeros((len(rewards), len(SLEEVES)))
            gae = np.zeros(len(SLEEVES))
            next_val = final_val
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + gamma * next_val - values[t]
                gae = delta + gamma * lam * gae
                adv[t] = gae
                next_val = values[t]
            ret = adv + values
            all_obs.append(np.asarray(ep_obs))
            all_actions.append(np.asarray(ep_act))
            all_oldlp.append(np.asarray(ep_oldlp))
            all_adv.append(adv)
            all_ret.append(ret)
        obs_arr = np.concatenate(all_obs, axis=0)
        act_arr = np.concatenate(all_actions, axis=0)
        oldlp_arr = np.concatenate(all_oldlp, axis=0)
        adv_arr = np.concatenate(all_adv, axis=0)
        ret_arr = np.concatenate(all_ret, axis=0)
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

        states = torch.tensor(obs_arr, dtype=torch.float32)
        actions = torch.tensor(act_arr, dtype=torch.long)
        oldlp = torch.tensor(oldlp_arr, dtype=torch.float32)
        adv_t = torch.tensor(adv_arr, dtype=torch.float32)
        ret_t = torch.tensor(ret_arr, dtype=torch.float32)
        n = len(states)
        model.train()
        for _epoch in range(args.ppo_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, args.minibatch):
                idx = perm[start : start + args.minibatch]
                logits = model.actor_logits(states[idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions[idx])
                ratio = torch.exp(logp - oldlp[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = dist.entropy().mean()
                value_pred = model.values(states[idx])
                value_loss = nn.functional.mse_loss(value_pred, ret_t[idx])
                loss = actor_loss + 0.5 * value_loss - args.entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        if update % args.eval_every == 0 or update == args.updates:
            val_summary, test_summary, _ = eval_current()
            score = float(val_summary["sharpe"])
            if score > best_val_score:
                best_val_score = score
                best_update = update
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"update {update:03d} valSharpe={score:.3f} "
                f"valCAGR={val_summary['cagr'] * 100:.2f}% "
                f"valDD={val_summary['max_drawdown'] * 100:.1f}% "
                f"best={best_val_score:.3f}@{best_update} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    val_summary, test_summary, weights_df = eval_current()
    teacher_weights = teacher.loc[first_date:]
    t_net, t_held, t_turn = combine_sleeves(sleeves, teacher_weights, COST_BPS)
    teacher_val, _ = evaluate_series(
        t_net, start="2022-01", end="2023-12", held=t_held, turnover=t_turn
    )
    teacher_test, _ = evaluate_series(
        t_net, start="2024-01", end=str(features.index.max()), held=t_held, turnover=t_turn
    )
    print(f"\nbest update={best_update} valSharpe={best_val_score:.3f}")
    print_row("MAPPO v2 val 2022-23", val_summary)
    print_row("Teacher val 2022-23", teacher_val)
    print_row("MAPPO v2 test 2024-26", test_summary)
    print_row("Teacher test 2024-26", teacher_test)
    print("latest v2 weights:", weights_df.iloc[-1].round(3).to_dict())

    artifact = {
        "schema": "mappo_market_allocator_v2",
        "config": vars(args),
        "sleeves": SLEEVES,
        "obs_dim": env.obs_dim,
        "deltas": DELTAS.tolist(),
        "state": {
            k: v.detach().cpu().tolist() for k, v in best_state.items()
        },
        "validation": {"best_update": best_update, "best_sharpe": best_val_score},
        "val": val_summary,
        "test": test_summary,
        "teacher_val": teacher_val,
        "teacher_test": teacher_test,
        "latest_weights": {
            k: round(float(v), 4) for k, v in weights_df.iloc[-1].items()
        },
    }
    out = ROOT / "weights/mappo_market_allocator_v2.json"
    out.write_text(json.dumps(artifact, indent=2))
    (ROOT / "data/market/panel/mappo_allocator_v2_results.json").write_text(
        json.dumps(
            {
                "config": vars(args),
                "validation": artifact["validation"],
                "val": val_summary,
                "test": test_summary,
                "teacher_val": teacher_val,
                "teacher_test": teacher_test,
                "latest_weights": artifact["latest_weights"],
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
