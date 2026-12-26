"""MAPPO on the agent-task scheduler env (non-trading demo).

Shared factorized actor across task slots (op wait/run x effort tier),
centralised critic over all slots, per-slot GAE, clipped PPO.
Compares the learned policy against scheduling baselines.

Usage:
  python3 rps-market/rl/train_scheduler_mappo.py --updates 150
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler_env import (  # noqa: E402
    DIFFICULTY_BUCKETS,
    FEATURE_NAMES,
    OBS_DIM,
    OP_COUNT,
    OP_RUN,
    OP_WAIT,
    STAKE_BUCKETS,
    TIER_COSTS,
    SchedulerConfig,
    SchedulerEnv,
    success_prob,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "weights", "scheduler_mappo.json")
EVAL_SEED = 20261224


class PolicyActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.op = nn.Linear(hidden, OP_COUNT)
        self.stake = nn.Linear(hidden, STAKE_BUCKETS)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        return self.op(h), self.stake(h)


class CentralCritic(nn.Module):
    def __init__(self, global_dim: int, hidden: int, num_agents: int):
        super().__init__()
        self.fc1 = nn.Linear(global_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, num_agents)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc2(torch.tanh(self.fc1(x))))
        return self.out(h)


def masked_dist(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    return Categorical(logits=logits.masked_fill(mask <= 0, -1e9))


def sample_factors(op_logits, stake_logits, op_mask, stake_mask):
    op_dist = masked_dist(op_logits, op_mask)
    op = op_dist.sample()
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs_stake = op != OP_WAIT
    smask = torch.where(needs_stake.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    stake = s_dist.sample()
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs_stake, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs_stake, s_dist.entropy(), zero)
    flat = torch.where(needs_stake, op * STAKE_BUCKETS + stake, torch.zeros_like(op))
    return op, stake, flat, logp, entropy


def factor_log_probs(op_logits, stake_logits, op, stake, op_mask, stake_mask):
    op_dist = masked_dist(op_logits, op_mask)
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs_stake = op != OP_WAIT
    smask = torch.where(needs_stake.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs_stake, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs_stake, s_dist.entropy(), zero)
    return logp, entropy


@torch.no_grad()
def deterministic_action(actor: PolicyActor, agent: dict) -> tuple[int, int]:
    obs = torch.tensor(agent["vector"], dtype=torch.float32).unsqueeze(0)
    op_mask = torch.tensor(agent["opMask"], dtype=torch.float32).unsqueeze(0)
    stake_mask = torch.tensor(agent["stakeMask"], dtype=torch.float32).unsqueeze(0)
    op_logits, stake_logits = actor(obs)
    op = int(torch.argmax(op_logits.masked_fill(op_mask <= 0, -1e9), dim=-1).item())
    if op == OP_WAIT:
        return OP_WAIT, 0
    stake = int(torch.argmax(stake_logits.masked_fill(stake_mask <= 0, -1e9), dim=-1).item())
    return op, stake


def heuristic_action(name: str, agent: dict, rng: np.random.Generator | None = None) -> tuple[int, int]:
    obs = agent["vector"]
    if obs[0] <= 0 or agent["opMask"][OP_RUN] <= 0:
        return OP_WAIT, 0
    difficulty = int(round(float(obs[1]) * (DIFFICULTY_BUCKETS - 1)))
    value = float(obs[2]) * 4.0
    affordable = [t for t in range(STAKE_BUCKETS) if agent["stakeMask"][t] > 0]
    if not affordable:
        return OP_WAIT, 0
    if name == "match":
        return (OP_RUN, difficulty) if difficulty in affordable else (OP_WAIT, 0)
    if name == "always_min":
        return OP_RUN, affordable[0]
    if name == "always_max":
        return OP_RUN, affordable[-1]
    if name == "ev_aware":
        best_tier = max(
            affordable,
            key=lambda t: success_prob(difficulty, t) * value - 0.15 * TIER_COSTS[t],
        )
        ev = success_prob(difficulty, best_tier) * value - 0.15 * TIER_COSTS[best_tier]
        return (OP_RUN, best_tier) if ev > 0 else (OP_WAIT, 0)
    if name == "random":
        assert rng is not None
        return OP_RUN, int(rng.choice(affordable))
    raise ValueError(name)


def run_policy(policy_name: str, actor: PolicyActor | None, seed: int) -> dict:
    env = SchedulerEnv(seed=seed)
    state = env.reset()
    totals = {"reward": 0.0, "completed": 0.0, "expired": 0.0, "runs": 0.0, "spent": 0.0}
    step = 0
    while True:
        ops, stakes = [], []
        for agent in state["agents"]:
            if policy_name == "learned" and actor is not None:
                op, stake = deterministic_action(actor, agent)
            else:
                rng = np.random.default_rng(seed + step) if policy_name == "random" else None
                op, stake = heuristic_action(policy_name, agent, rng)
            ops.append(op)
            stakes.append(stake)
        next_state = env.step(ops, stakes)
        info = next_state["info"]
        totals["reward"] += float(sum(next_state["rewards"]))
        totals["completed"] += info["completed"]
        totals["expired"] += info["expired"]
        totals["runs"] += info["runs"]
        totals["spent"] += info["spent"]
        state = next_state
        step += 1
        if state["done"]:
            break
    return totals


def evaluate(actor: PolicyActor | None, games: int = 40) -> dict:
    names = ["learned", "ev_aware", "match", "always_min", "always_max", "random"]
    out = {name: {"reward": 0.0, "completed": 0.0, "expired": 0.0, "runs": 0.0, "spent": 0.0} for name in names}
    for g in range(games):
        for name in names:
            res = run_policy(name, actor, EVAL_SEED + g)
            for k in out[name]:
                out[name][k] += res[k]
    for name in names:
        for k in out[name]:
            out[name][k] /= games
    return out


def format_eval(results: dict) -> str:
    lines = [
        f"{'policy':<12} {'reward':>9} {'done':>8} {'expired':>8} {'runs':>7} {'spent':>8}"
    ]
    for name, m in results.items():
        lines.append(
            f"{name:<12} {m['reward']:9.2f} {m['completed']:8.2f} {m['expired']:8.2f} "
            f"{m['runs']:7.2f} {m['spent']:8.2f}"
        )
    return "\n".join(lines)


def collect_bc_dataset(seed: int, episodes: int) -> dict:
    obs_rows, op_rows, stake_rows = [], [], []
    op_mask_rows, stake_mask_rows = [], []
    envs = [SchedulerEnv(seed=seed + i) for i in range(episodes)]
    states = [env.reset() for env in envs]
    done_count = 0
    while done_count < episodes:
        for n, env in enumerate(envs):
            state = states[n]
            ops, stakes = [], []
            for agent in state["agents"]:
                op, stake = heuristic_action("ev_aware", agent)
                obs_rows.append(agent["vector"])
                op_rows.append(op)
                stake_rows.append(stake)
                op_mask_rows.append(agent["opMask"])
                stake_mask_rows.append(agent["stakeMask"])
                ops.append(op)
                stakes.append(stake)
            next_state = env.step(ops, stakes)
            if next_state["done"]:
                done_count += 1
                states[n] = env.reset()
            else:
                states[n] = next_state
    return {
        "obs": torch.tensor(np.array(obs_rows), dtype=torch.float32),
        "op": torch.tensor(op_rows, dtype=torch.int64),
        "stake": torch.tensor(stake_rows, dtype=torch.int64),
        "op_mask": torch.tensor(np.array(op_mask_rows), dtype=torch.float32),
        "stake_mask": torch.tensor(np.array(stake_mask_rows), dtype=torch.float32),
    }


def behavior_clone(actor: PolicyActor, args: argparse.Namespace) -> None:
    if args.bc_epochs <= 0:
        return
    data = collect_bc_dataset(args.seed + 1000, args.bc_episodes)
    opt = optim.Adam(actor.parameters(), lr=args.bc_lr)
    n = data["obs"].shape[0]
    run_mask_all = data["op"] == OP_RUN
    for epoch in range(args.bc_epochs):
        perm = torch.randperm(n)
        total = 0.0
        correct = 0
        for start in range(0, n, 256):
            idx = perm[start : start + 256]
            op_logits, stake_logits = actor(data["obs"][idx])
            op_loss = nn.functional.cross_entropy(
                op_logits.masked_fill(data["op_mask"][idx] <= 0, -1e9), data["op"][idx]
            )
            run_idx = idx[run_mask_all[idx]]
            if run_idx.numel() > 0:
                _, stake_logits_run = actor(data["obs"][run_idx])
                stake_loss = nn.functional.cross_entropy(
                    stake_logits_run.masked_fill(data["stake_mask"][run_idx] <= 0, -1e9),
                    data["stake"][run_idx],
                )
            else:
                stake_loss = torch.zeros(())
            loss = op_loss + stake_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
            pred_op = torch.argmax(op_logits.masked_fill(data["op_mask"][idx] <= 0, -1e9), dim=-1)
            correct += int((pred_op == data["op"][idx]).sum().item())
        if epoch == args.bc_epochs - 1:
            print(
                f"bc epoch {epoch + 1}/{args.bc_epochs} loss={total / n:.4f} "
                f"op_acc={correct / n:.3f} samples={n}",
                flush=True,
            )


def train(args: argparse.Namespace) -> PolicyActor:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)

    cfg = SchedulerConfig()
    seats = cfg.seats
    n_envs = args.vec_envs
    horizon = cfg.episode_len
    global_dim = OBS_DIM * seats

    actor = PolicyActor(OBS_DIM, args.hidden)
    behavior_clone(actor, args)
    critic = CentralCritic(global_dim, args.hidden, seats)
    optimizer = optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    envs = [SchedulerEnv(cfg, seed=args.seed + i) for i in range(n_envs)]
    states = [env.reset() for env in envs]
    t_start = time.time()

    for update in range(1, args.updates + 1):
        obs_buf = np.zeros((horizon, n_envs, seats, OBS_DIM), dtype=np.float32)
        op_mask_buf = np.zeros((horizon, n_envs, seats, OP_COUNT), dtype=np.float32)
        stake_mask_buf = np.ones((horizon, n_envs, seats, STAKE_BUCKETS), dtype=np.float32)
        op_buf = np.zeros((horizon, n_envs, seats), dtype=np.int64)
        stake_buf = np.zeros((horizon, n_envs, seats), dtype=np.int64)
        logp_buf = np.zeros((horizon, n_envs, seats), dtype=np.float32)
        reward_buf = np.zeros((horizon, n_envs, seats), dtype=np.float32)

        for t in range(horizon):
            obs = np.zeros((n_envs, seats, OBS_DIM), dtype=np.float32)
            op_masks = np.zeros((n_envs, seats, OP_COUNT), dtype=np.float32)
            stake_masks = np.ones((n_envs, seats, STAKE_BUCKETS), dtype=np.float32)
            for n, state in enumerate(states):
                for a, agent in enumerate(state["agents"]):
                    obs[n, a] = agent["vector"]
                    op_masks[n, a] = agent["opMask"]
                    stake_masks[n, a] = agent["stakeMask"]
            obs_t = torch.tensor(obs).reshape(n_envs * seats, OBS_DIM)
            op_masks_t = torch.tensor(op_masks).reshape(n_envs * seats, OP_COUNT)
            stake_masks_t = torch.tensor(stake_masks).reshape(n_envs * seats, STAKE_BUCKETS)
            with torch.no_grad():
                op_logits, stake_logits = actor(obs_t)
                op, stake, flat, logp, _ = sample_factors(
                    op_logits, stake_logits, op_masks_t, stake_masks_t
                )
            op_np = op.numpy().reshape(n_envs, seats)
            stake_np = stake.numpy().reshape(n_envs, seats)
            for n, env in enumerate(envs):
                next_state = env.step(list(op_np[n]), list(stake_np[n]))
                reward_buf[t, n] = np.array(next_state["rewards"], dtype=np.float32)
                states[n] = env.reset() if next_state["done"] else next_state
            obs_buf[t] = obs
            op_mask_buf[t] = op_masks
            stake_mask_buf[t] = stake_masks
            op_buf[t] = op_np
            stake_buf[t] = stake_np
            logp_buf[t] = logp.numpy().reshape(n_envs, seats)

        with torch.no_grad():
            flat_obs = torch.tensor(obs_buf).reshape(horizon * n_envs, seats * OBS_DIM)
            values = critic(flat_obs).reshape(horizon, n_envs, seats).numpy()

        advantages = np.zeros_like(reward_buf)
        last_gae = np.zeros((n_envs, seats), dtype=np.float32)
        for t in reversed(range(horizon)):
            next_value = values[t + 1] if t + 1 < horizon else np.zeros((n_envs, seats), dtype=np.float32)
            not_done = 1.0 if t + 1 < horizon else 0.0
            delta = reward_buf[t] + args.gamma * next_value * not_done - values[t]
            last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        b_obs = torch.tensor(obs_buf).reshape(horizon * n_envs * seats, OBS_DIM)
        b_op_mask = torch.tensor(op_mask_buf).reshape(horizon * n_envs * seats, OP_COUNT)
        b_stake_mask = torch.tensor(stake_mask_buf).reshape(horizon * n_envs * seats, STAKE_BUCKETS)
        b_op = torch.tensor(op_buf).reshape(horizon * n_envs * seats)
        b_stake = torch.tensor(stake_buf).reshape(horizon * n_envs * seats)
        b_logp = torch.tensor(logp_buf).reshape(horizon * n_envs * seats)
        b_adv = torch.tensor(advantages).reshape(horizon * n_envs * seats)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = torch.tensor(returns).reshape(horizon * n_envs * seats)
        b_global = torch.tensor(obs_buf).reshape(horizon * n_envs, seats * OBS_DIM)
        b_value_old = torch.tensor(values).reshape(horizon * n_envs * seats)

        batch = b_obs.shape[0]
        indices = torch.arange(batch)
        for _epoch in range(args.ppo_epochs):
            perm = indices[torch.randperm(batch)]
            for start in range(0, batch, args.minibatch):
                idx = perm[start : start + args.minibatch]
                op_logits, stake_logits = actor(b_obs[idx])
                logp, entropy = factor_log_probs(
                    op_logits,
                    stake_logits,
                    b_op[idx],
                    b_stake[idx],
                    b_op_mask[idx],
                    b_stake_mask[idx],
                )
                ratio = torch.exp(logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * b_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_bonus = entropy.mean()
                step_idx = idx // seats
                seat_idx = idx % seats
                value_new = critic(b_global[step_idx])[torch.arange(idx.shape[0]), seat_idx]
                value_target = b_ret[idx]
                value_old = b_value_old[idx]
                value_clipped = value_old + torch.clamp(
                    value_new - value_old, -args.clip, args.clip
                )
                value_loss = 0.5 * torch.max(
                    (value_new - value_target) ** 2, (value_clipped - value_target) ** 2
                ).mean()
                loss = policy_loss + args.value_coef * value_loss - args.ent_coef * entropy_bonus
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                optimizer.step()

        if update % args.log_every == 0 or update == args.updates:
            with torch.no_grad():
                total_reward = float(reward_buf.sum()) / n_envs
            print(
                f"update {update:3d}/{args.updates} reward/episode={total_reward:7.2f} "
                f"entropy={entropy_bonus.item():.3f} elapsed={time.time() - t_start:5.1f}s",
                flush=True,
            )
    return actor


def export_policy(actor: PolicyActor, path: str, hidden: int) -> None:
    def rows(t):
        return [[round(v, 5) for v in row] for row in t.detach().cpu().tolist()]

    def vec(t):
        return [round(v, 5) for v in t.detach().cpu().tolist()]

    import json

    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "version": 1,
        "inputDim": OBS_DIM,
        "hidden": hidden,
        "featureNames": FEATURE_NAMES,
        "opNames": ["wait", "run"],
        "tierCosts": TIER_COSTS,
        "w1": rows(actor.fc1.weight),
        "b1": vec(actor.fc1.bias),
        "w2": rows(actor.fc2.weight),
        "b2": vec(actor.fc2.bias),
        "wop": rows(actor.op.weight),
        "bop": vec(actor.op.bias),
        "ws": rows(actor.stake.weight),
        "bs": vec(actor.stake.bias),
    }
    with open(path, "w") as handle:
        json.dump(payload, handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--vec-envs", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--bc-episodes", type=int, default=4)
    parser.add_argument("--bc-epochs", type=int, default=120)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=40)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    actor = train(args)
    results = evaluate(actor, args.eval_games)
    print(format_eval(results))
    export_policy(actor, args.out, args.hidden)
    print(f"saved {args.out}")
    assert results["learned"]["reward"] > results["random"]["reward"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
