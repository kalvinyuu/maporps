"""MAPPO over the combined real-market env (EPL + 3 UK/IE horse tracks).

Uses real model probabilities + real odds from real_models.py. Shared factorized
actor across seats (op wait/matched/book/back_ex/lay_ex x outcome x stake),
centralised critic, per-seat GAE, clipped PPO. BC warm-start from a model-EV
heuristic, then PPO. Evaluated on out-of-sample real events only.

Usage:
  python3 rps-market/rl/train_real_mappo.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_market_env import (  # noqa: E402
    GLOBAL_FEATURES,
    MAX_OUTCOMES,
    OBS_DIM,
    OP_BACK_EX,
    OP_BOOK,
    OP_COUNT,
    OP_LAY_EX,
    OP_MATCHED,
    OP_NAMES,
    OP_WAIT,
    OUTCOME_FEATURES,
    STAKE_BUCKETS,
    RealMarketConfig,
    RealMarketEnv,
    load_real_event_splits,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "weights", "real_mappo.json")
EVAL_SEED = 20261224
BOOK_VALUE_EDGE = 0.05
MATCHED_EDGE = 0.015


class PolicyActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.op = nn.Linear(hidden, OP_COUNT)
        self.contract = nn.Linear(hidden, MAX_OUTCOMES)
        self.stake = nn.Linear(hidden, STAKE_BUCKETS)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        return self.op(h), self.contract(h), self.stake(h)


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


def _selected_contract_mask(op, contract_masks):
    idx = op.clamp(0, OP_COUNT - 1).view(-1, 1, 1).expand(-1, 1, MAX_OUTCOMES)
    return contract_masks.gather(1, idx).squeeze(1)


def sample_factors(op_logits, contract_logits, stake_logits, op_mask, contract_masks, stake_mask):
    op_dist = masked_dist(op_logits, op_mask)
    op = op_dist.sample()
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs = op != OP_WAIT
    cmask = _selected_contract_mask(op, contract_masks)
    cmask = torch.where(needs.unsqueeze(1), cmask, torch.ones_like(cmask))
    c_dist = masked_dist(contract_logits, cmask)
    contract = c_dist.sample()
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs, c_dist.log_prob(contract), zero)
    entropy = entropy + torch.where(needs, c_dist.entropy(), zero)
    smask = torch.where(needs.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    stake = s_dist.sample()
    logp = logp + torch.where(needs, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs, s_dist.entropy(), zero)
    return op, contract, stake, logp, entropy


def factor_log_probs(
    op_logits,
    contract_logits,
    stake_logits,
    op,
    contract,
    stake,
    op_mask,
    contract_masks,
    stake_mask,
):
    op_dist = masked_dist(op_logits, op_mask)
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs = op != OP_WAIT
    cmask = _selected_contract_mask(op, contract_masks)
    cmask = torch.where(needs.unsqueeze(1), cmask, torch.ones_like(cmask))
    c_dist = masked_dist(contract_logits, cmask)
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs, c_dist.log_prob(contract), zero)
    entropy = entropy + torch.where(needs, c_dist.entropy(), zero)
    smask = torch.where(needs.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    logp = logp + torch.where(needs, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs, s_dist.entropy(), zero)
    return logp, entropy


# Per-outcome offsets from real_market_env._obs.
F_MATCHED_ROI = 5
F_BOOK_VALUE = 6


@torch.no_grad()
def deterministic_action(actor: PolicyActor, agent: dict) -> tuple[int, int, int]:
    obs = torch.tensor(agent["vector"], dtype=torch.float32).unsqueeze(0)
    op_logits, contract_logits, stake_logits = actor(obs)
    op_mask = torch.tensor(agent["opMask"], dtype=torch.float32).unsqueeze(0)
    op = int(torch.argmax(op_logits.masked_fill(op_mask <= 0, -1e9), dim=-1).item())
    if op == OP_WAIT:
        return OP_WAIT, 0, 0
    cmask = torch.tensor(agent["contractMask"][op], dtype=torch.float32).unsqueeze(0)
    contract = int(torch.argmax(contract_logits.masked_fill(cmask <= 0, -1e9), dim=-1).item())
    smask = torch.tensor(agent["stakeMask"], dtype=torch.float32).unsqueeze(0)
    stake = int(torch.argmax(stake_logits.masked_fill(smask <= 0, -1e9), dim=-1).item())
    return op, contract, stake


def _best_outcome(agent: dict, op: int, feature: int) -> tuple[int, float]:
    if not agent["opMask"][op]:
        return -1, -1e9
    vec = agent["vector"]
    row = agent["contractMask"][op]
    best_i = -1
    best_v = -1e9
    for i in range(MAX_OUTCOMES):
        if not row[i]:
            continue
        value = float(vec[GLOBAL_FEATURES + i * OUTCOME_FEATURES + feature])
        if value > best_v:
            best_v = value
            best_i = i
    return best_i, best_v


def ev_heuristic_action(agent: dict) -> tuple[int, int, int]:
    idx, roi = _best_outcome(agent, OP_MATCHED, F_MATCHED_ROI)
    if idx >= 0 and roi >= MATCHED_EDGE * 5.0:
        return OP_MATCHED, idx, 5
    idx, value = _best_outcome(agent, OP_BOOK, F_BOOK_VALUE)
    if idx >= 0 and value >= BOOK_VALUE_EDGE * 5.0:
        return OP_BOOK, idx, 3
    return OP_WAIT, 0, 0


def matched_only_action(agent: dict) -> tuple[int, int, int]:
    idx, roi = _best_outcome(agent, OP_MATCHED, F_MATCHED_ROI)
    if idx >= 0 and roi >= MATCHED_EDGE * 5.0:
        return OP_MATCHED, idx, 5
    return OP_WAIT, 0, 0


def book_value_action(agent: dict) -> tuple[int, int, int]:
    idx, value = _best_outcome(agent, OP_BOOK, F_BOOK_VALUE)
    if idx >= 0 and value >= BOOK_VALUE_EDGE * 5.0:
        return OP_BOOK, idx, 3
    return OP_WAIT, 0, 0


def random_action(agent: dict, rng: np.random.Generator) -> tuple[int, int, int]:
    feasible = [op for op in range(OP_COUNT) if agent["opMask"][op]]
    op = int(rng.choice(feasible))
    if op == OP_WAIT:
        return OP_WAIT, 0, 0
    row = agent["contractMask"][op]
    options = [i for i in range(MAX_OUTCOMES) if row[i]]
    return op, int(rng.choice(options)), int(rng.integers(0, STAKE_BUCKETS))


def run_policy(
    policy_name: str,
    actor: PolicyActor | None,
    events: list,
    episodes: int,
    seed: int = EVAL_SEED,
) -> dict:
    cfg = RealMarketConfig(sequential=True)
    env = RealMarketEnv(events, cfg, seed=seed)
    rng = np.random.default_rng(seed + 99)
    totals = {
        "reward": 0.0,
        "pnl": 0.0,
        "pnl_epl": 0.0,
        "pnl_racing": 0.0,
        "matched": 0,
        "book": 0,
        "back_ex": 0,
        "lay_ex": 0,
        "bankroll": 0.0,
    }
    for _ in range(episodes):
        state = env.reset()
        while True:
            ops, contracts, stakes = [], [], []
            for agent in state["agents"]:
                if policy_name == "learned" and actor is not None:
                    action = deterministic_action(actor, agent)
                elif policy_name == "ev_heuristic":
                    action = ev_heuristic_action(agent)
                elif policy_name == "matched_only":
                    action = matched_only_action(agent)
                elif policy_name == "book_value":
                    action = book_value_action(agent)
                elif policy_name == "random":
                    action = random_action(agent, rng)
                elif policy_name == "wait":
                    action = (OP_WAIT, 0, 0)
                else:
                    raise ValueError(policy_name)
                ops.append(action[0])
                contracts.append(action[1])
                stakes.append(action[2])
            state = env.step(ops, contracts, stakes)
            info = state["info"]
            totals["reward"] += float(sum(state["rewards"]))
            step_pnl = float(sum(info["pnl"]))
            totals["pnl"] += step_pnl
            if info["sport"] == 3:
                totals["pnl_epl"] += step_pnl
            else:
                totals["pnl_racing"] += step_pnl
            totals["matched"] += int(info["matched"])
            totals["book"] += int(info["book"])
            totals["back_ex"] += int(info["back_ex"])
            totals["lay_ex"] += int(info["lay_ex"])
            if state["done"]:
                totals["bankroll"] += float(np.mean(env.bankroll))
                break
    return totals


def evaluate(
    actor: PolicyActor | None, events: list, episodes: int
) -> dict:
    names = ["learned", "ev_heuristic", "matched_only", "book_value", "random", "wait"]
    keys = [
        "reward",
        "pnl",
        "pnl_epl",
        "pnl_racing",
        "matched",
        "book",
        "back_ex",
        "lay_ex",
        "bankroll",
    ]
    out = {name: {k: 0.0 for k in keys} for name in names}
    for name in names:
        res = run_policy(name, actor, events, episodes)
        for k in keys:
            out[name][k] = res[k] / max(1, episodes)
    return out


def format_eval(results: dict) -> str:
    header = (
        f"{'policy':<14} {'reward':>9} {'pnl':>8} {'epl':>8} {'racing':>8} "
        f"{'bank':>7} {'matched':>8} {'book':>6} {'bex':>6} {'lex':>6}"
    )
    lines = [header]
    for name, m in results.items():
        lines.append(
            f"{name:<14} {m['reward']:9.2f} {m['pnl']:8.2f} {m['pnl_epl']:8.2f} "
            f"{m['pnl_racing']:8.2f} {m['bankroll']:7.1f} {m['matched']:8.2f} "
            f"{m['book']:6.2f} {m['back_ex']:6.2f} {m['lay_ex']:6.2f}"
        )
    return "\n".join(lines)


def collect_bc_dataset(events: list, seed: int, episodes: int) -> dict:
    cfg = RealMarketConfig(sequential=True)
    env = RealMarketEnv(events, cfg, seed=seed)
    obs_rows, op_rows, contract_rows, stake_rows = [], [], [], []
    op_mask_rows, contract_mask_rows, stake_mask_rows = [], [], []
    for _ in range(episodes):
        state = env.reset()
        while True:
            ops, contracts, stakes = [], [], []
            for agent in state["agents"]:
                op, contract, stake = ev_heuristic_action(agent)
                obs_rows.append(agent["vector"])
                op_rows.append(op)
                contract_rows.append(contract)
                stake_rows.append(stake)
                op_mask_rows.append(agent["opMask"])
                contract_mask_rows.append(agent["contractMask"][op])
                stake_mask_rows.append(agent["stakeMask"])
                ops.append(op)
                contracts.append(contract)
                stakes.append(stake)
            state = env.step(ops, contracts, stakes)
            if state["done"]:
                break
    return {
        "obs": torch.tensor(np.array(obs_rows), dtype=torch.float32),
        "op": torch.tensor(op_rows, dtype=torch.int64),
        "contract": torch.tensor(contract_rows, dtype=torch.int64),
        "stake": torch.tensor(stake_rows, dtype=torch.int64),
        "op_mask": torch.tensor(np.array(op_mask_rows), dtype=torch.float32),
        "contract_mask": torch.tensor(np.array(contract_mask_rows), dtype=torch.float32),
        "stake_mask": torch.tensor(np.array(stake_mask_rows), dtype=torch.float32),
    }


def behavior_clone(actor: PolicyActor, args: argparse.Namespace, events: list) -> None:
    if args.bc_epochs <= 0:
        return
    data = collect_bc_dataset(events, args.seed + 1000, args.bc_episodes)
    opt = optim.Adam(actor.parameters(), lr=args.bc_lr)
    n = data["obs"].shape[0]
    trade_all = data["op"] != OP_WAIT
    for epoch in range(args.bc_epochs):
        perm = torch.randperm(n)
        total = 0.0
        correct = 0
        for start in range(0, n, 256):
            idx = perm[start : start + 256]
            op_logits, _, _ = actor(data["obs"][idx])
            op_loss = nn.functional.cross_entropy(
                op_logits.masked_fill(data["op_mask"][idx] <= 0, -1e9), data["op"][idx]
            )
            trade_idx = idx[trade_all[idx]]
            if trade_idx.numel() > 0:
                _, contract_logits_t, stake_logits_t = actor(data["obs"][trade_idx])
                contract_loss = nn.functional.cross_entropy(
                    contract_logits_t.masked_fill(data["contract_mask"][trade_idx] <= 0, -1e9),
                    data["contract"][trade_idx],
                )
                stake_loss = nn.functional.cross_entropy(
                    stake_logits_t.masked_fill(data["stake_mask"][trade_idx] <= 0, -1e9),
                    data["stake"][trade_idx],
                )
            else:
                contract_loss = torch.zeros(())
                stake_loss = torch.zeros(())
            loss = op_loss + contract_loss + stake_loss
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


def train_real(args: argparse.Namespace, splits: dict, actor: PolicyActor) -> tuple[PolicyActor, CentralCritic]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    cfg = RealMarketConfig()
    seats = cfg.seats
    n_envs = args.vec_envs
    horizon = cfg.events_per_episode
    actor = PolicyActor(OBS_DIM, args.hidden)
    train_events = splits["train"]
    behavior_clone(actor, args, train_events)
    critic = CentralCritic(OBS_DIM * seats, args.hidden, seats)
    optimizer = optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
    envs = [
        RealMarketEnv(train_events, cfg, seed=args.seed + 100 + i) for i in range(n_envs)
    ]
    states = [env.reset() for env in envs]
    t_start = time.time()

    for update in range(1, args.updates + 1):
        obs_buf = np.zeros((horizon, n_envs, seats, OBS_DIM), dtype=np.float32)
        op_mask_buf = np.zeros((horizon, n_envs, seats, OP_COUNT), dtype=np.float32)
        contract_mask_buf = np.zeros(
            (horizon, n_envs, seats, OP_COUNT, MAX_OUTCOMES), dtype=np.float32
        )
        stake_mask_buf = np.ones((horizon, n_envs, seats, STAKE_BUCKETS), dtype=np.float32)
        op_buf = np.zeros((horizon, n_envs, seats), dtype=np.int64)
        contract_buf = np.zeros((horizon, n_envs, seats), dtype=np.int64)
        stake_buf = np.zeros((horizon, n_envs, seats), dtype=np.int64)
        logp_buf = np.zeros((horizon, n_envs, seats), dtype=np.float32)
        reward_buf = np.zeros((horizon, n_envs, seats), dtype=np.float32)

        for t in range(horizon):
            obs = np.zeros((n_envs, seats, OBS_DIM), dtype=np.float32)
            op_masks = np.zeros((n_envs, seats, OP_COUNT), dtype=np.float32)
            contract_masks = np.zeros((n_envs, seats, OP_COUNT, MAX_OUTCOMES), dtype=np.float32)
            stake_masks = np.ones((n_envs, seats, STAKE_BUCKETS), dtype=np.float32)
            for n, state in enumerate(states):
                for a, agent in enumerate(state["agents"]):
                    obs[n, a] = agent["vector"]
                    op_masks[n, a] = agent["opMask"]
                    contract_masks[n, a] = agent["contractMask"]
                    stake_masks[n, a] = agent["stakeMask"]
            obs_t = torch.tensor(obs).reshape(n_envs * seats, OBS_DIM)
            op_masks_t = torch.tensor(op_masks).reshape(n_envs * seats, OP_COUNT)
            contract_masks_t = torch.tensor(contract_masks).reshape(
                n_envs * seats, OP_COUNT, MAX_OUTCOMES
            )
            stake_masks_t = torch.tensor(stake_masks).reshape(n_envs * seats, STAKE_BUCKETS)
            with torch.no_grad():
                op_logits, contract_logits, stake_logits = actor(obs_t)
                op, contract, stake, logp, _ = sample_factors(
                    op_logits,
                    contract_logits,
                    stake_logits,
                    op_masks_t,
                    contract_masks_t,
                    stake_masks_t,
                )
            op_np = op.numpy().reshape(n_envs, seats)
            contract_np = contract.numpy().reshape(n_envs, seats)
            stake_np = stake.numpy().reshape(n_envs, seats)
            next_states = []
            for n, env in enumerate(envs):
                next_state = env.step(list(op_np[n]), list(contract_np[n]), list(stake_np[n]))
                reward_buf[t, n] = np.array(next_state["rewards"], dtype=np.float32)
                next_states.append(env.reset() if next_state["done"] else next_state)
            states = next_states
            obs_buf[t] = obs
            op_mask_buf[t] = op_masks
            contract_mask_buf[t] = contract_masks
            stake_mask_buf[t] = stake_masks
            op_buf[t] = op_np
            contract_buf[t] = contract_np
            stake_buf[t] = stake_np
            logp_buf[t] = logp.numpy().reshape(n_envs, seats)

        with torch.no_grad():
            flat_obs = torch.tensor(obs_buf).reshape(horizon * n_envs, seats * OBS_DIM)
            values = critic(flat_obs).reshape(horizon, n_envs, seats).numpy()

        advantages = np.zeros_like(reward_buf)
        last_gae = np.zeros((n_envs, seats), dtype=np.float32)
        for t in reversed(range(horizon)):
            next_value = (
                values[t + 1] if t + 1 < horizon else np.zeros((n_envs, seats), dtype=np.float32)
            )
            not_done = 1.0 if t + 1 < horizon else 0.0
            delta = reward_buf[t] + args.gamma * next_value * not_done - values[t]
            last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        total = horizon * n_envs * seats
        b_obs = torch.tensor(obs_buf).reshape(total, OBS_DIM)
        b_op_mask = torch.tensor(op_mask_buf).reshape(total, OP_COUNT)
        b_contract_mask = torch.tensor(contract_mask_buf).reshape(
            total, OP_COUNT, MAX_OUTCOMES
        )
        b_stake_mask = torch.tensor(stake_mask_buf).reshape(total, STAKE_BUCKETS)
        b_op = torch.tensor(op_buf).reshape(total)
        b_contract = torch.tensor(contract_buf).reshape(total)
        b_stake = torch.tensor(stake_buf).reshape(total)
        b_logp = torch.tensor(logp_buf).reshape(total)
        b_adv = torch.tensor(advantages).reshape(total)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = torch.tensor(returns).reshape(total)
        b_global = torch.tensor(obs_buf).reshape(horizon * n_envs, seats * OBS_DIM)
        b_value_old = torch.tensor(values).reshape(total)
        indices = torch.arange(total)

        for _ in range(args.ppo_epochs):
            perm = indices[torch.randperm(total)]
            for start in range(0, total, args.minibatch):
                idx = perm[start : start + args.minibatch]
                op_logits, contract_logits, stake_logits = actor(b_obs[idx])
                logp, entropy = factor_log_probs(
                    op_logits,
                    contract_logits,
                    stake_logits,
                    b_op[idx],
                    b_contract[idx],
                    b_stake[idx],
                    b_op_mask[idx],
                    b_contract_mask[idx],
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
                nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), 0.5
                )
                optimizer.step()

        if update % args.log_every == 0 or update == args.updates:
            with torch.no_grad():
                total_reward = float(reward_buf.sum()) / n_envs
            print(
                f"update {update:3d}/{args.updates} reward/episode={total_reward:7.2f} "
                f"entropy={entropy_bonus.item():.3f} elapsed={time.time() - t_start:5.1f}s",
                flush=True,
            )
    return actor, critic


def export_policy(actor: PolicyActor, path: str, hidden: int) -> None:
    def rows(t):
        return [[round(v, 5) for v in row] for row in t.detach().cpu().tolist()]

    def vec(t):
        return [round(v, 5) for v in t.detach().cpu().tolist()]

    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "version": 1,
        "inputDim": OBS_DIM,
        "hidden": hidden,
        "opNames": OP_NAMES,
        "outcomeCount": MAX_OUTCOMES,
        "stakeBuckets": STAKE_BUCKETS,
        "w1": rows(actor.fc1.weight),
        "b1": vec(actor.fc1.bias),
        "w2": rows(actor.fc2.weight),
        "b2": vec(actor.fc2.bias),
        "wop": rows(actor.op.weight),
        "bop": vec(actor.op.bias),
        "wc": rows(actor.contract.weight),
        "bc": vec(actor.contract.bias),
        "ws": rows(actor.stake.weight),
        "bs": vec(actor.stake.bias),
    }
    with open(path, "w") as handle:
        json.dump(payload, handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--vec-envs", type=int, default=8)
    parser.add_argument("--bc-epochs", type=int, default=100)
    parser.add_argument("--bc-episodes", type=int, default=20)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    splits = load_real_event_splits()
    print(
        f"events train={len(splits['train'])} (EPL {len(splits['epl_train'])}, "
        f"racing {len(splits['racing_train'])}) "
        f"test={len(splits['test'])} (EPL {len(splits['epl_test'])}, "
        f"racing {len(splits['racing_test'])})",
        flush=True,
    )
    torch.manual_seed(args.seed)
    actor = PolicyActor(OBS_DIM, args.hidden)
    actor, _ = train_real(args, splits, actor)
    test_events = splits["test"]
    episodes = args.eval_episodes or max(1, len(test_events) // RealMarketConfig().events_per_episode)
    results = evaluate(actor, test_events, episodes)
    print(f"TEST ({episodes} windows of {RealMarketConfig().events_per_episode} events):")
    print(format_eval(results))
    train_results = evaluate(actor, splits["train"], episodes)
    print(f"TRAIN ({episodes} windows):")
    print(format_eval(train_results))
    export_policy(actor, args.out, args.hidden)
    print(f"saved {args.out}")
    assert results["learned"]["reward"] >= results["random"]["reward"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
