"""MAPPO on Polymarket prediction markets (factorized shared actor × seats).

Pipeline:
1. Load the cached resolved binary markets (fetch_polymarket.py) and split them
   chronologically into train / validation / test by resolution timestamp.
2. Fit a simple logistic recalibration teacher on the training split.
3. Behaviour-clone the teacher into the factorized actor (op × stake).
4. MAPPO: shared actor across seats, centralised critic over concatenated seat
   observations, per-agent GAE, clipped PPO, KL anchor, risk-aware env reward.
5. Select checkpoints on validation risk-adjusted return, score test once.

Usage:
  bun run rps:fetch:polymarket
  python3 rps-market/rl/train_polymarket_mappo.py --updates 40
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from market_env import RewardConfig  # noqa: E402
from polymarket_env import (  # noqa: E402
    FEATURE_NAMES,
    OBS_DIM,
    OP_BUY_YES,
    OP_COUNT,
    OP_WAIT,
    STAKE_BUCKETS,
    Calibration,
    IsotonicCalibration,
    PolymarketConfig,
    PolymarketEnv,
    factors_from_flat,
    fit_calibration,
    fit_isotonic_calibration,
    flat_action,
    teacher_action,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, "data", "market", "polymarket", "markets.json")
DEFAULT_OUT = os.path.join(ROOT, "weights", "polymarket_mappo.json")


class PolicyActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128):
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


def sample_factors(
    op_logits: torch.Tensor,
    stake_logits: torch.Tensor,
    op_mask: torch.Tensor,
    stake_mask: torch.Tensor,
):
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


def factor_log_probs(
    op_logits: torch.Tensor,
    stake_logits: torch.Tensor,
    op: torch.Tensor,
    stake: torch.Tensor,
    op_mask: torch.Tensor,
    stake_mask: torch.Tensor,
):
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


def factor_kl(
    anchor: tuple[torch.Tensor, torch.Tensor],
    current: tuple[torch.Tensor, torch.Tensor],
    op: torch.Tensor,
    stake: torch.Tensor,
    op_mask: torch.Tensor,
    stake_mask: torch.Tensor,
) -> torch.Tensor:
    a_op, a_s = anchor
    c_op, c_s = current

    def kl_term(a_logits: torch.Tensor, c_logits: torch.Tensor, mask: torch.Tensor):
        a_masked = torch.where(mask, a_logits, torch.full_like(a_logits, -1e9))
        c_masked = torch.where(mask, c_logits, torch.full_like(c_logits, -1e9))
        a_lp = torch.log_softmax(a_masked, dim=-1)
        c_lp = torch.log_softmax(c_masked, dim=-1)
        return (a_lp.exp() * (a_lp - c_lp)).sum(dim=-1)

    kl = kl_term(a_op, c_op, op_mask > 0)
    needs_stake = op != OP_WAIT
    smask = torch.where(needs_stake.unsqueeze(1), stake_mask > 0, torch.ones_like(stake_mask > 0))
    kl = kl + torch.where(needs_stake, kl_term(a_s, c_s, smask), torch.zeros_like(kl))
    return kl.mean()


@torch.no_grad()
def deterministic_action(actor: PolicyActor, agent: dict) -> int:
    obs = torch.tensor(agent["vector"], dtype=torch.float32).unsqueeze(0)
    op_mask = torch.tensor(agent["opMask"], dtype=torch.float32).unsqueeze(0)
    stake_mask = torch.tensor(agent["stakeMask"], dtype=torch.float32).unsqueeze(0)
    op_logits, stake_logits = actor(obs)
    op = int(op_logits.masked_fill(op_mask <= 0, -1e9).argmax(dim=-1).item())
    if op == OP_WAIT:
        return flat_action(OP_WAIT, 0)
    stake = int(stake_logits.masked_fill(stake_mask <= 0, -1e9).argmax(dim=-1).item())
    return flat_action(op, stake)


def quantile(ordered: list[float], q: float) -> float:
    count = len(ordered)
    if count == 1:
        return float(ordered[0])
    position = (count - 1) * q
    low = int(position)
    high = min(low + 1, count - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_returns(returns: list[float]) -> dict:
    ordered = sorted(returns)
    count = len(ordered)
    cvar_n = max(1, int(math.ceil(0.05 * count)))
    mean_log = sum(math.log(max(1.0 + value, 1e-6)) for value in ordered) / count
    return {
        "n": count,
        "median": round(quantile(ordered, 0.5), 4),
        "mean": round(sum(ordered) / count, 4),
        "p10": round(quantile(ordered, 0.1), 4),
        "p25": round(quantile(ordered, 0.25), 4),
        "p90": round(quantile(ordered, 0.9), 4),
        "cvar5": round(sum(ordered[:cvar_n]) / cvar_n, 4),
        "win_rate": round(sum(1 for value in ordered if value > 0.0) / count, 3),
        "mean_log": round(mean_log, 4),
    }


def risk_score(summary: dict) -> float:
    """MAPPO selects checkpoints on mean log terminal wealth (the env objective)."""
    return summary["mean_log"]


EVAL_SEED = 20261223


@torch.no_grad()
def evaluate(
    actor: PolicyActor | None,
    markets: list[dict],
    config: PolymarketConfig,
    calibration: Calibration | IsotonicCalibration,
    teacher: dict,
    policy: str = "actor",
    episodes: int = 40,
) -> tuple[dict, list[float]]:
    env = PolymarketEnv(markets, config, seed=EVAL_SEED)
    returns: list[float] = []
    for episode in range(episodes):
        state = env.reset(seed=EVAL_SEED + episode)
        while not state["done"]:
            actions = []
            for agent in state["agents"]:
                if policy == "teacher":
                    actions.append(teacher_action(agent["vector"], calibration, **teacher))
                elif policy == "hold_yes":
                    if state["index"] == 0:
                        actions.append(flat_action(OP_BUY_YES, STAKE_BUCKETS - 1))
                    else:
                        actions.append(flat_action(OP_WAIT, 0))
                elif policy == "no_trade":
                    actions.append(flat_action(OP_WAIT, 0))
                else:
                    assert actor is not None
                    actions.append(deterministic_action(actor, agent))
            state = env.step(actions)
        returns.extend(wealth - 1.0 for wealth in env.episode_wealth())
    return summarize_returns(returns), returns


def build_bc_dataset(
    markets: list[dict],
    config: PolymarketConfig,
    calibration: Calibration | IsotonicCalibration,
    teacher: dict,
) -> dict[str, torch.Tensor]:
    env = PolymarketEnv(markets, config, seed=0)
    xs, ops, stakes, op_masks, stake_masks = [], [], [], [], []
    for index in range(len(markets)):
        state = env.reset(market_index=index)
        while not state["done"]:
            agent = state["agents"][0]
            action = teacher_action(agent["vector"], calibration, **teacher)
            op, stake = factors_from_flat(action)
            if agent["opMask"][op] <= 0:
                op, stake = OP_WAIT, 0
                action = flat_action(op, stake)
            xs.append(agent["vector"])
            ops.append(op)
            stakes.append(stake)
            op_masks.append(agent["opMask"])
            stake_masks.append(agent["stakeMask"])
            state = env.step([action])
    return {
        "obs": torch.tensor(np.stack(xs), dtype=torch.float32),
        "op": torch.tensor(ops, dtype=torch.long),
        "stake": torch.tensor(stakes, dtype=torch.long),
        "op_mask": torch.tensor(np.stack(op_masks), dtype=torch.float32),
        "stake_mask": torch.tensor(np.stack(stake_masks), dtype=torch.float32),
    }


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Per-sample CE with smoothing spread only over valid (mask > 0) actions."""
    valid = mask > 0
    logp = torch.log_softmax(logits.masked_fill(~valid, -1e9), dim=-1)
    logp = torch.where(valid, logp, torch.zeros_like(logp))
    onehot = F.one_hot(labels, logits.shape[-1]).to(logp.dtype)
    uniform = valid.to(logp.dtype) / valid.to(logp.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
    target = (1.0 - label_smoothing) * onehot + label_smoothing * uniform
    return -(target * logp).sum(dim=-1)


def train_bc(
    actor: PolicyActor,
    data: dict[str, torch.Tensor],
    epochs: int,
    lr: float,
    minibatch: int,
    seed: int,
    label_smoothing: float = 0.0,
    trade_weight: float = 1.0,
) -> dict[str, float]:
    torch.manual_seed(seed)
    optimizer = optim.Adam(actor.parameters(), lr=lr)
    total = data["obs"].shape[0]
    last = {"loss": 0.0, "op_acc": 0.0, "stake_acc": 0.0}
    for _ in range(epochs):
        permutation = torch.randperm(total)
        for start in range(0, total, minibatch):
            batch = permutation[start : start + minibatch]
            op_logits, stake_logits = actor(data["obs"][batch])
            op_mask = data["op_mask"][batch]
            stake_mask = data["stake_mask"][batch]
            op_labels = data["op"][batch]
            stake_labels = data["stake"][batch]
            masked_op = op_logits.masked_fill(op_mask <= 0, -1e9)
            masked_stake = stake_logits.masked_fill(stake_mask <= 0, -1e9)
            needs = op_labels != OP_WAIT
            ce_op = masked_cross_entropy(op_logits, op_labels, op_mask, label_smoothing)
            if trade_weight > 1.0:
                weights = torch.where(
                    needs,
                    torch.full_like(ce_op, trade_weight),
                    torch.ones_like(ce_op),
                )
                loss_op = (ce_op * weights).sum() / weights.sum()
            else:
                loss_op = ce_op.mean()
            if bool(needs.any()):
                ce_stake = masked_cross_entropy(
                    stake_logits[needs],
                    stake_labels[needs],
                    stake_mask[needs],
                    label_smoothing,
                )
                loss_stake = ce_stake.mean()
            else:
                loss_stake = torch.zeros(())
            loss = loss_op + 0.5 * loss_stake
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                last["loss"] = float(loss.item())
                last["op_acc"] = float((masked_op.argmax(-1) == op_labels).float().mean().item())
                last["stake_acc"] = (
                    float((masked_stake[needs].argmax(-1) == stake_labels[needs]).float().mean().item())
                    if bool(needs.any())
                    else 0.0
                )
    return last


def export_policy(
    actor: PolicyActor,
    critic: CentralCritic,
    path: str,
    meta: dict,
) -> None:
    def rows(tensor: torch.Tensor) -> list:
        return [[round(v, 5) for v in row] for row in tensor.detach().cpu().tolist()]

    def vec(tensor: torch.Tensor) -> list:
        return [round(v, 5) for v in tensor.detach().cpu().tolist()]

    payload = {
        "algorithm": "MAPPO",
        "version": 2,
        "inputDim": OBS_DIM,
        "hidden": actor.fc1.out_features,
        "w1": rows(actor.fc1.weight),
        "b1": vec(actor.fc1.bias),
        "w2": rows(actor.fc2.weight),
        "b2": vec(actor.fc2.bias),
        "wop": rows(actor.op.weight),
        "bop": vec(actor.op.bias),
        "ws": rows(actor.stake.weight),
        "bs": vec(actor.stake.bias),
        "centralCritic": {
            "inputDim": critic.fc1.in_features,
            "hidden": critic.fc1.out_features,
            "outputDim": critic.out.out_features,
            "w1": rows(critic.fc1.weight),
            "b1": vec(critic.fc1.bias),
            "w2": rows(critic.fc2.weight),
            "b2": vec(critic.fc2.bias),
            "wo": rows(critic.out.weight),
            "bo": vec(critic.out.bias),
        },
        "meta": meta,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle)


def split_dates(markets: list[dict]) -> tuple[str, str]:
    first = datetime.datetime.utcfromtimestamp(markets[0]["history"][-1][0]).strftime("%Y-%m-%d")
    last = datetime.datetime.utcfromtimestamp(markets[-1]["history"][-1][0]).strftime("%Y-%m-%d")
    return first, last


def format_summary(summary: dict) -> str:
    return (
        f"med={summary['median']:.2%} mean={summary['mean']:.2%} "
        f"p10={summary['p10']:.2%} p25={summary['p25']:.2%} "
        f"p90={summary['p90']:.2%} cvar5={summary['cvar5']:.2%} "
        f"win={summary['win_rate']:.1%} meanlog={summary['mean_log']:+.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--vec-envs", type=int, default=12)
    parser.add_argument("--seats", type=int, default=2)
    parser.add_argument("--batch-markets", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--entropy-final", type=float, default=0.005)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--anchor-coef", type=float, default=0.1)
    parser.add_argument("--anchor-final", type=float, default=0.02)
    parser.add_argument("--reward-scale", type=float, default=10.0)
    parser.add_argument("--reward-clip", type=float, default=5.0)
    parser.add_argument("--value-clip", type=float, default=20.0)
    parser.add_argument("--downside-coef", type=float, default=0.0)
    parser.add_argument("--drawdown-coef", type=float, default=0.1)
    parser.add_argument("--ruin-penalty", type=float, default=2.0)
    parser.add_argument("--ruin-wealth", type=float, default=0.25)
    parser.add_argument("--half-spread", type=float, default=0.01)
    parser.add_argument("--impact-coef", type=float, default=0.01)
    parser.add_argument("--fee-bps", type=float, default=0.0)
    parser.add_argument("--teacher", choices=["logistic", "isotonic"], default="isotonic")
    parser.add_argument("--isotonic-blend", type=float, default=0.5)
    parser.add_argument("--isotonic-shrink", type=float, default=0.5)
    parser.add_argument("--teacher-edge", type=float, default=0.09)
    parser.add_argument("--teacher-exit-edge", type=float, default=0.02)
    parser.add_argument("--teacher-max-stake", type=float, default=0.3)
    parser.add_argument("--teacher-kelly", type=float, default=0.5)
    parser.add_argument("--bc-epochs", type=int, default=40)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--bc-minibatch", type=int, default=1024)
    parser.add_argument("--bc-label-smoothing", type=float, default=0.05)
    parser.add_argument("--bc-trade-weight", type=float, default=50.0)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with open(args.data) as handle:
        all_markets = json.load(handle)
    all_markets.sort(key=lambda market: market["history"][-1][0])
    total_markets = len(all_markets)
    train_end = int(total_markets * args.train_frac)
    val_end = int(total_markets * (args.train_frac + args.val_frac))
    train_markets = all_markets[:train_end]
    val_markets = all_markets[train_end:val_end]
    test_markets = all_markets[val_end:]
    if args.teacher == "isotonic":
        calibration = fit_isotonic_calibration(
            train_markets, blend=args.isotonic_blend, shrink=args.isotonic_shrink
        )
    else:
        calibration = fit_calibration(train_markets)
    teacher_cfg = {
        "edge": args.teacher_edge,
        "half_spread": args.half_spread,
        "exit_edge": args.teacher_exit_edge,
        "max_stake": args.teacher_max_stake,
        "kelly_fraction": args.teacher_kelly,
    }
    print(
        f"markets={total_markets} train={len(train_markets)} val={len(val_markets)} "
        f"test={len(test_markets)} seats={args.seats} teacher={args.teacher}",
        flush=True,
    )
    for label, part in [("train", train_markets), ("val", val_markets), ("test", test_markets)]:
        first, last = split_dates(part)
        print(f"  {label}: {first} -> {last}", flush=True)

    env_config = PolymarketConfig(
        seats=args.seats,
        batch_markets=args.batch_markets,
        half_spread=args.half_spread,
        impact_coef=args.impact_coef,
        fee_bps=args.fee_bps,
        reward=RewardConfig(
            downside_coef=args.downside_coef,
            drawdown_coef=args.drawdown_coef,
            log_utility=True,
            ruin_penalty=args.ruin_penalty,
            ruin_wealth=args.ruin_wealth,
        ),
    )
    bc_config = PolymarketConfig(
        seats=1,
        batch_markets=1,
        half_spread=args.half_spread,
        impact_coef=args.impact_coef,
        fee_bps=args.fee_bps,
        reward=env_config.reward,
    )

    actor = PolicyActor(OBS_DIM, args.hidden)
    critic = CentralCritic(OBS_DIM * args.seats, args.hidden, args.seats)

    if args.bc_epochs > 0:
        data = build_bc_dataset(train_markets, bc_config, calibration, teacher_cfg)
        started = time.time()
        metrics = train_bc(
            actor,
            data,
            args.bc_epochs,
            args.bc_lr,
            args.bc_minibatch,
            args.seed,
            label_smoothing=args.bc_label_smoothing,
            trade_weight=args.bc_trade_weight,
        )
        print(
            f"bc samples={data['obs'].shape[0]} loss={metrics['loss']:.3f} "
            f"op_acc={metrics['op_acc']:.3f} stake_acc={metrics['stake_acc']:.3f} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    anchor = PolicyActor(OBS_DIM, args.hidden)
    anchor.load_state_dict(actor.state_dict())
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    optimizer = optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    baseline_val = {}
    for name in ["teacher", "no_trade", "hold_yes"]:
        summary, _ = evaluate(
            None,
            val_markets,
            env_config,
            calibration,
            teacher_cfg,
            policy=name,
            episodes=args.eval_episodes,
        )
        baseline_val[name] = summary
    initial_val, _ = evaluate(
        actor,
        val_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="actor",
        episodes=args.eval_episodes,
    )
    print(f"val baselines: teacher {format_summary(baseline_val['teacher'])}", flush=True)
    print(f"               no_trade {format_summary(baseline_val['no_trade'])}", flush=True)
    print(f"               hold_yes {format_summary(baseline_val['hold_yes'])}", flush=True)
    print(f"initial actor val: {format_summary(initial_val)} score={risk_score(initial_val):.4f}", flush=True)

    best_score = risk_score(initial_val)
    best_state = {
        "update": 0,
        "actor": {k: v.detach().clone() for k, v in actor.state_dict().items()},
        "critic": {k: v.detach().clone() for k, v in critic.state_dict().items()},
        "val": initial_val,
    }

    envs = [PolymarketEnv(train_markets, env_config, seed=args.seed * 1009 + i) for i in range(args.vec_envs)]
    reset_counter = 0

    def reset_env(index: int) -> dict:
        nonlocal reset_counter
        reset_counter += 1
        seed = args.seed * 100_000 + reset_counter
        return envs[index].reset(seed=seed)

    states = [reset_env(index) for index in range(args.vec_envs)]
    global_ticks = 0
    episodes = 0
    started = time.time()
    layout = f"seats={args.seats} vec_envs={args.vec_envs} updates={args.updates}"

    for update in range(1, args.updates + 1):
        obs_buf, opm_buf, stm_buf, op_buf, stake_buf, logp_buf, rew_buf, done_buf = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        with torch.no_grad():
            for _ in range(args.steps):
                obs_batch = torch.from_numpy(
                    np.stack(
                        [[agent["vector"] for agent in state["agents"]] for state in states]
                    ).astype(np.float32)
                )
                op_m = torch.from_numpy(
                    np.array(
                        [[agent["opMask"] for agent in state["agents"]] for state in states],
                        dtype=np.float32,
                    )
                )
                st_m = torch.from_numpy(
                    np.array(
                        [[agent["stakeMask"] for agent in state["agents"]] for state in states],
                        dtype=np.float32,
                    )
                )
                flat_n = args.vec_envs * args.seats
                op_logits, stake_logits = actor(obs_batch.reshape(flat_n, OBS_DIM))
                op, stake, flat, logp, _ = sample_factors(
                    op_logits,
                    stake_logits,
                    op_m.reshape(flat_n, OP_COUNT),
                    st_m.reshape(flat_n, STAKE_BUCKETS),
                )
                flat = flat.reshape(args.vec_envs, args.seats)
                next_states = [
                    envs[index].step(flat[index].tolist()) for index in range(args.vec_envs)
                ]
                rewards = torch.tensor(
                    [state["rewards"] for state in next_states], dtype=torch.float32
                )
                dones = [bool(state["done"]) for state in next_states]
                obs_buf.append(obs_batch)
                opm_buf.append(op_m)
                stm_buf.append(st_m)
                op_buf.append(op.reshape(args.vec_envs, args.seats))
                stake_buf.append(stake.reshape(args.vec_envs, args.seats))
                logp_buf.append(logp.reshape(args.vec_envs, args.seats))
                rew_buf.append(rewards)
                done_buf.append(torch.tensor(dones, dtype=torch.bool))
                global_ticks += args.vec_envs
                for index in range(args.vec_envs):
                    if dones[index]:
                        episodes += 1
                        states[index] = reset_env(index)
                    else:
                        states[index] = next_states[index]
            next_obs = torch.from_numpy(
                np.stack(
                    [[agent["vector"] for agent in state["agents"]] for state in states]
                ).astype(np.float32)
            ).reshape(args.vec_envs, OBS_DIM * args.seats)
            next_values = critic(next_obs).reshape(args.vec_envs, args.seats)

        obs_tn = torch.stack(obs_buf)
        op_m_tn = torch.stack(opm_buf)
        st_m_tn = torch.stack(stm_buf)
        op_tn = torch.stack(op_buf)
        stake_tn = torch.stack(stake_buf)
        logp_tn = torch.stack(logp_buf)
        rew_tn = (torch.stack(rew_buf) * args.reward_scale).clamp(
            -args.reward_clip, args.reward_clip
        )
        done_tn = torch.stack(done_buf)
        steps_n = args.steps
        global_dim = OBS_DIM * args.seats
        with torch.no_grad():
            values_tn = critic(obs_tn.reshape(steps_n * args.vec_envs, global_dim)).reshape(
                steps_n, args.vec_envs, args.seats
            )
        adv_tn = torch.zeros_like(rew_tn)
        for index in range(args.vec_envs):
            gae = torch.zeros(args.seats)
            for t in reversed(range(steps_n)):
                if done_tn[t, index]:
                    next_val = torch.zeros(args.seats)
                elif t == steps_n - 1:
                    next_val = next_values[index]
                else:
                    next_val = values_tn[t + 1, index]
                delta = rew_tn[t, index] + args.gamma * next_val - values_tn[t, index]
                gae = delta + args.gamma * args.lam * (0.0 if done_tn[t, index] else 1.0) * gae
                adv_tn[t, index] = gae
        returns_tn = adv_tn + values_tn

        total = steps_n * args.vec_envs * args.seats
        obs_flat = obs_tn.reshape(total, OBS_DIM)
        opm_flat = op_m_tn.reshape(total, OP_COUNT)
        stm_flat = st_m_tn.reshape(total, STAKE_BUCKETS)
        op_flat = op_tn.reshape(total)
        stake_flat = stake_tn.reshape(total)
        old_logp = logp_tn.reshape(total)
        adv = adv_tn.reshape(total)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
        returns = returns_tn.reshape(total)
        global_states = obs_tn.reshape(steps_n * args.vec_envs, global_dim)
        agent_idx = torch.arange(args.seats).repeat(steps_n * args.vec_envs)
        state_idx = torch.arange(steps_n * args.vec_envs).repeat_interleave(args.seats)

        progress = (update - 1) / max(1, args.updates - 1)
        entropy_coef = args.entropy + (args.entropy_final - args.entropy) * progress
        anchor_coef = args.anchor_coef + (args.anchor_final - args.anchor_coef) * progress
        for _ in range(args.epochs):
            indices = torch.randperm(total)
            for start in range(0, total, args.minibatch):
                batch = indices[start : start + args.minibatch]
                op_logits, stake_logits = actor(obs_flat[batch])
                new_logp, entropy = factor_log_probs(
                    op_logits,
                    stake_logits,
                    op_flat[batch],
                    stake_flat[batch],
                    opm_flat[batch],
                    stm_flat[batch],
                )
                ratio = torch.exp(new_logp - old_logp[batch])
                surrogate_1 = ratio * adv_norm[batch]
                surrogate_2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_norm[batch]
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                critic_values_all = critic(global_states[state_idx[batch]])
                b_values = critic_values_all[torch.arange(batch.shape[0]), agent_idx[batch]]
                value_targets = returns[batch].clamp(-args.value_clip, args.value_clip)
                value_loss = F.mse_loss(b_values, value_targets)
                loss = policy_loss + args.value_coef * value_loss - entropy_coef * entropy.mean()
                if anchor_coef > 0:
                    with torch.no_grad():
                        a_op, a_s = anchor(obs_flat[batch])
                    loss = loss + anchor_coef * factor_kl(
                        (a_op, a_s),
                        (op_logits, stake_logits),
                        op_flat[batch],
                        stake_flat[batch],
                        opm_flat[batch],
                        stm_flat[batch],
                    )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                optimizer.step()

        print(
            f"update {update}/{args.updates} {layout} ticks={global_ticks} episodes={episodes} "
            f"policy_loss={policy_loss.item():.3f} value_loss={value_loss.item():.3f} "
            f"entropy={entropy.mean().item():.3f} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        if update % args.eval_every == 0 or update == args.updates:
            actor.eval()
            val_summary, _ = evaluate(
                actor,
                val_markets,
                env_config,
                calibration,
                teacher_cfg,
                policy="actor",
                episodes=args.eval_episodes,
            )
            actor.train()
            score = risk_score(val_summary)
            marker = ""
            if score > best_score:
                best_score = score
                best_state = {
                    "update": update,
                    "actor": {k: v.detach().clone() for k, v in actor.state_dict().items()},
                    "critic": {k: v.detach().clone() for k, v in critic.state_dict().items()},
                    "val": val_summary,
                }
                marker = " *best*"
            print(
                f"  val actor: {format_summary(val_summary)} score={score:.4f}{marker}",
                flush=True,
            )

    actor.load_state_dict(best_state["actor"])
    critic.load_state_dict(best_state["critic"])
    actor.eval()
    val_final, _ = evaluate(
        actor,
        val_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="actor",
        episodes=args.eval_episodes,
    )
    test_actor, _ = evaluate(
        actor,
        test_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="actor",
        episodes=args.eval_episodes,
    )
    test_teacher, _ = evaluate(
        None,
        test_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="teacher",
        episodes=args.eval_episodes,
    )
    test_no_trade, _ = evaluate(
        None,
        test_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="no_trade",
        episodes=args.eval_episodes,
    )
    test_hold_yes, _ = evaluate(
        None,
        test_markets,
        env_config,
        calibration,
        teacher_cfg,
        policy="hold_yes",
        episodes=args.eval_episodes,
    )
    print(f"best checkpoint update={best_state['update']} val={format_summary(val_final)}", flush=True)
    print(f"test actor   : {format_summary(test_actor)}", flush=True)
    print(f"test teacher : {format_summary(test_teacher)}", flush=True)
    print(f"test no_trade: {format_summary(test_no_trade)}", flush=True)
    print(f"test hold_yes: {format_summary(test_hold_yes)}", flush=True)

    first_test, last_test = split_dates(test_markets)
    meta = {
        "updates": best_state["update"],
        "agents": args.seats,
        "featureNames": FEATURE_NAMES,
        "teacherEdge": args.teacher_edge,
        "teacherPolicy": {
            "calibration": args.teacher,
            "isotonicBlend": args.isotonic_blend,
            "isotonicShrink": args.isotonic_shrink,
            "edge": args.teacher_edge,
            "exitEdge": args.teacher_exit_edge,
            "maxStake": args.teacher_max_stake,
            "kelly": args.teacher_kelly,
            "halfSpread": args.half_spread,
        },
        "selectionMetric": "val mean_log terminal wealth (no-trade scores 0)",
        "calibration": calibration.to_dict(),
        "split": {
            "train": [split_dates(train_markets)[0], split_dates(train_markets)[1], len(train_markets)],
            "val": [split_dates(val_markets)[0], split_dates(val_markets)[1], len(val_markets)],
            "test": [first_test, last_test, len(test_markets)],
        },
        "costs": {
            "halfSpread": args.half_spread,
            "impactCoef": args.impact_coef,
            "feeBps": args.fee_bps,
        },
        "reward": {
            "downsideCoef": args.downside_coef,
            "drawdownCoef": args.drawdown_coef,
            "ruinPenalty": args.ruin_penalty,
            "ruinWealth": args.ruin_wealth,
        },
        "val": {"actor": val_final, "teacher": baseline_val["teacher"], "holdYes": baseline_val["hold_yes"]},
        "test": {
            "actor": test_actor,
            "teacher": test_teacher,
            "noTrade": test_no_trade,
            "holdYes": test_hold_yes,
        },
        "args": vars(args),
    }
    export_policy(actor, critic, args.out, meta)
    print(f"saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
