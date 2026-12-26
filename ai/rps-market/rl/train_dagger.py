"""Hard-focused DAgger fine-tuning of the factorized heuristic clone.

Rolls out the current policy on hard games, labels every visited state with the
heuristic teacher's action (querying the env's expert label), mixes fresh hard
expert rollouts, and retrains with the factorized BC loss.

Usage:
  python3 ../ai/rps-market/rl/train_dagger.py --rounds 2 --episodes 40 --expert-episodes 20 \
    --epochs 80 --init ../ai/rps-market/weights/policy.json \
    --out ../ai/rps-market/weights/policy_hard.json
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_ppo as tp  # noqa: E402
from rl_common import (  # noqa: E402
    BUY_BASE,
    CLOSE_BASE,
    CONTRACT_COUNT,
    OP_BUY,
    OP_CLOSE,
    OP_COUNT,
    OP_SHORT,
    SHORT_BASE,
    STAKE_BUCKETS,
    FactorActorCritic,
    factors_from_flat,
    load_factor_actor,
)

ROOT = tp.ROOT
BENCHMARK_SEEDS = tp.BENCHMARK_SEEDS


@torch.no_grad()
def policy_flat(actor, step):
    obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
    op_l, c_l, s_l, _ = actor(obs)
    op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
    tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
    cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
    st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
    is_trade = bool(step["phase"] == 1)
    op = torch.argmax(op_l.masked_fill(op_m <= 0, -1e9), dim=-1).item()
    if is_trade and op in (OP_BUY, OP_SHORT):
        c = torch.argmax(c_l.masked_fill(tr_m <= 0, -1e9), dim=-1).item()
        s = torch.argmax(s_l.masked_fill(st_m <= 0, -1e9), dim=-1).item()
        if op == OP_BUY:
            return BUY_BASE + c * STAKE_BUCKETS + s
        return SHORT_BASE + c * STAKE_BUCKETS + s
    if is_trade and op == OP_CLOSE:
        c = torch.argmax(c_l.masked_fill(cl_m <= 0, -1e9), dim=-1).item()
        return CLOSE_BASE + c
    return op


def empty_data():
    return {
        "obs": [],
        "op_mask": [],
        "trade_mask": [],
        "close_mask": [],
        "stake_mask": [],
        "is_trade": [],
        "op": [],
        "contract": [],
        "stake": [],
    }


def record(data, step, action):
    op, contract, stake = factors_from_flat(action)
    op_m, tr_m, cl_m, st_m, is_trade = tp.masks_from_step(step)
    data["obs"].append(step["vector"])
    data["op_mask"].append(op_m)
    data["trade_mask"].append(tr_m)
    data["close_mask"].append(cl_m)
    data["stake_mask"].append(st_m)
    data["is_trade"].append(is_trade)
    data["op"].append(op)
    data["contract"].append(contract)
    data["stake"].append(stake)


def finalize(parts):
    merged = {key: [] for key in parts[0]}
    for part in parts:
        for key in merged:
            merged[key].extend(part[key])
    return {
        "obs": torch.tensor(merged["obs"], dtype=torch.float32),
        "op_mask": torch.stack(merged["op_mask"]),
        "trade_mask": torch.stack(merged["trade_mask"]),
        "close_mask": torch.stack(merged["close_mask"]),
        "stake_mask": torch.stack(merged["stake_mask"]),
        "is_trade": torch.tensor(merged["is_trade"], dtype=torch.bool),
        "op": torch.tensor(merged["op"], dtype=torch.long),
        "contract": torch.tensor(merged["contract"], dtype=torch.long),
        "stake": torch.tensor(merged["stake"], dtype=torch.long),
    }


def collect_dagger(env, actor, episodes, difficulty, prefix):
    data = empty_data()
    actor.eval()
    for index in range(episodes):
        step = env.reset(f"{prefix}-{index}", difficulty)
        while not step["done"]:
            expert = env.call({"cmd": "expert"})["action"]
            record(data, step, expert)
            action = policy_flat(actor, step)
            step = env.step(action)
    return data


def collect_expert(env, episodes, difficulty, prefix):
    data = empty_data()
    for index in range(episodes):
        step = env.reset(f"{prefix}-{index}", difficulty)
        while not step["done"]:
            expert = env.call({"cmd": "expert"})["action"]
            record(data, step, expert)
            step = env.step(expert)
    return data


def train_epochs(net, data, optimizer, epochs, batch_size, lr):
    for epoch in range(epochs):
        permutation = torch.randperm(data["obs"].shape[0])
        total = 0.0
        batches = 0
        for start in range(0, data["obs"].shape[0], batch_size):
            batch = permutation[start : start + batch_size]
            op_l, c_l, s_l, _ = net(data["obs"][batch])
            loss = tp.factor_ce(op_l, c_l, s_l, data, batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            total += float(loss.item())
            batches += 1
        if epoch % 10 == 9 or epoch == 0:
            print(f"    bc epoch {epoch + 1} loss={total / max(1, batches):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--expert-episodes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-seeds", type=int, default=10)
    parser.add_argument("--difficulty", default="hard")
    parser.add_argument("--init", default=os.path.join(ROOT, "weights", "policy.json"))
    parser.add_argument("--out", default=os.path.join(ROOT, "weights", "policy_hard.json"))
    parser.add_argument("--out-final", default="")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(1)
    env = tp.EnvClient()
    eval_env = tp.EnvClient()
    first = env.reset("init", args.difficulty)
    obs_dim = len(first["vector"])
    net = FactorActorCritic(obs_dim, args.hidden)
    loaded = load_factor_actor(net, args.init)
    print(f"DAgger {args.difficulty} obs_dim={obs_dim} init_loaded={loaded}", flush=True)
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    started = time.time()
    stride = max(1, len(BENCHMARK_SEEDS) // args.eval_seeds)
    eval_seeds = [BENCHMARK_SEEDS[i] for i in range(0, len(BENCHMARK_SEEDS), stride)][
        : args.eval_seeds
    ]

    net.eval()
    base_summary = tp.evaluate(eval_env, net, args.difficulty, eval_seeds)
    net.train()
    best_median = base_summary["median"]
    print(f"  baseline {args.difficulty} val={base_summary}", flush=True)
    tp.export_policy(net, obs_dim, args.hidden, args.out)

    for round_index in range(1, args.rounds + 1):
        print(f"round {round_index}/{args.rounds}: collecting hard DAgger data", flush=True)
        parts = [collect_expert(env, args.expert_episodes, args.difficulty, f"expert-r{round_index}")]
        parts.append(collect_dagger(env, net, args.episodes, args.difficulty, f"dagger-r{round_index}"))
        data = finalize(parts)
        print(f"  dataset={data['obs'].shape[0]} steps", flush=True)

        def eval_checkpoint(epoch):
            nonlocal best_median
            net.eval()
            summary = tp.evaluate(eval_env, net, args.difficulty, eval_seeds)
            net.train()
            marker = ""
            if summary["median"] > best_median:
                best_median = summary["median"]
                tp.export_policy(net, obs_dim, args.hidden, args.out)
                marker = " *saved*"
            print(
                f"    round {round_index} epoch {epoch} val_median={summary['median']}c "
                f"mean={summary['mean']}c p10={summary['p10']}c best={best_median}c{marker}",
                flush=True,
            )

        for epoch in range(0, args.epochs, args.eval_every):
            train_epochs(net, data, optimizer, min(args.eval_every, args.epochs - epoch), args.minibatch, args.lr)
            eval_checkpoint(epoch + min(args.eval_every, args.epochs - epoch))
            print(f"  elapsed={time.time() - started:.1f}s", flush=True)
        net.eval()
        summary = tp.evaluate(eval_env, net, args.difficulty, eval_seeds)
        net.train()
        if summary["median"] > best_median:
            best_median = summary["median"]
            tp.export_policy(net, obs_dim, args.hidden, args.out)
        print(f"  round {round_index} end val={summary} best={best_median}c", flush=True)

    if args.out_final:
        tp.export_policy(net, obs_dim, args.hidden, args.out_final)
    env.close()
    eval_env.close()
    print(f"done: best {args.difficulty} val median={best_median}c -> {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
