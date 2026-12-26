"""PPO/BC trainer for the RPS Market single-agent RL environment (factorized actor).

Actor outputs three heads: op (wait/stop/margin/buy/short/close, R/P/S in commit),
contract (62) and stake (8). Loss is summed across active factors.

Usage:
  python3 ../ai/rps-market/rl/train_ppo.py --updates 0 --bc-difficulties all \
    --bc-episodes 40 --bc-epochs 150 --hidden 128 --eval-every 100000 \
    --out ../ai/rps-market/weights/policy.json
"""
import argparse
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    OP_WAIT,
    OP_STOP,
    OP_MARGIN,
    FactorActorCritic,
    export_factor_actor,
    factor_kl,
    factor_log_probs,
    factors_from_flat,
    sample_factors,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_SEEDS = [f"arena-{index}" for index in range(1, 101)]


def summarize_pnls(pnls):
    ordered = sorted(pnls)
    count = len(ordered)

    def quantile(q):
        if count == 1:
            return float(ordered[0])
        position = (count - 1) * q
        low = int(position)
        high = min(low + 1, count - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {
        "games": count,
        "median": round(quantile(0.5)),
        "mean": round(sum(ordered) / count),
        "p10": round(quantile(0.1)),
        "p90": round(quantile(0.9)),
        "positive": sum(1 for value in pnls if value > 0),
    }


class EnvClient:
    def __init__(self, script="scripts/arena-env-server.ts"):
        self.script = script
        self.proc = subprocess.Popen(
            ["bun", script],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def call(self, message):
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.script} exited")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def reset(self, seed, difficulty=None):
        payload = {"cmd": "reset", "seed": seed}
        if difficulty is not None:
            payload["difficulty"] = difficulty
        return self.call(payload)

    def step(self, action):
        return self.call({"cmd": "step", "action": int(action)})

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        self.proc.terminate()


import json  # noqa: E402


def masks_from_step(step):
    return (
        torch.tensor(step["opMask"], dtype=torch.float32),
        torch.tensor(step["contractTradeMask"], dtype=torch.float32),
        torch.tensor(step["contractCloseMask"], dtype=torch.float32),
        torch.tensor(step["stakeMask"], dtype=torch.float32),
        bool(step["phase"] == 1),
    )


def collect_expert(env, episodes, difficulty, seed_prefix="bc"):
    obs_l, opm, tm, cm, sm, ist = [], [], [], [], [], []
    opl, cl, sl = [], [], []
    for index in range(episodes):
        step = env.reset(f"{seed_prefix}-{index}", difficulty)
        while not step["done"]:
            action = env.call({"cmd": "expert"})["action"]
            op, contract, stake = factors_from_flat(action)
            op_mask, trade_mask, close_mask, stake_mask, is_trade = masks_from_step(step)
            obs_l.append(step["vector"])
            opm.append(op_mask)
            tm.append(trade_mask)
            cm.append(close_mask)
            sm.append(stake_mask)
            ist.append(is_trade)
            opl.append(op)
            cl.append(contract)
            sl.append(stake)
            step = env.step(action)
    return {
        "obs": torch.tensor(obs_l, dtype=torch.float32),
        "op_mask": torch.stack(opm),
        "trade_mask": torch.stack(tm),
        "close_mask": torch.stack(cm),
        "stake_mask": torch.stack(sm),
        "is_trade": torch.tensor(ist, dtype=torch.bool),
        "op": torch.tensor(opl, dtype=torch.long),
        "contract": torch.tensor(cl, dtype=torch.long),
        "stake": torch.tensor(sl, dtype=torch.long),
    }


def factor_ce(op_logits, contract_logits, stake_logits, data, idx):
    op_labels = data["op"][idx]
    c_labels = data["contract"][idx]
    s_labels = data["stake"][idx]
    is_trade = data["is_trade"][idx]
    op_m = data["op_mask"][idx]
    tr_m = data["trade_mask"][idx]
    cl_m = data["close_mask"][idx]
    st_m = data["stake_mask"][idx]
    op_loss = nn.functional.cross_entropy(
        op_logits.masked_fill(op_m <= 0, -1e9), op_labels
    )
    needs_c = is_trade & (
        (op_labels == OP_BUY) | (op_labels == OP_SHORT) | (op_labels == OP_CLOSE)
    )
    if needs_c.any():
        c_mask = torch.where((op_labels == OP_CLOSE).unsqueeze(1), cl_m, tr_m)
        c_loss = nn.functional.cross_entropy(
            contract_logits[needs_c].masked_fill(c_mask[needs_c] <= 0, -1e9),
            c_labels[needs_c],
        )
    else:
        c_loss = torch.tensor(0.0)
    needs_s = is_trade & ((op_labels == OP_BUY) | (op_labels == OP_SHORT))
    if needs_s.any():
        s_loss = nn.functional.cross_entropy(
            stake_logits[needs_s].masked_fill(st_m[needs_s] <= 0, -1e9),
            s_labels[needs_s],
        )
    else:
        s_loss = torch.tensor(0.0)
    return op_loss + c_loss + s_loss


def train_bc(net, data, epochs, lr, batch_size=128, eval_every=0, eval_fn=None):
    optimizer = optim.Adam(net.parameters(), lr=lr)
    count = data["obs"].shape[0]
    for epoch in range(epochs):
        permutation = torch.randperm(count)
        total_loss = 0.0
        batches = 0
        for start in range(0, count, batch_size):
            batch = permutation[start : start + batch_size]
            op_l, c_l, s_l, _ = net(data["obs"][batch])
            loss = factor_ce(op_l, c_l, s_l, data, batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        if epoch == epochs - 1 or epoch % 10 == 9 or epoch == 0:
            print(
                f"  bc epoch {epoch + 1}/{epochs} loss={total_loss / max(1, batches):.4f}",
                flush=True,
            )
        if eval_fn and eval_every > 0 and (epoch + 1) % eval_every == 0:
            eval_fn(epoch + 1)


@torch.no_grad()
def evaluate(env, net, difficulty, seeds):
    pnls = []
    for seed in seeds:
        step = env.reset(seed, difficulty)
        total_reward = 0.0
        while not step["done"]:
            obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
            op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
            tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
            cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
            st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
            is_trade = bool(step["phase"] == 1)
            op_l, c_l, s_l, _ = net(obs)
            op = torch.argmax(op_l.masked_fill(op_m <= 0, -1e9), dim=-1).item()
            if is_trade and op in (OP_BUY, OP_SHORT):
                c = torch.argmax(c_l.masked_fill(tr_m <= 0, -1e9), dim=-1).item()
                s = torch.argmax(s_l.masked_fill(st_m <= 0, -1e9), dim=-1).item()
                if op == OP_BUY:
                    action = BUY_BASE + c * STAKE_BUCKETS + s
                else:
                    action = SHORT_BASE + c * STAKE_BUCKETS + s
            elif is_trade and op == OP_CLOSE:
                c = torch.argmax(c_l.masked_fill(cl_m <= 0, -1e9), dim=-1).item()
                action = CLOSE_BASE + c
            else:
                action = op
            step = env.step(action)
            total_reward += step["reward"]
        pnls.append(round(total_reward * 100))
    return summarize_pnls(pnls)


def export_policy(net, obs_dim, hidden, path):
    return export_factor_actor(net, path, obs_dim, hidden)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", default="easy")
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--anchor-coef", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--bc-episodes", type=int, default=80)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--bc-coef", type=float, default=0.25)
    parser.add_argument(
        "--bc-difficulties",
        default="",
        help='Comma list or "all" for heuristic expert data (default: same as --difficulty)',
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=os.path.join(ROOT, "weights", "policy.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = EnvClient()
    eval_env = EnvClient()
    first = env.reset("init", args.difficulty)
    obs_dim = len(first["vector"])
    net = FactorActorCritic(obs_dim, args.hidden)
    print(f"obs_dim={obs_dim} factorized op={OP_COUNT} contract={CONTRACT_COUNT} stake={STAKE_BUCKETS} difficulty={args.difficulty}", flush=True)

    best_eval = None
    bc_data = None
    if args.bc_episodes > 0:
        bc_difficulties = (
            ["easy", "medium", "hard"]
            if args.bc_difficulties == "all"
            else (
                [part.strip() for part in args.bc_difficulties.split(",") if part.strip()]
                if args.bc_difficulties
                else [args.difficulty]
            )
        )
        print(f"collecting {args.bc_episodes} expert episodes per difficulty: {bc_difficulties}", flush=True)
        parts = []
        for bc_difficulty in bc_difficulties:
            part = collect_expert(env, args.bc_episodes, bc_difficulty, seed_prefix=f"bc-{bc_difficulty}")
            parts.append(part)
            print(f"  {bc_difficulty}: {part['obs'].shape[0]} steps", flush=True)
        bc_data = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
        print(f"  dataset steps={bc_data['obs'].shape[0]} total", flush=True)

        def bc_eval(epoch):
            nonlocal best_eval
            net.eval()
            summary = evaluate(eval_env, net, args.difficulty, BENCHMARK_SEEDS[: args.eval_games])
            net.train()
            marker = ""
            if best_eval is None or summary["median"] > best_eval:
                best_eval = summary["median"]
                export_policy(net, obs_dim, args.hidden, args.out)
                marker = " *saved*"
            print(
                f"  bc eval epoch={epoch} median={summary['median']}c mean={summary['mean']}c "
                f"p10={summary['p10']}c p90={summary['p90']}c positive={summary['positive']}/{summary['games']} best={best_eval}c{marker}",
                flush=True,
            )

        train_bc(net, bc_data, args.bc_epochs, args.bc_lr, eval_every=args.eval_every, eval_fn=bc_eval)
        net.eval()
        bc_summary = evaluate(eval_env, net, args.difficulty, BENCHMARK_SEEDS[: args.eval_games])
        net.train()
        if best_eval is None or bc_summary["median"] > best_eval:
            best_eval = bc_summary["median"]
            export_policy(net, obs_dim, args.hidden, args.out)
        print(
            f"  bc final {args.difficulty} median={bc_summary['median']}c mean={bc_summary['mean']}c "
            f"p10={bc_summary['p10']}c p90={bc_summary['p90']}c positive={bc_summary['positive']}/{bc_summary['games']} best_median={best_eval}c",
            flush=True,
        )

    anchor = FactorActorCritic(obs_dim, args.hidden)
    anchor.load_state_dict(net.state_dict())
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    started = time.time()
    step = env.reset(f"train-{args.seed}-init", args.difficulty)
    episode = 0
    global_steps = 0

    for update in range(1, args.updates + 1):
        obs_l, opm, tm, cm, sm, ist = [], [], [], [], [], []
        opl, cl, sl, logp_l, val_l, rew_l, done_l = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(args.steps):
                obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
                op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
                tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
                cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
                st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
                is_trade = torch.tensor([step["phase"] == 1], dtype=torch.bool)
                op_l, c_l, s_l, value = net(obs)
                op, contract, stake, flat, logp, _ = sample_factors(
                    op_l, c_l, s_l, op_m, tr_m, cl_m, st_m, is_trade
                )
                action = int(flat.item())
                next_step = env.step(action)
                obs_l.append(obs.squeeze(0))
                opm.append(op_m.squeeze(0))
                tm.append(tr_m.squeeze(0))
                cm.append(cl_m.squeeze(0))
                sm.append(st_m.squeeze(0))
                ist.append(bool(step["phase"] == 1))
                opl.append(int(op.item()))
                cl.append(int(contract.item()))
                sl.append(int(stake.item()))
                logp_l.append(float(logp.item()))
                val_l.append(float(value.item()))
                rew_l.append(next_step["reward"] * args.reward_scale)
                done_l.append(bool(next_step["done"]))
                global_steps += 1
                step = next_step
                if step["done"]:
                    episode += 1
                    step = env.reset(f"train-{args.seed}-{episode}", args.difficulty)
            next_obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
            next_value = float(net(next_obs)[3].item())

        obs_t = torch.stack(obs_l)
        op_mask_t = torch.stack(opm)
        trade_mask_t = torch.stack(tm)
        close_mask_t = torch.stack(cm)
        stake_mask_t = torch.stack(sm)
        is_trade_t = torch.tensor(ist, dtype=torch.bool)
        op_t = torch.tensor(opl, dtype=torch.long)
        contract_t = torch.tensor(cl, dtype=torch.long)
        stake_t = torch.tensor(sl, dtype=torch.long)
        old_logp = torch.tensor(logp_l, dtype=torch.float32)
        values = torch.tensor(val_l, dtype=torch.float32)
        rewards = torch.tensor(rew_l, dtype=torch.float32)
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(args.steps)):
            if done_l[t]:
                next_val = 0.0
            elif t == args.steps - 1:
                next_val = next_value
            else:
                next_val = float(values[t + 1])
            delta = float(rewards[t]) + args.gamma * next_val - float(values[t])
            gae = delta + args.gamma * args.lam * (0.0 if done_l[t] else 1.0) * gae
            advantages[t] = gae
        returns = advantages + values
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        net.train()
        for _ in range(args.epochs):
            indices = torch.randperm(args.steps)
            for start in range(0, args.steps, args.minibatch):
                batch = indices[start : start + args.minibatch]
                op_l, c_l, s_l, b_values = net(obs_t[batch])
                new_logp, entropy = factor_log_probs(
                    op_l,
                    c_l,
                    s_l,
                    op_t[batch],
                    contract_t[batch],
                    stake_t[batch],
                    op_mask_t[batch],
                    trade_mask_t[batch],
                    close_mask_t[batch],
                    stake_mask_t[batch],
                    is_trade_t[batch],
                )
                ratio = torch.exp(new_logp - old_logp[batch])
                adv = adv_norm[batch]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(b_values, returns[batch])
                loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy.mean()
                if args.anchor_coef > 0:
                    with torch.no_grad():
                        a_op, a_c, a_s, _ = anchor(obs_t[batch])
                    loss = loss + args.anchor_coef * factor_kl(
                        (a_op, a_c, a_s),
                        (op_l, c_l, s_l),
                        op_t[batch],
                        contract_t[batch],
                        stake_t[batch],
                        op_mask_t[batch],
                        trade_mask_t[batch],
                        close_mask_t[batch],
                        stake_mask_t[batch],
                        is_trade_t[batch],
                    )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

        print(
            f"update {update}/{args.updates} steps={global_steps} episodes={episode} "
            f"policy_loss={policy_loss.item():.3f} value_loss={value_loss.item():.3f} "
            f"entropy={entropy.mean().item():.3f} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        if update % args.eval_every == 0 or update == args.updates:
            net.eval()
            summary = evaluate(eval_env, net, args.difficulty, BENCHMARK_SEEDS[: args.eval_games])
            net.train()
            marker = ""
            if best_eval is None or summary["median"] > best_eval:
                best_eval = summary["median"]
                export_policy(net, obs_dim, args.hidden, args.out)
                marker = " *saved*"
            print(
                f"  eval {args.difficulty} median={summary['median']}c mean={summary['mean']}c "
                f"p10={summary['p10']}c p90={summary['p90']}c positive={summary['positive']}/{summary['games']} best_median={best_eval}c{marker}",
                flush=True,
            )

    env.close()
    eval_env.close()
    print(f"best median={best_eval}c saved to {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
