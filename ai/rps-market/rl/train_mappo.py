"""MAPPO trainer for the 5-seat RPS market arena (factorized shared actor).

Seats: leading `--learners` seats share the factorized actor; next `--teachers`
run the in-game heuristic teacher; remaining seats are scripted bots by
difficulty. Centralised critic sees the concatenated learner observations.
Runs `--vec-envs` parallel env servers with threaded stepping.

Usage:
  python3 ../ai/rps-market/rl/train_mappo.py --updates 30 --steps 128 --vec-envs 8 \
    --difficulties medium,hard,easy,medium,hard --learners 2 --teachers 1 \
    --eval-games 10 --anchor-coef 0.3 --ruin-penalty 2
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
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
    FactorActor,
    factor_kl,
    factor_log_probs,
    load_factor_actor,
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
    def __init__(self, script):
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

    def reset(self, seed, options=None, difficulty=None):
        payload = {"cmd": "reset", "seed": seed}
        if options:
            payload.update(options)
        if difficulty is not None:
            payload["difficulty"] = difficulty
        return self.call(payload)

    def step(self, actions):
        payload = {"cmd": "step"}
        if isinstance(actions, (list, tuple)):
            payload["actions"] = [int(a) for a in actions]
        else:
            payload["action"] = int(actions)
        return self.call(payload)

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        self.proc.terminate()


class CentralCritic(nn.Module):
    def __init__(self, global_dim, hidden, num_agents):
        super().__init__()
        self.fc1 = nn.Linear(global_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, num_agents)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.out(h)


@torch.no_grad()
def single_env_action(actor, step):
    obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
    op_l, c_l, s_l = actor(obs)
    op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
    tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
    cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
    st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
    is_trade = bool(step["phase"] == 1)
    op = torch.argmax(op_l.masked_fill(op_m <= 0, -1e9), dim=-1).item()
    if is_trade and op in (OP_BUY, OP_SHORT):
        contract = torch.argmax(c_l.masked_fill(tr_m <= 0, -1e9), dim=-1).item()
        stake = torch.argmax(s_l.masked_fill(st_m <= 0, -1e9), dim=-1).item()
        if op == OP_BUY:
            return BUY_BASE + contract * STAKE_BUCKETS + stake
        return SHORT_BASE + contract * STAKE_BUCKETS + stake
    if is_trade and op == OP_CLOSE:
        contract = torch.argmax(c_l.masked_fill(cl_m <= 0, -1e9), dim=-1).item()
        return CLOSE_BASE + contract
    return op


@torch.no_grad()
def evaluate_single(single_env, actor, difficulty, seeds):
    pnls = []
    for seed in seeds:
        step = single_env.reset(seed, difficulty=difficulty)
        total_reward = 0.0
        while not step["done"]:
            step = single_env.step(single_env_action(actor, step))
            total_reward += step["reward"]
        pnls.append(round(total_reward * 100))
    return summarize_pnls(pnls)


@torch.no_grad()
def evaluate_multi(single_env, actor, difficulties, games):
    stride = max(1, len(BENCHMARK_SEEDS) // games)
    seeds = [BENCHMARK_SEEDS[i] for i in range(0, len(BENCHMARK_SEEDS), stride)][:games]
    results = {}
    for difficulty in difficulties:
        results[difficulty] = evaluate_single(single_env, actor, difficulty, seeds)
    risk_scores = [
        summary["median"] + 0.5 * summary["p10"] for summary in results.values()
    ]
    return results, (min(risk_scores), sum(risk_scores) / len(risk_scores))


def export_mappo(
    actor, critic, obs_dim, hidden, update, best_median, eval_summary, agent_count, path
):
    def rows(tensor):
        return [[round(v, 5) for v in row] for row in tensor.detach().cpu().tolist()]

    def vec(tensor):
        return [round(v, 5) for v in tensor.detach().cpu().tolist()]

    payload = {
        "algorithm": "MAPPO",
        "version": 2,
        "inputDim": obs_dim,
        "hidden": hidden,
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
        "centralCritic": {
            "inputDim": obs_dim * agent_count,
            "hidden": hidden,
            "outputDim": agent_count,
            "w1": rows(critic.fc1.weight),
            "b1": vec(critic.fc1.bias),
            "w2": rows(critic.fc2.weight),
            "b2": vec(critic.fc2.bias),
            "wo": rows(critic.out.weight),
            "bo": vec(critic.out.bias),
        },
        "meta": {
            "updates": update,
            "bestSingleEnvMedianCents": best_median,
            "agents": agent_count,
            "rounds": 10,
            "evalGames": 100,
            "eval": eval_summary,
        },
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle)
    return payload


def format_eval(results):
    return " ".join(
        f"{difficulty}:median={summary['median']}c,mean={summary['mean']}c,"
        f"p10={summary['p10']}c,p90={summary['p90']}c,pos={summary['positive']}/{summary['games']}"
        for difficulty, summary in results.items()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--anchor-coef", type=float, default=0.3)
    parser.add_argument("--ruin-penalty", type=float, default=2.0)
    parser.add_argument("--downside-coef", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--learners", type=int, default=2)
    parser.add_argument("--teachers", type=int, default=1)
    parser.add_argument("--vec-envs", type=int, default=4)
    parser.add_argument(
        "--difficulties",
        default="easy,medium,hard",
        help="Training difficulty mix (e.g. easy,medium,hard or medium,hard)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--init-policy", default=os.path.join(ROOT, "weights", "policy.json"))
    parser.add_argument("--out", default=os.path.join(ROOT, "weights", "mappo_policy.json"))
    parser.add_argument("--out-final", default="")
    args = parser.parse_args()

    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_difficulties = [part.strip() for part in args.difficulties.split(",") if part.strip()]
    eval_difficulties = ["easy", "medium", "hard"]
    vec_n = max(1, args.vec_envs)
    mapo_envs = [EnvClient("scripts/mapo-env-server.ts") for _ in range(vec_n)]
    executor = ThreadPoolExecutor(max_workers=vec_n)
    single_env = EnvClient("scripts/arena-env-server.ts")
    first = mapo_envs[0].reset(
        "init",
        {
            "difficulty": train_difficulties[0],
            "learners": args.learners,
            "teachers": args.teachers,
        },
    )
    agent_count = len(first["agents"])
    obs_dim = len(first["agents"][0]["vector"])
    global_dim = obs_dim * agent_count
    actor = FactorActor(obs_dim, args.hidden)
    anchor = FactorActor(obs_dim, args.hidden)
    critic = CentralCritic(global_dim, args.hidden, agent_count)
    loaded = load_factor_actor(actor, args.init_policy)
    anchor.load_state_dict(actor.state_dict())
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    print(
        f"MAPPO factorized obs_dim={obs_dim} global_dim={global_dim} learners={agent_count} "
        f"teachers={args.teachers} vec_envs={vec_n} train={train_difficulties} warm_start={loaded}",
        flush=True,
    )
    optimizer = optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    initial_eval, best_score = evaluate_multi(single_env, actor, eval_difficulties, args.eval_games)
    initial_medians = {d: s["median"] for d, s in initial_eval.items()}
    best_median = best_score[0]
    export_mappo(
        actor, critic, obs_dim, args.hidden, 0, best_median, initial_eval, agent_count, args.out
    )
    print(
        f"initial eval ({args.eval_games} games each): {format_eval(initial_eval)} worst={best_median}c",
        flush=True,
    )

    global_ticks = 0
    episodes = 0
    env_counts = [0] * vec_n

    def reset_env(index):
        count = env_counts[index]
        env_counts[index] = count + 1
        difficulty = train_difficulties[count % len(train_difficulties)]
        return mapo_envs[index].reset(
            f"mapo-train-{args.seed}-{index}-{count}",
            {"difficulty": difficulty, "learners": args.learners, "teachers": args.teachers},
        )

    states = [reset_env(index) for index in range(vec_n)]
    started = time.time()

    for update in range(1, args.updates + 1):
        obs_buf, opm_buf, tr_buf, cl_buf, st_buf, it_buf = [], [], [], [], [], []
        op_buf, c_buf, s_buf, logp_buf, rew_buf, done_buf = [], [], [], [], [], []
        episode_returns = torch.zeros(vec_n, agent_count)
        with torch.no_grad():
            for _ in range(args.steps):
                obs_batch = torch.tensor(
                    [[agent["vector"] for agent in state["agents"]] for state in states],
                    dtype=torch.float32,
                )  # [N,A,D]
                op_m = torch.tensor(
                    [[agent["opMask"] for agent in state["agents"]] for state in states],
                    dtype=torch.float32,
                )
                tr_m = torch.tensor(
                    [[agent["contractTradeMask"] for agent in state["agents"]] for state in states],
                    dtype=torch.float32,
                )
                cl_m = torch.tensor(
                    [[agent["contractCloseMask"] for agent in state["agents"]] for state in states],
                    dtype=torch.float32,
                )
                st_m = torch.tensor(
                    [[agent["stakeMask"] for agent in state["agents"]] for state in states],
                    dtype=torch.float32,
                )
                is_trade = torch.tensor(
                    [[state["phase"] == 1 for _ in state["agents"]] for state in states],
                    dtype=torch.bool,
                )
                flat_N = vec_n * agent_count
                op_l, c_l, s_l = actor(obs_batch.reshape(flat_N, obs_dim))
                op, contract, stake, flat, logp, _ = sample_factors(
                    op_l,
                    c_l,
                    s_l,
                    op_m.reshape(flat_N, OP_COUNT),
                    tr_m.reshape(flat_N, CONTRACT_COUNT),
                    cl_m.reshape(flat_N, CONTRACT_COUNT),
                    st_m.reshape(flat_N, STAKE_BUCKETS),
                    is_trade.reshape(flat_N),
                )
                flat = flat.reshape(vec_n, agent_count)
                op = op.reshape(vec_n, agent_count)
                contract = contract.reshape(vec_n, agent_count)
                stake = stake.reshape(vec_n, agent_count)
                logp = logp.reshape(vec_n, agent_count)

                def step_one(index):
                    return mapo_envs[index].step(flat[index].tolist())

                next_states = list(executor.map(step_one, range(vec_n)))
                rewards = torch.tensor(
                    [state["rewards"] for state in next_states], dtype=torch.float32
                )
                episode_returns += rewards
                dones = [bool(state["done"]) for state in next_states]
                for index in range(vec_n):
                    if dones[index]:
                        ep = episode_returns[index]
                        downside = torch.clamp(-ep, min=0.0)
                        rewards[index] = rewards[index] - args.downside_coef * downside
                        busted = ep <= -199.0
                        rewards[index] = rewards[index] - busted.float() * args.ruin_penalty
                obs_buf.append(obs_batch)
                opm_buf.append(op_m)
                tr_buf.append(tr_m)
                cl_buf.append(cl_m)
                st_buf.append(st_m)
                it_buf.append(is_trade)
                op_buf.append(op)
                c_buf.append(contract)
                s_buf.append(stake)
                logp_buf.append(logp)
                rew_buf.append(rewards)
                done_buf.append(torch.tensor(dones, dtype=torch.bool))
                global_ticks += vec_n
                for index in range(vec_n):
                    if dones[index]:
                        episodes += 1
                        episode_returns[index] = 0
                        states[index] = reset_env(index)
                    else:
                        states[index] = next_states[index]
            next_obs = torch.tensor(
                [[agent["vector"] for agent in state["agents"]] for state in states],
                dtype=torch.float32,
            ).reshape(vec_n, global_dim)
            next_values = critic(next_obs).reshape(vec_n, agent_count)

        obs_tn = torch.stack(obs_buf)  # [T,N,A,D]
        op_m_tn = torch.stack(opm_buf)
        tr_tn = torch.stack(tr_buf)
        cl_tn = torch.stack(cl_buf)
        st_tn = torch.stack(st_buf)
        it_tn = torch.stack(it_buf)
        op_tn = torch.stack(op_buf)
        c_tn = torch.stack(c_buf)
        s_tn = torch.stack(s_buf)
        logp_tn = torch.stack(logp_buf)
        rew_tn = torch.stack(rew_buf) * args.reward_scale
        done_tn = torch.stack(done_buf)
        with torch.no_grad():
            values_tn = critic(
                obs_tn.reshape(args.steps * vec_n, global_dim)
            ).reshape(args.steps, vec_n, agent_count)
        adv_tn = torch.zeros_like(rew_tn)
        for index in range(vec_n):
            gae = torch.zeros(agent_count)
            for t in reversed(range(args.steps)):
                if done_tn[t, index]:
                    next_val = torch.zeros(agent_count)
                elif t == args.steps - 1:
                    next_val = next_values[index]
                else:
                    next_val = values_tn[t + 1, index]
                delta = rew_tn[t, index] + args.gamma * next_val - values_tn[t, index]
                gae = delta + args.gamma * args.lam * (0.0 if done_tn[t, index] else 1.0) * gae
                adv_tn[t, index] = gae
        returns_tn = adv_tn + values_tn
        total = args.steps * vec_n * agent_count
        obs_flat = obs_tn.reshape(total, obs_dim)
        opm_flat = op_m_tn.reshape(total, OP_COUNT)
        tr_flat = tr_tn.reshape(total, CONTRACT_COUNT)
        cl_flat = cl_tn.reshape(total, CONTRACT_COUNT)
        st_flat = st_tn.reshape(total, STAKE_BUCKETS)
        it_flat = it_tn.reshape(total)
        op_flat = op_tn.reshape(total)
        c_flat = c_tn.reshape(total)
        s_flat = s_tn.reshape(total)
        old_logp = logp_tn.reshape(total)
        adv = adv_tn.reshape(total)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
        returns = returns_tn.reshape(total)
        global_states = obs_tn.reshape(args.steps * vec_n, global_dim)
        agent_idx = torch.arange(agent_count).repeat(args.steps * vec_n)
        state_idx = torch.arange(args.steps * vec_n).repeat_interleave(agent_count)

        for _ in range(args.epochs):
            indices = torch.randperm(total)
            for start in range(0, total, args.minibatch):
                batch = indices[start : start + args.minibatch]
                op_l, c_l, s_l = actor(obs_flat[batch])
                new_logp, entropy = factor_log_probs(
                    op_l,
                    c_l,
                    s_l,
                    op_flat[batch],
                    c_flat[batch],
                    s_flat[batch],
                    opm_flat[batch],
                    tr_flat[batch],
                    cl_flat[batch],
                    st_flat[batch],
                    it_flat[batch],
                )
                ratio = torch.exp(new_logp - old_logp[batch])
                surr1 = ratio * adv_norm[batch]
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_norm[batch]
                policy_loss = -torch.min(surr1, surr2).mean()
                critic_values_all = critic(global_states[state_idx[batch]])
                b_values = critic_values_all[torch.arange(batch.shape[0]), agent_idx[batch]]
                value_loss = nn.functional.mse_loss(b_values, returns[batch])
                loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy.mean()
                if args.anchor_coef > 0:
                    with torch.no_grad():
                        a_op, a_c, a_s = anchor(obs_flat[batch])
                    loss = loss + args.anchor_coef * factor_kl(
                        (a_op, a_c, a_s),
                        (op_l, c_l, s_l),
                        op_flat[batch],
                        c_flat[batch],
                        s_flat[batch],
                        opm_flat[batch],
                        tr_flat[batch],
                        cl_flat[batch],
                        st_flat[batch],
                        it_flat[batch],
                    )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), 0.5
                )
                optimizer.step()

        print(
            f"update {update}/{args.updates} ticks={global_ticks} episodes={episodes} "
            f"policy_loss={policy_loss.item():.3f} value_loss={value_loss.item():.3f} "
            f"entropy={entropy.mean().item():.3f} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        if update % args.eval_every == 0 or update == args.updates:
            actor.eval()
            eval_results, score = evaluate_multi(
                single_env, actor, eval_difficulties, args.eval_games
            )
            actor.train()
            marker = ""
            if score > best_score:
                best_score = score
                best_median = score[0]
                export_mappo(
                    actor,
                    critic,
                    obs_dim,
                    args.hidden,
                    update,
                    best_median,
                    eval_results,
                    agent_count,
                    args.out,
                )
                marker = " *saved*"
            print(
                f"  eval ({args.eval_games} games): {format_eval(eval_results)} "
                f"worst={score[0]}c best={best_median}c{marker}",
                flush=True,
            )

    actor.eval()
    final_eval, final_score = evaluate_multi(single_env, actor, eval_difficulties, args.eval_games)
    if final_score > best_score:
        best_score = final_score
        best_median = final_score[0]
        export_mappo(
            actor,
            critic,
            obs_dim,
            args.hidden,
            args.updates,
            best_median,
            final_eval,
            agent_count,
            args.out,
        )
    if args.out_final:
        export_mappo(
            actor,
            critic,
            obs_dim,
            args.hidden,
            args.updates,
            final_score[0],
            final_eval,
            agent_count,
            args.out_final,
        )
    for env in mapo_envs:
        env.close()
    executor.shutdown()
    single_env.close()
    print(
        f"done: initial={initial_medians} best_worst={best_median}c final={format_eval(final_eval)} saved={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
