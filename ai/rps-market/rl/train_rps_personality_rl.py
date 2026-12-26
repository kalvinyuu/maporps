"""RL fine-tune the RPS persona/skill actor in the actual arena game.

Loads the BC persona/skill artifact, evaluates each persona x skill in the RPS
env, then runs PPO updates using in-game reward while conditioning on persona
and skill embeddings. Writes a new artifact (does not overwrite BC weights).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from rl_common import (
    BUY_BASE,
    CLOSE_BASE,
    OP_BUY,
    OP_CLOSE,
    OP_SHORT,
    SHORT_BASE,
    STAKE_BUCKETS,
    factor_kl,
    factor_log_probs,
    sample_factors,
)
from train_ppo import EnvClient, summarize_pnls
from train_rps_personality import (
    PERSONAS,
    SKILLS,
    RpsPersonaSkillNet,
)

ROOT = Path(__file__).resolve().parents[1]
BC_ARTIFACT = ROOT / "weights/rps_personality_skills.json"


class PersonaAgent(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, emb: int):
        super().__init__()
        self.net = RpsPersonaSkillNet(obs_dim, hidden, emb)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs, persona, skill):
        h = self.net.encode(obs, persona, skill)
        return (
            self.net.op(h),
            self.net.contract(h),
            self.net.stake(h),
            self.value(h).squeeze(-1),
        )


@torch.no_grad()
def eval_cell(env: EnvClient, agent: PersonaAgent, persona_id: int, skill_id: int, seeds: list[str]) -> dict:
    agent.eval()
    p = torch.tensor([persona_id], dtype=torch.long)
    s = torch.tensor([skill_id], dtype=torch.long)
    pnls = []
    for seed in seeds:
        step = env.reset(seed, SKILLS[skill_id])
        total = 0.0
        while not step["done"]:
            obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
            op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
            tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
            cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
            st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
            is_trade = bool(step["phase"] == 1)
            op_l, c_l, s_l, _ = agent(obs, p, s)
            op = torch.argmax(op_l.masked_fill(op_m <= 0, -1e9), dim=-1).item()
            if is_trade and op == OP_BUY:
                c = torch.argmax(c_l.masked_fill(tr_m <= 0, -1e9), dim=-1).item()
                st = torch.argmax(s_l.masked_fill(st_m <= 0, -1e9), dim=-1).item()
                action = BUY_BASE + c * STAKE_BUCKETS + st
            elif is_trade and op == OP_SHORT:
                c = torch.argmax(c_l.masked_fill(tr_m <= 0, -1e9), dim=-1).item()
                st = torch.argmax(s_l.masked_fill(st_m <= 0, -1e9), dim=-1).item()
                action = SHORT_BASE + c * STAKE_BUCKETS + st
            elif is_trade and op == OP_CLOSE:
                c = torch.argmax(c_l.masked_fill(cl_m <= 0, -1e9), dim=-1).item()
                action = CLOSE_BASE + c
            else:
                action = op
            step = env.step(action)
            total += step["reward"]
        pnls.append(round(total * 100))
    return summarize_pnls(pnls)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-games", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    artifact = json.loads(BC_ARTIFACT.read_text())
    obs_dim = int(artifact["obs_dim"])
    hidden = int(artifact["hidden"])
    emb = int(artifact["emb"])
    agent = PersonaAgent(obs_dim, hidden, emb)
    missing, _ = agent.net.load_state_dict(
        {k: torch.tensor(v) for k, v in artifact["state"].items()},
        strict=False,
    )
    anchor = copy.deepcopy(agent)
    for param in anchor.parameters():
        param.requires_grad_(False)
    anchor.eval()
    env = EnvClient("scripts/arena-env-server.ts")
    eval_env = EnvClient("scripts/arena-env-server.ts")
    seeds = [f"rl-eval-{i}" for i in range(args.eval_games)]

    def eval_all() -> dict:
        out = {}
        for pi, persona in enumerate(PERSONAS):
            for si, skill in enumerate(SKILLS):
                out[f"{persona}:{skill}"] = eval_cell(
                    eval_env, agent, pi, si, seeds
                )
        return out

    started = time.time()
    before = eval_all()
    print("BC eval mean rewards:", {k: v["mean"] for k, v in before.items()}, flush=True)

    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)
    # round-robin persona/skill episode stream
    cells = [(pi, si) for pi in range(len(PERSONAS)) for si in range(len(SKILLS))]
    cell_idx = 0
    step = None
    episode = 0
    for update in range(1, args.updates + 1):
        obs_l, opm, tm, cm, sm, ist = [], [], [], [], [], []
        opl, cl, sl, logp_l, val_l, rew_l, done_l = [], [], [], [], [], [], []
        persona_l, skill_l = [], []
        with torch.no_grad():
            for _ in range(args.steps):
                if step is None or step["done"]:
                    pi, si = cells[cell_idx % len(cells)]
                    cell_idx += 1
                    step = env.reset(f"rl-train-{args.seed}-{episode}", SKILLS[si])
                    episode += 1
                obs = torch.tensor(step["vector"], dtype=torch.float32).unsqueeze(0)
                pi, si = cells[(cell_idx - 1) % len(cells)]
                p = torch.tensor([pi], dtype=torch.long)
                s = torch.tensor([si], dtype=torch.long)
                op_m = torch.tensor(step["opMask"], dtype=torch.float32).unsqueeze(0)
                tr_m = torch.tensor(step["contractTradeMask"], dtype=torch.float32).unsqueeze(0)
                cl_m = torch.tensor(step["contractCloseMask"], dtype=torch.float32).unsqueeze(0)
                st_m = torch.tensor(step["stakeMask"], dtype=torch.float32).unsqueeze(0)
                is_trade = torch.tensor([step["phase"] == 1], dtype=torch.bool)
                op_l, c_l, s_l, value = agent(obs, p, s)
                op, contract, stake, flat, logp, _ = sample_factors(
                    op_l, c_l, s_l, op_m, tr_m, cl_m, st_m, is_trade
                )
                action = int(flat.item())
                next_step = env.step(action)
                obs_l.append(obs.squeeze(0))
                persona_l.append(pi)
                skill_l.append(si)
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
                rew_l.append(float(next_step["reward"]) * 0.1)
                done_l.append(bool(next_step["done"]))
                step = next_step
            next_step_for_value = step
            obs_t_next = torch.tensor(next_step_for_value["vector"], dtype=torch.float32).unsqueeze(0)
            pi_last, si_last = cells[(cell_idx - 1) % len(cells)]
            next_value = float(
                agent(
                    obs_t_next,
                    torch.tensor([pi_last], dtype=torch.long),
                    torch.tensor([si_last], dtype=torch.long),
                )[3].item()
            )
        obs_t = torch.stack(obs_l)
        persona_t = torch.tensor(persona_l, dtype=torch.long)
        skill_t = torch.tensor(skill_l, dtype=torch.long)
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
            delta = float(rewards[t]) + 0.99 * next_val - float(values[t])
            gae = delta + 0.99 * 0.95 * (0.0 if done_l[t] else 1.0) * gae
            advantages[t] = gae
        returns = advantages + values
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        agent.train()
        for _ in range(args.epochs):
            order = torch.randperm(args.steps)
            for start in range(0, args.steps, 64):
                batch = order[start : start + 64]
                op_l, c_l, s_l, b_values = agent(
                    obs_t[batch], persona_t[batch], skill_t[batch]
                )
                new_logp, entropy = factor_log_probs(
                    op_l, c_l, s_l,
                    op_t[batch], contract_t[batch], stake_t[batch],
                    op_mask_t[batch], trade_mask_t[batch], close_mask_t[batch],
                    stake_mask_t[batch], is_trade_t[batch],
                )
                ratio = torch.exp(new_logp - old_logp[batch])
                adv = adv_norm[batch]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(b_values, returns[batch])
                with torch.no_grad():
                    a_op, a_c, a_s, _ = anchor(
                        obs_t[batch], persona_t[batch], skill_t[batch]
                    )
                kl = factor_kl(
                    (a_op, a_c, a_s), (op_l, c_l, s_l),
                    op_t[batch], contract_t[batch], stake_t[batch],
                    op_mask_t[batch], trade_mask_t[batch], close_mask_t[batch],
                    stake_mask_t[batch], is_trade_t[batch],
                )
                loss = policy_loss + 0.5 * value_loss + 0.05 * kl - 0.01 * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
        print(
            f"update {update}/{args.updates} policy_loss={policy_loss.item():.3f} "
            f"value_loss={value_loss.item():.3f} kl={kl.item():.3f} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    after = eval_all()
    env.close()
    eval_env.close()
    print("RL eval mean rewards:", {k: v["mean"] for k, v in after.items()})
    payload = {
        "schema": "rps_personality_skills_rl_v1",
        "config": vars(args),
        "before": before,
        "after": after,
        "obs_dim": obs_dim,
        "hidden": hidden,
        "emb": emb,
        "state": {k: v.detach().cpu().tolist() for k, v in agent.state_dict().items()},
    }
    (ROOT / "weights/rps_personality_skills_rl.json").write_text(json.dumps(payload, indent=2))
    (ROOT / "data/market/panel/rps_personality_rl_results.json").write_text(
        json.dumps({"config": vars(args), "before": before, "after": after}, indent=2)
    )
    print(f"Saved weights/rps_personality_skills_rl.json")


if __name__ == "__main__":
    main()
