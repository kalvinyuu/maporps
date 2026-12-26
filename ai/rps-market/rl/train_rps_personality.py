"""Train an RPS persona + skill conditioned actor on arena trajectories.

Personas: conservative / balanced / aggressive (expert policy with stake
bucketing transformed). Skills: easy / medium / hard difficulty.
Exports embeddings + conditioned actor to weights/rps_personality_skills.json.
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
    OP_BUY,
    OP_SHORT,
    SHORT_BASE,
    STAKE_BUCKETS,
    factors_from_flat,
)
from train_ppo import EnvClient, factor_ce, masks_from_step

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = ["conservative", "balanced", "aggressive"]
SKILLS = ["easy", "medium", "hard"]


def remap_action(action: int, persona: str, stake_mask: list[float] | None = None) -> int:
    op, contract, stake = factors_from_flat(action)
    if op in (OP_BUY, OP_SHORT):
        if stake_mask is not None:
            allowed = [i for i, value in enumerate(stake_mask) if value > 0]
            if allowed:
                stake = min(allowed) if persona == "conservative" else (
                    max(allowed) if persona == "aggressive" else stake
                )
        else:
            if persona == "conservative":
                stake = min(stake, 2)
            elif persona == "aggressive":
                stake = max(stake, 5)
        base = BUY_BASE if op == OP_BUY else SHORT_BASE
        return base + contract * STAKE_BUCKETS + stake
    return action


def collect_persona_data(episodes_per_cell: int) -> dict:
    env = EnvClient("scripts/arena-env-server.ts")
    obs, persona_id, skill_id = [], [], []
    opm, tm, cm, sm, ist, opl, cl, sl = [], [], [], [], [], [], [], []
    try:
        for pi, persona in enumerate(PERSONAS):
            for si, skill in enumerate(SKILLS):
                for ep in range(episodes_per_cell):
                    step = env.reset(f"rps-{persona}-{skill}-{ep}", skill)
                    while not step["done"]:
                        action = remap_action(
                            int(env.call({"cmd": "expert"})["action"]),
                            persona,
                            step.get("stakeMask"),
                        )
                        op, contract, stake = factors_from_flat(action)
                        op_mask, trade_mask, close_mask, stake_mask, is_trade = masks_from_step(step)
                        obs.append(step["vector"])
                        persona_id.append(pi)
                        skill_id.append(si)
                        opm.append(op_mask)
                        tm.append(trade_mask)
                        cm.append(close_mask)
                        sm.append(stake_mask)
                        ist.append(is_trade)
                        opl.append(op)
                        cl.append(contract)
                        sl.append(stake)
                        step = env.step(action)
    finally:
        env.close()
    return {
        "obs": torch.tensor(obs, dtype=torch.float32),
        "persona": torch.tensor(persona_id, dtype=torch.long),
        "skill": torch.tensor(skill_id, dtype=torch.long),
        "op_mask": torch.stack(opm),
        "trade_mask": torch.stack(tm),
        "close_mask": torch.stack(cm),
        "stake_mask": torch.stack(sm),
        "is_trade": torch.tensor(ist, dtype=torch.bool),
        "op": torch.tensor(opl, dtype=torch.long),
        "contract": torch.tensor(cl, dtype=torch.long),
        "stake": torch.tensor(sl, dtype=torch.long),
    }


class RpsPersonaSkillNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64, emb: int = 16):
        super().__init__()
        self.input_proj = nn.Linear(obs_dim, hidden)
        self.trunk1 = nn.Linear(hidden, hidden)
        self.trunk2 = nn.Linear(hidden, hidden)
        self.persona_emb = nn.Embedding(len(PERSONAS), emb)
        self.skill_emb = nn.Embedding(len(SKILLS), emb)
        self.joint = nn.Linear(hidden + 2 * emb, hidden)
        self.op = nn.Linear(hidden, 6)
        self.contract = nn.Linear(hidden, 62)
        self.stake = nn.Linear(hidden, 8)

    def encode(self, x, persona, skill):
        h = torch.tanh(self.input_proj(x))
        h = torch.tanh(self.trunk1(h))
        h = torch.tanh(self.trunk2(h))
        p = self.persona_emb(persona)
        s = self.skill_emb(skill)
        return torch.tanh(self.joint(torch.cat([h, p, s], dim=-1)))

    def forward(self, x, persona, skill):
        h = self.encode(x, persona, skill)
        return self.op(h), self.contract(h), self.stake(h)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-per-cell", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--emb", type=int, default=16)
    args = parser.parse_args()
    started = time.time()
    print(
        f"collecting RPS persona/skill data: {len(PERSONAS)}x{len(SKILLS)}x{args.episodes_per_cell} episodes..."
    )
    data = collect_persona_data(args.episodes_per_cell)
    n = data["obs"].shape[0]
    print(f"steps={n} elapsed={time.time() - started:.1f}s")
    perm = torch.randperm(n)
    split = int(n * 0.85)
    train_idx, val_idx = perm[:split], perm[split:]

    torch.manual_seed(0)
    net = RpsPersonaSkillNet(int(data["obs"].shape[1]), args.hidden, args.emb)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best_loss = 1e9
    best_state = copy.deepcopy(net.state_dict())
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = train_idx[torch.randperm(len(train_idx))]
        for start in range(0, len(order), 256):
            idx = order[start : start + 256]
            op_l, c_l, s_l = net(
                data["obs"][idx], data["persona"][idx], data["skill"][idx]
            )
            loss = factor_ce(op_l, c_l, s_l, data, idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
        if epoch % 10 == 0 or epoch in (1, args.epochs):
            net.eval()
            with torch.no_grad():
                op_l, c_l, s_l = net(
                    data["obs"][val_idx], data["persona"][val_idx], data["skill"][val_idx]
                )
                val_loss = float(factor_ce(op_l, c_l, s_l, data, val_idx))
                op_acc = float(
                    (op_l.argmax(-1) == data["op"][val_idx]).float().mean()
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(net.state_dict())
            print(
                f"epoch {epoch:03d} valCE={val_loss:.4f} valOpAcc={op_acc:.3f}",
                flush=True,
            )
    net.load_state_dict(best_state)
    net.eval()
    per_cell = {}
    with torch.no_grad():
        for pi, persona in enumerate(PERSONAS):
            for si, skill in enumerate(SKILLS):
                mask = (data["persona"] == pi) & (data["skill"] == si) & torch.isin(
                    torch.arange(n), val_idx
                )
                if not mask.any():
                    continue
                op_l, _, stake_l = net(
                    data["obs"][mask], data["persona"][mask], data["skill"][mask]
                )
                op_acc = float((op_l.argmax(-1) == data["op"][mask]).float().mean())
                stake_pred = stake_l.argmax(-1)
                stake_mask = data["is_trade"][mask] & (
                    (data["op"][mask] == OP_BUY) | (data["op"][mask] == OP_SHORT)
                )
                stake_acc = (
                    float((stake_pred[stake_mask] == data["stake"][mask][stake_mask]).float().mean())
                    if stake_mask.any()
                    else 0.0
                )
                per_cell[f"{persona}:{skill}"] = {
                    "val_op_accuracy": op_acc,
                    "val_stake_accuracy": stake_acc,
                    "samples": int(mask.sum()),
                }
    payload = {
        "schema": "rps_personality_skills_v1",
        "created": args.__dict__,
        "obs_dim": int(data["obs"].shape[1]),
        "hidden": args.hidden,
        "emb": args.emb,
        "personas": PERSONAS,
        "skills": SKILLS,
        "steps": int(n),
        "best_val_ce": best_loss,
        "per_cell": per_cell,
        "state": {k: v.detach().cpu().tolist() for k, v in best_state.items()},
    }
    out = ROOT / "weights/rps_personality_skills.json"
    out.write_text(json.dumps(payload, indent=2))
    (ROOT / "data/market/panel/rps_personality_skills_results.json").write_text(
        json.dumps(
            {
                "steps": int(n),
                "personas": PERSONAS,
                "skills": SKILLS,
                "best_val_ce": best_loss,
                "per_cell": per_cell,
            },
            indent=2,
        )
    )
    print("per-cell:", json.dumps(per_cell, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
