"""Shared factorized MAPPO/PPO actor and factor helpers."""
import torch
import torch.nn as nn
from torch.distributions import Categorical

OP_WAIT = 0
OP_STOP = 1
OP_MARGIN = 2
OP_BUY = 3
OP_SHORT = 4
OP_CLOSE = 5
OP_COUNT = 6
CONTRACT_COUNT = 62
STAKE_BUCKETS = 8
BUY_BASE = 3
SHORT_BASE = BUY_BASE + CONTRACT_COUNT * STAKE_BUCKETS
CLOSE_BASE = SHORT_BASE + CONTRACT_COUNT * STAKE_BUCKETS


class FactorActor(nn.Module):
    def __init__(self, obs_dim, hidden=128):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.op = nn.Linear(hidden, OP_COUNT)
        self.contract = nn.Linear(hidden, CONTRACT_COUNT)
        self.stake = nn.Linear(hidden, STAKE_BUCKETS)

    def encode(self, x):
        h = torch.tanh(self.fc1(x))
        return torch.tanh(self.fc2(h))

    def heads(self, h):
        return self.op(h), self.contract(h), self.stake(h)

    def forward(self, x):
        return self.heads(self.encode(x))


class FactorActorCritic(FactorActor):
    def __init__(self, obs_dim, hidden=128):
        super().__init__(obs_dim, hidden)
        self.value = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.encode(x)
        op, contract, stake = self.heads(h)
        return op, contract, stake, self.value(h).squeeze(-1)


def masked_dist(logits, mask):
    return Categorical(logits=logits.masked_fill(mask <= 0, -1e9))


def factors_from_flat(flat):
    op = int(flat)
    contract = 0
    stake = 0
    if flat >= CLOSE_BASE:
        op = OP_CLOSE
        contract = flat - CLOSE_BASE
    elif flat >= SHORT_BASE:
        op = OP_SHORT
        offset = flat - SHORT_BASE
        contract = offset // STAKE_BUCKETS
        stake = offset % STAKE_BUCKETS
    elif flat >= BUY_BASE:
        op = OP_BUY
        offset = flat - BUY_BASE
        contract = offset // STAKE_BUCKETS
        stake = offset % STAKE_BUCKETS
    return op, contract, stake


def sample_factors(
    op_logits, contract_logits, stake_logits, op_mask, trade_mask, close_mask, stake_mask, is_trade
):
    op_dist = masked_dist(op_logits, op_mask)
    op = op_dist.sample()
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs_c = is_trade & ((op == OP_BUY) | (op == OP_SHORT) | (op == OP_CLOSE))
    needs_s = is_trade & ((op == OP_BUY) | (op == OP_SHORT))
    cmask = torch.where((op == OP_CLOSE).unsqueeze(1), close_mask, trade_mask)
    cmask = torch.where(needs_c.unsqueeze(1), cmask, torch.ones_like(cmask))
    c_dist = masked_dist(contract_logits, cmask)
    contract = c_dist.sample()
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs_c, c_dist.log_prob(contract), zero)
    entropy = entropy + torch.where(needs_c, c_dist.entropy(), zero)
    smask = torch.where(needs_s.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    stake = s_dist.sample()
    logp = logp + torch.where(needs_s, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs_s, s_dist.entropy(), zero)
    flat = op.clone()
    flat = torch.where(
        is_trade & (op == OP_BUY), BUY_BASE + contract * STAKE_BUCKETS + stake, flat
    )
    flat = torch.where(
        is_trade & (op == OP_SHORT), SHORT_BASE + contract * STAKE_BUCKETS + stake, flat
    )
    flat = torch.where(is_trade & (op == OP_CLOSE), CLOSE_BASE + contract, flat)
    return op, contract, stake, flat, logp, entropy


def factor_log_probs(
    op_logits,
    contract_logits,
    stake_logits,
    op,
    contract,
    stake,
    op_mask,
    trade_mask,
    close_mask,
    stake_mask,
    is_trade,
):
    op_dist = masked_dist(op_logits, op_mask)
    logp = op_dist.log_prob(op)
    entropy = op_dist.entropy()
    needs_c = is_trade & ((op == OP_BUY) | (op == OP_SHORT) | (op == OP_CLOSE))
    needs_s = is_trade & ((op == OP_BUY) | (op == OP_SHORT))
    cmask = torch.where((op == OP_CLOSE).unsqueeze(1), close_mask, trade_mask)
    cmask = torch.where(needs_c.unsqueeze(1), cmask, torch.ones_like(cmask))
    c_dist = masked_dist(contract_logits, cmask)
    zero = torch.zeros_like(logp)
    logp = logp + torch.where(needs_c, c_dist.log_prob(contract), zero)
    entropy = entropy + torch.where(needs_c, c_dist.entropy(), zero)
    smask = torch.where(needs_s.unsqueeze(1), stake_mask, torch.ones_like(stake_mask))
    s_dist = masked_dist(stake_logits, smask)
    logp = logp + torch.where(needs_s, s_dist.log_prob(stake), zero)
    entropy = entropy + torch.where(needs_s, s_dist.entropy(), zero)
    return logp, entropy


def factor_kl(
    anchor_logits,
    current_logits,
    op,
    contract,
    stake,
    op_mask,
    trade_mask,
    close_mask,
    stake_mask,
    is_trade,
):
    a_op, a_c, a_s = anchor_logits
    c_op, c_c, c_s = current_logits

    def kl_term(a_logits, c_logits, mask):
        a_mask = torch.where(mask, a_logits, torch.full_like(a_logits, -1e9))
        c_mask = torch.where(mask, c_logits, torch.full_like(c_logits, -1e9))
        a_lp = torch.log_softmax(a_mask, dim=-1)
        c_lp = torch.log_softmax(c_mask, dim=-1)
        return (a_lp.exp() * (a_lp - c_lp)).sum(dim=-1)

    op_ones = torch.ones_like(c_op, dtype=torch.bool)
    kl = kl_term(a_op, c_op, op_mask > 0)
    needs_c = is_trade & ((op == OP_BUY) | (op == OP_SHORT) | (op == OP_CLOSE))
    cmask = torch.where((op == OP_CLOSE).unsqueeze(1), close_mask > 0, trade_mask > 0)
    cmask = torch.where(needs_c.unsqueeze(1), cmask, op_ones[:, :1].expand_as(cmask))
    kl = kl + torch.where(needs_c, kl_term(a_c, c_c, cmask), torch.zeros_like(kl))
    needs_s = is_trade & ((op == OP_BUY) | (op == OP_SHORT))
    smask = torch.where(needs_s.unsqueeze(1), stake_mask > 0, op_ones[:, :1].expand_as(c_s > 0))
    kl = kl + torch.where(needs_s, kl_term(a_s, c_s, smask), torch.zeros_like(kl))
    return kl.mean()


@torch.no_grad()
def deterministic_flat_action(actor, obs, op_mask, trade_mask, close_mask, stake_mask, is_trade):
    op_logits, contract_logits, stake_logits = actor(obs)
    op = torch.argmax(op_logits.masked_fill(op_mask <= 0, -1e9), dim=-1)
    if not is_trade:
        return int(op.item())
    if int(op.item()) in (OP_BUY, OP_SHORT):
        c = torch.argmax(contract_logits.masked_fill(trade_mask <= 0, -1e9), dim=-1)
        s = torch.argmax(stake_logits.masked_fill(stake_mask <= 0, -1e9), dim=-1)
        if int(op.item()) == OP_BUY:
            return BUY_BASE + int(c.item()) * STAKE_BUCKETS + int(s.item())
        return SHORT_BASE + int(c.item()) * STAKE_BUCKETS + int(s.item())
    if int(op.item()) == OP_CLOSE:
        c = torch.argmax(contract_logits.masked_fill(close_mask <= 0, -1e9), dim=-1)
        return CLOSE_BASE + int(c.item())
    return int(op.item())


def export_factor_actor(actor, path, obs_dim, hidden, extra=None):
    def rows(tensor):
        return [[round(v, 5) for v in row] for row in tensor.detach().cpu().tolist()]

    def vec(tensor):
        return [round(v, 5) for v in tensor.detach().cpu().tolist()]

    payload = {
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
    }
    if extra:
        payload.update(extra)
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    import json

    with open(path, "w") as handle:
        json.dump(payload, handle)
    return payload


def load_factor_actor(actor, path):
    import json
    import os

    if not os.path.exists(path):
        return False
    with open(path) as handle:
        payload = json.load(handle)
    with torch.no_grad():
        actor.fc1.weight.copy_(torch.tensor(payload["w1"], dtype=torch.float32))
        actor.fc1.bias.copy_(torch.tensor(payload["b1"], dtype=torch.float32))
        actor.fc2.weight.copy_(torch.tensor(payload["w2"], dtype=torch.float32))
        actor.fc2.bias.copy_(torch.tensor(payload["b2"], dtype=torch.float32))
        actor.op.weight.copy_(torch.tensor(payload["wop"], dtype=torch.float32))
        actor.op.bias.copy_(torch.tensor(payload["bop"], dtype=torch.float32))
        actor.contract.weight.copy_(torch.tensor(payload["wc"], dtype=torch.float32))
        actor.contract.bias.copy_(torch.tensor(payload["bc"], dtype=torch.float32))
        actor.stake.weight.copy_(torch.tensor(payload["ws"], dtype=torch.float32))
        actor.stake.bias.copy_(torch.tensor(payload["bs"], dtype=torch.float32))
    return True
