"""Unified multi-task v0 network: shared trunk across RPS and market heads."""
from __future__ import annotations

import torch
import torch.nn as nn

from experiment_rps_pretrain_market import HIDDEN, SharedTrunk


class UnifiedMultiTaskNet(nn.Module):
    def __init__(
        self,
        rps_dim: int,
        market_dim: int,
        hidden: int = HIDDEN,
    ):
        super().__init__()
        self.rps_proj = nn.Linear(rps_dim, hidden)
        self.market_proj = nn.Linear(market_dim, hidden)
        self.trunk = SharedTrunk(hidden)
        self.rps_op = nn.Linear(hidden, 6)
        self.rps_contract = nn.Linear(hidden, 62)
        self.rps_stake = nn.Linear(hidden, 8)
        self.market_head = nn.Linear(hidden, 1)

    def rps_forward(self, x: torch.Tensor):
        h = torch.tanh(self.rps_proj(x))
        h = self.trunk(h)
        return self.rps_op(h), self.rps_contract(h), self.rps_stake(h)

    def market_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.market_proj(x))
        h = self.trunk(h)
        return self.market_head(h).squeeze(-1)

    def encode_rps(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.tanh(self.rps_proj(x)))

    def encode_market(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.tanh(self.market_proj(x)))
