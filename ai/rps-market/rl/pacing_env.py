"""Pigeon send-pacing env for MAPPO.

Shared actor across mailboxes (seats); centralised critic sees all seats.
A seat picks op (wait / send) x stake (batch-size bucket). Sending bigger
batches to a cold mailbox or domain burns reputation, so the risk-aware
reward trades delivered mail against bounces/complaints and backlog age.
Domain reputation is shared, so seats' actions interact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

OP_WAIT = 0
OP_SEND = 1
OP_COUNT = 2
STAKE_BUCKETS = 8
STAKE_CAPS = [1, 2, 4, 8, 16, 32, 64, 128]

FEATURE_NAMES = [
    "queue_frac",
    "log_queue",
    "rep",
    "domain_rep",
    "bounce_ema",
    "complaint_ema",
    "age_frac",
    "sent_24_frac",
    "time_frac",
]
OBS_DIM = len(FEATURE_NAMES)


@dataclass(frozen=True)
class PacingConfig:
    seats: int = 4
    episode_len: int = 48
    arrival_rate: float = 2.0
    init_queue_low: int = 20
    init_queue_high: int = 80
    fail_rep: float = 0.08


class Mailbox:
    __slots__ = ("queue", "rep", "oldest_age", "sent_hist", "sent_pos", "bounce_ema", "complaint_ema")

    def __init__(self) -> None:
        self.queue = 0.0
        self.rep = 0.0
        self.oldest_age = 0
        self.sent_hist = [0] * 24
        self.sent_pos = 0
        self.bounce_ema = 0.02
        self.complaint_ema = 0.0

    def sent_24(self) -> int:
        return sum(self.sent_hist)


class PacingEnv:
    def __init__(self, config: PacingConfig | None = None, seed: int = 0) -> None:
        self.config = config or PacingConfig()
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.domain_rep = 0.9
        self.mailboxes = [Mailbox() for _ in range(self.config.seats)]
        self.reset()

    def reset(self) -> dict:
        self.t = 0
        self.domain_rep = float(self.rng.uniform(0.6, 0.95))
        self.mailboxes = []
        for _ in range(self.config.seats):
            mb = Mailbox()
            mb.rep = float(self.rng.uniform(0.35, 0.9))
            mb.queue = float(self.rng.integers(self.config.init_queue_low, self.config.init_queue_high))
            mb.oldest_age = 0
            self.mailboxes.append(mb)
        return self.state([0.0] * self.config.seats, self.t >= self.config.episode_len)

    def _obs(self, mb: Mailbox) -> list[float]:
        return [
            min(mb.queue, 200.0) / 100.0,
            math.log1p(mb.queue) / 5.0,
            mb.rep,
            self.domain_rep,
            mb.bounce_ema,
            mb.complaint_ema * 10.0,
            min(mb.oldest_age, 72) / 24.0,
            min(mb.sent_24(), 128) / 64.0,
            self.t / self.config.episode_len,
        ]

    def state(self, rewards: list[float], done: bool) -> dict:
        agents = []
        for mb in self.mailboxes:
            op_mask = [1, 1 if mb.queue > 0 else 0]
            agents.append(
                {
                    "vector": np.array(self._obs(mb), dtype=np.float32),
                    "opMask": op_mask,
                    "stakeMask": [1] * STAKE_BUCKETS,
                }
            )
        return {"agents": agents, "rewards": rewards, "done": done}

    def step(self, ops: list[int], stakes: list[int]) -> dict:
        cfg = self.config
        n = cfg.seats
        batches = [0] * n
        for i in range(n):
            if ops[i] == OP_SEND and self.mailboxes[i].queue > 0:
                batches[i] = min(STAKE_CAPS[int(stakes[i])], int(self.mailboxes[i].queue))
        total_batch = sum(batches)

        bounces = [0] * n
        complaints = [0] * n
        delivered = [0] * n
        for i, mb in enumerate(self.mailboxes):
            batch = batches[i]
            if batch <= 0:
                continue
            p_bounce = min(
                0.9,
                0.015
                + 0.45 * (1.0 - mb.rep) ** 1.5
                + 0.25 * (1.0 - self.domain_rep) ** 1.5
                + 0.0006 * batch,
            )
            p_complaint = min(
                0.2,
                0.0004 * batch
                + 0.03 * (1.0 - mb.rep) ** 2
                + 0.02 * (1.0 - self.domain_rep) ** 2,
            )
            b = int(self.rng.binomial(batch, p_bounce))
            c = int(self.rng.binomial(max(batch - b, 0), p_complaint))
            bounces[i] = b
            complaints[i] = c
            delivered[i] = batch - b - c

        rewards = [0.0] * n
        for i, mb in enumerate(self.mailboxes):
            batch = batches[i]
            if batch > 0:
                bounce_rate = bounces[i] / batch
                complaint_rate = complaints[i] / batch
                delivered_rate = delivered[i] / batch
                mb.rep += (
                    0.05 * (delivered_rate - 0.9)
                    - 0.03 * bounce_rate
                    - 0.25 * complaint_rate
                )
            else:
                mb.rep += 0.003 * (1.0 - mb.rep)
            mb.rep = float(min(1.0, max(0.0, mb.rep)))

            if batch > 0:
                mb.bounce_ema = 0.7 * mb.bounce_ema + 0.3 * (bounces[i] / batch)
                mb.complaint_ema = 0.7 * mb.complaint_ema + 0.3 * (complaints[i] / batch)
            else:
                mb.bounce_ema *= 0.85
                mb.complaint_ema *= 0.85
            mb.sent_hist[mb.sent_pos] = batch
            mb.sent_pos = (mb.sent_pos + 1) % 24

            old_queue = mb.queue
            arrivals = int(self.rng.poisson(cfg.arrival_rate))
            mb.queue = max(0.0, old_queue - batch + arrivals)
            if batch > 0 and batch >= old_queue:
                mb.oldest_age = 0 if arrivals == 0 else 0
            elif mb.queue <= 0:
                mb.oldest_age = 0
            else:
                mb.oldest_age += 1

            reward = (
                0.08 * delivered[i]
                - 0.2 * bounces[i]
                - 1.5 * complaints[i]
                - 0.002 * mb.queue
            )
            burned = mb.rep < cfg.fail_rep
            if burned:
                reward -= 2.0
            rewards[i] = reward

        if total_batch > 0:
            avg_b = sum(bounces) / total_batch
            avg_c = sum(complaints) / total_batch
            target = max(0.0, min(1.0, 1.0 - 2.5 * avg_b - 8.0 * avg_c))
            self.domain_rep += 0.01 * (target - self.domain_rep)
        else:
            self.domain_rep += 0.002 * (1.0 - self.domain_rep)
        self.domain_rep = float(min(1.0, max(0.0, self.domain_rep)))

        self.t += 1
        done = self.t >= cfg.episode_len
        info = {
            "delivered": delivered,
            "bounces": bounces,
            "complaints": complaints,
            "burned": [mb.rep < cfg.fail_rep for mb in self.mailboxes],
        }
        return {**self.state(rewards, done), "info": info}
