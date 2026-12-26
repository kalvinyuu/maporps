"""Agent-task scheduler env for MAPPO (non-trading demo).

Shared factorized actor across four task slots; centralised critic sees all
slots plus the shared token budget. Action: op (wait / run) x effort tier.
Harder tasks need a higher tier; tiers cost more from one shared episode
budget, so seats compete and must skip tasks that are not worth funding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OP_WAIT = 0
OP_RUN = 1
OP_COUNT = 2
STAKE_BUCKETS = 8
TIER_COSTS = [0.5, 0.8, 1.2, 1.8, 2.5, 3.2, 4.0, 5.0]
DIFFICULTY_BUCKETS = STAKE_BUCKETS

FEATURE_NAMES = [
    "task_present",
    "difficulty",
    "value",
    "deadline_frac",
    "budget_frac",
    "time_frac",
]
OBS_DIM = len(FEATURE_NAMES)


@dataclass(frozen=True)
class SchedulerConfig:
    seats: int = 4
    episode_len: int = 32
    initial_budget: float = 24.0
    max_deadline: int = 8
    min_deadline: int = 4
    arrival_prob: float = 0.8


class Task:
    __slots__ = ("difficulty", "value", "deadline")

    def __init__(self, difficulty: int, value: float, deadline: int) -> None:
        self.difficulty = difficulty
        self.value = value
        self.deadline = deadline


def success_prob(difficulty: int, tier: int) -> float:
    p = 0.95 - 0.13 * max(0, difficulty - tier) - 0.02 * max(0, tier - difficulty)
    return float(max(0.05, min(0.95, p)))


class SchedulerEnv:
    def __init__(self, config: SchedulerConfig | None = None, seed: int = 0) -> None:
        self.config = config or SchedulerConfig()
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.budget = self.config.initial_budget
        self.tasks: list[Task | None] = []
        self.reset()

    def _sample_task(self) -> Task:
        cfg = self.config
        difficulty = int(self.rng.integers(0, DIFFICULTY_BUCKETS))
        value = round(1.0 + 0.35 * difficulty + float(self.rng.uniform(-0.2, 0.3)), 2)
        deadline = int(self.rng.integers(cfg.min_deadline, cfg.max_deadline + 1))
        return Task(difficulty, value, deadline)

    def reset(self) -> dict:
        self.t = 0
        self.budget = self.config.initial_budget
        self.tasks = [self._sample_task() for _ in range(self.config.seats)]
        return self.state([0.0] * self.config.seats, False)

    def _obs(self, task: Task | None) -> list[float]:
        if task is None:
            return [0.0, 0.0, 0.0, 0.0, self.budget / self.config.initial_budget, self.t / self.config.episode_len]
        return [
            1.0,
            task.difficulty / (DIFFICULTY_BUCKETS - 1),
            min(task.value, 4.0) / 4.0,
            task.deadline / self.config.max_deadline,
            self.budget / self.config.initial_budget,
            self.t / self.config.episode_len,
        ]

    def _mask(self, task: Task | None) -> tuple[list[int], list[int]]:
        if task is None:
            return [1, 0], [1] * STAKE_BUCKETS
        op_mask = [1, 1 if self.budget >= TIER_COSTS[0] else 0]
        stake_mask = [1 if cost <= self.budget + 1e-9 else 0 for cost in TIER_COSTS]
        return op_mask, stake_mask

    def state(self, rewards: list[float], done: bool) -> dict:
        agents = []
        for task in self.tasks:
            op_mask, stake_mask = self._mask(task)
            agents.append(
                {
                    "vector": np.array(self._obs(task), dtype=np.float32),
                    "opMask": op_mask,
                    "stakeMask": stake_mask,
                }
            )
        return {"agents": agents, "rewards": rewards, "done": done}

    def step(self, ops: list[int], stakes: list[int]) -> dict:
        cfg = self.config
        n = cfg.seats
        rewards = [0.0] * n
        completed = 0
        expired = 0
        runs = 0
        spent = 0.0
        for i in range(n):
            task = self.tasks[i]
            if task is not None:
                tier = int(stakes[i])
                if ops[i] == OP_RUN and self.budget >= TIER_COSTS[tier] - 1e-9:
                    cost = TIER_COSTS[tier]
                    self.budget -= cost
                    spent += cost
                    runs += 1
                    p = success_prob(task.difficulty, tier)
                    rewards[i] -= 0.15 * cost
                    if bool(self.rng.random() < p):
                        rewards[i] += task.value
                        completed += 1
                        self.tasks[i] = None
                    else:
                        rewards[i] -= 0.25 * task.value
                if self.tasks[i] is not None:
                    self.tasks[i].deadline -= 1
                    if self.tasks[i].deadline <= 0:
                        rewards[i] -= 0.25 * self.tasks[i].value
                        expired += 1
                        self.tasks[i] = None

            if self.tasks[i] is None and self.rng.random() < cfg.arrival_prob:
                self.tasks[i] = self._sample_task()

        self.t += 1
        done = self.t >= cfg.episode_len
        return {
            **self.state(rewards, done),
            "info": {
                "completed": completed,
                "expired": expired,
                "runs": runs,
                "spent": spent,
                "budget": self.budget,
            },
        }
