import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler_env import (  # noqa: E402
    OP_RUN,
    OBS_DIM,
    STAKE_BUCKETS,
    TIER_COSTS,
    SchedulerEnv,
)


class SchedulerEnvTest(unittest.TestCase):
    def test_obs_and_masks(self):
        env = SchedulerEnv(seed=1)
        state = env.reset()
        for agent in state["agents"]:
            self.assertEqual(len(agent["vector"]), OBS_DIM)
            self.assertEqual(len(agent["opMask"]), 2)
            self.assertEqual(len(agent["stakeMask"]), STAKE_BUCKETS)
            self.assertTrue(all(0.0 <= v <= 3.0 for v in agent["vector"]))

    def test_budget_blocks_expensive_tiers(self):
        env = SchedulerEnv(seed=2)
        env.reset()
        env.budget = TIER_COSTS[1] + 1e-3
        state = env.state([0.0] * env.config.seats, False)
        for agent in state["agents"]:
            self.assertEqual(agent["stakeMask"][0], 1)
            self.assertEqual(agent["stakeMask"][1], 1)
            self.assertEqual(agent["stakeMask"][2], 0)

    def test_run_never_exceeds_budget_and_terminates(self):
        env = SchedulerEnv(seed=3)
        env.reset()
        steps = 0
        while True:
            ops = [OP_RUN] * env.config.seats
            stakes = [STAKE_BUCKETS - 1] * env.config.seats
            state = env.step(ops, stakes)
            self.assertGreaterEqual(env.budget, -1e-9)
            steps += 1
            if state["done"]:
                break
        self.assertEqual(steps, env.config.episode_len)

    def test_deterministic(self):
        results = []
        for _ in range(2):
            env = SchedulerEnv(seed=5)
            state = env.reset()
            trace = []
            while True:
                ops = [OP_RUN] * env.config.seats
                stakes = [2] * env.config.seats
                state = env.step(ops, stakes)
                trace.append(list(state["rewards"]))
                if state["done"]:
                    break
            results.append(trace)
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
