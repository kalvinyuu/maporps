import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from betting_env import (  # noqa: E402
    MAX_HORSES,
    OBS_DIM,
    OP_COUNT,
    OP_MATCHED,
    OP_WAIT,
    STAKE_BUCKETS,
    BettingEnv,
    equal_profit_lay_stake,
    matched_roi,
)


def rollout(seed):
    env = BettingEnv(seed=seed)
    state = env.reset()
    trace = []
    while True:
        ops, contracts, stakes = [], [], []
        for agent in state["agents"]:
            if agent["opMask"][OP_MATCHED]:
                ops.append(OP_MATCHED)
                contracts.append(0)
                stakes.append(5)
            else:
                ops.append(OP_WAIT)
                contracts.append(0)
                stakes.append(0)
        state = env.step(ops, contracts, stakes)
        trace.append((list(state["rewards"]), [a["vector"].tolist() for a in state["agents"]]))
        if state["done"]:
            break
    return trace, env.bankroll.tolist()


class BettingEnvTest(unittest.TestCase):
    def test_obs_shape_and_masks(self):
        env = BettingEnv(seed=1)
        state = env.reset()
        for agent in state["agents"]:
            self.assertEqual(len(agent["vector"]), OBS_DIM)
            self.assertTrue(np.all(np.isfinite(agent["vector"])))
            self.assertEqual(len(agent["opMask"]), OP_COUNT)
            self.assertEqual(len(agent["contractMask"]), OP_COUNT)
            for row in agent["contractMask"]:
                self.assertEqual(len(row), MAX_HORSES)
            self.assertEqual(len(agent["stakeMask"]), STAKE_BUCKETS)

    def test_math_helpers(self):
        c = 0.05
        s_l = equal_profit_lay_stake(10.0, 4.0, 3.5, c)
        self.assertAlmostEqual(s_l, 11.5942, places=3)
        win = 10.0 * 3.0 - s_l * 2.5
        lose = -10.0 + s_l * (1.0 - c)
        self.assertAlmostEqual(win, lose, places=6)
        self.assertAlmostEqual(10.0 * matched_roi(4.0, 3.5, c), win, places=6)
        self.assertLess(matched_roi(3.5, 3.5, c), 0.0)

    def test_tracks_rotate_and_terminate(self):
        env = BettingEnv(seed=3)
        env.reset()
        tracks = set()
        steps = 0
        while True:
            tracks.add(env.card.track)
            state = env.step(
                [OP_WAIT] * env.config.seats,
                [0] * env.config.seats,
                [0] * env.config.seats,
            )
            steps += 1
            if state["done"]:
                break
        self.assertEqual(steps, env.total_races)
        self.assertEqual(tracks, {0, 1, 2})

    def test_deterministic(self):
        self.assertEqual(rollout(5), rollout(5))

    def test_bankroll_never_negative(self):
        env = BettingEnv(seed=7)
        state = env.reset()
        rng = np.random.default_rng(0)
        while True:
            ops, contracts, stakes = [], [], []
            for agent in state["agents"]:
                feasible = [op for op in range(OP_COUNT) if agent["opMask"][op]]
                op = int(rng.choice(feasible))
                ops.append(op)
                if op == OP_WAIT:
                    contracts.append(0)
                    stakes.append(0)
                else:
                    row = agent["contractMask"][op]
                    options = [i for i, v in enumerate(row) if v]
                    contracts.append(int(rng.choice(options)))
                    stakes.append(int(rng.integers(0, STAKE_BUCKETS)))
            state = env.step(ops, contracts, stakes)
            self.assertTrue(np.all(env.bankroll >= 0.0))
            if state["done"]:
                break


if __name__ == "__main__":
    unittest.main()
