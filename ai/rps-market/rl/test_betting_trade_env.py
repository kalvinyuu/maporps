import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from betting_trade_env import (  # noqa: E402
    MAX_HORSES,
    OBS_DIM,
    OP_BACK_EX,
    OP_COUNT,
    OP_MATCHED,
    OP_WAIT,
    STAKE_BUCKETS,
    BettingTradeEnv,
    equal_profit_lay_stake,
    matched_roi,
)


def random_rollout(seed):
    env = BettingTradeEnv(seed=seed)
    state = env.reset()
    rng = np.random.default_rng(seed + 5)
    steps = 0
    pnl_total = 0.0
    settle_steps = []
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
        info = state["info"]
        if info["settled"]:
            settle_steps.append(steps)
            pnl_total += float(sum(info["pnl"]))
        steps += 1
        if state["done"]:
            break
    return env, steps, pnl_total, settle_steps


class BettingTradeEnvTest(unittest.TestCase):
    def test_obs_shape_and_masks(self):
        env = BettingTradeEnv(seed=1)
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

    def test_episode_length_and_tracks(self):
        env, steps, _, settle_steps = random_rollout(3)
        self.assertEqual(steps, env.total_races * env.config.ticks_per_race)
        self.assertEqual(len(settle_steps), env.total_races)
        self.assertTrue(all(s % env.config.ticks_per_race == env.config.ticks_per_race - 1 for s in settle_steps))
        env = BettingTradeEnv(seed=4)
        env.reset()
        tracks = set()
        while True:
            tracks.add(env.card.track)
            state = env.step([OP_WAIT] * env.config.seats, [0] * env.config.seats, [0] * env.config.seats)
            if state["done"]:
                break
        self.assertEqual(tracks, {0, 1, 2})

    def test_deterministic(self):
        def trace(seed):
            env = BettingTradeEnv(seed=seed)
            state = env.reset()
            out = []
            while True:
                ops, contracts, stakes = [], [], []
                for agent in state["agents"]:
                    if agent["opMask"][OP_MATCHED]:
                        ops.append(OP_MATCHED)
                        contracts.append(0)
                        stakes.append(4)
                    elif agent["opMask"][OP_BACK_EX]:
                        ops.append(OP_BACK_EX)
                        contracts.append(1)
                        stakes.append(2)
                    else:
                        ops.append(OP_WAIT)
                        contracts.append(0)
                        stakes.append(0)
                state = env.step(ops, contracts, stakes)
                out.append((list(state["rewards"]), state["info"].get("pnl")))
                if state["done"]:
                    break
            return out, env.bankroll.tolist()

        self.assertEqual(trace(9), trace(9))

    def test_bankroll_and_accounting(self):
        env, _, pnl_total, _ = random_rollout(7)
        self.assertTrue(np.all(env.bankroll >= 0.0))
        expected = env.config.initial_bankroll * env.config.seats + pnl_total
        self.assertAlmostEqual(float(np.sum(env.bankroll)), expected, places=6)
        self.assertTrue(np.all(env.bankroll <= env.config.initial_bankroll * env.config.seats * 100))


if __name__ == "__main__":
    unittest.main()
