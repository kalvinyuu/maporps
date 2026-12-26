import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_market_env import (  # noqa: E402
    MAX_OUTCOMES,
    OBS_DIM,
    OP_BACK_EX,
    OP_BOOK,
    OP_COUNT,
    OP_LAY_EX,
    OP_MATCHED,
    OP_WAIT,
    RealEvent,
    RealMarketConfig,
    RealMarketEnv,
    equal_profit_lay_stake,
    matched_roi,
)


def football_event(winner=0):
    return RealEvent(
        sport=3,
        date="2026-01-01",
        label="Home v Away",
        n_outcomes=3,
        model_probs=[0.5, 0.3, 0.2],
        book_odds=[2.0, 3.2, 4.0],
        ex_back=[2.05, 3.3, 4.2],
        ex_lay=[2.09, 3.37, 4.28],
        liquidity=[300.0, 300.0, 300.0],
        winner=winner,
    )


def horse_event(winner=0):
    return RealEvent(
        sport=0,
        date="2026-01-02",
        label="Ascot race",
        n_outcomes=3,
        model_probs=[0.4, 0.35, 0.25],
        book_odds=[2.5, 3.0, 4.0],
        ex_back=[0.0, 0.0, 0.0],
        ex_lay=[0.0, 0.0, 0.0],
        liquidity=[0.0, 0.0, 0.0],
        winner=winner,
    )


def make_env(events, seats=2):
    cfg = RealMarketConfig(seats=seats, events_per_episode=len(events), sequential=True)
    return RealMarketEnv(events, cfg, seed=1)


class RealMarketEnvTest(unittest.TestCase):
    def test_obs_shape_and_masks(self):
        env = make_env([football_event(), horse_event()])
        state = env.reset()
        for agent in state["agents"]:
            self.assertEqual(len(agent["vector"]), OBS_DIM)
            self.assertTrue(np.all(np.isfinite(agent["vector"])))
            self.assertEqual(len(agent["opMask"]), OP_COUNT)
            for row in agent["contractMask"]:
                self.assertEqual(len(row), MAX_OUTCOMES)
        # First event is football: all 5 ops available.
        op_mask, _ = env._masks(0)
        self.assertTrue(all(op_mask))
        # Second event is a horse race: only wait + book back.
        env.step([OP_WAIT, OP_WAIT], [0, 0], [0, 0])
        op_mask, contract_mask = env._masks(0)
        self.assertEqual(op_mask[OP_BOOK], 1)
        self.assertEqual(op_mask[OP_MATCHED], 0)
        self.assertEqual(op_mask[OP_BACK_EX], 0)
        self.assertEqual(op_mask[OP_LAY_EX], 0)
        for i in range(3):
            self.assertEqual(contract_mask[OP_BOOK][i], 1)

    def test_book_settlement_and_cap(self):
        env = make_env([football_event(winner=0)], seats=1)
        env.reset()
        state = env.step([OP_BOOK], [0], [7])
        # 5% of 1000 cap, all in => stake 50 at odds 2.0 => +50
        self.assertAlmostEqual(float(env.bankroll[0]), 1050.0, places=6)
        self.assertAlmostEqual(float(state["info"]["pnl"][0]), 50.0, places=6)
        env.reset()
        env2 = make_env([football_event(winner=1)], seats=1)
        env2.reset()
        env2.step([OP_BOOK], [0], [7])
        self.assertAlmostEqual(float(env2.bankroll[0]), 950.0, places=6)

    def test_matched_math(self):
        c = 0.05
        s_l = equal_profit_lay_stake(10.0, 4.0, 3.5, c)
        win = 10.0 * 3.0 - s_l * 2.5
        lose = -10.0 + s_l * (1.0 - c)
        self.assertAlmostEqual(win, lose, places=6)
        self.assertAlmostEqual(10.0 * matched_roi(4.0, 3.5, c), win, places=6)
        self.assertLess(matched_roi(3.5, 3.5, c), 0.0)

    def test_deterministic_and_bankroll(self):
        events = [football_event(i % 3) for i in range(4)] + [horse_event(i % 3) for i in range(4)]

        def rollout():
            env = make_env(events)
            state = env.reset()
            trace = []
            while True:
                ops, contracts, stakes = [OP_BOOK] * 2, [0] * 2, [4] * 2
                state = env.step(ops, contracts, stakes)
                trace.append(list(state["rewards"]))
                self.assertTrue(np.all(env.bankroll >= 0.0))
                if state["done"]:
                    break
            return trace, env.bankroll.tolist()

        self.assertEqual(rollout(), rollout())


if __name__ == "__main__":
    unittest.main()
