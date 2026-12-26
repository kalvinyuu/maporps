from __future__ import annotations

import unittest

import numpy as np
import torch

from fetch_polymarket import clean_history
from polymarket_env import (
    OP_BUY_NO,
    OP_BUY_YES,
    OP_SELL_YES,
    OP_WAIT,
    OBS_DIM,
    STAKE_BUCKETS,
    Calibration,
    IsotonicCalibration,
    PolymarketConfig,
    PolymarketEnv,
    factors_from_flat,
    fit_calibration,
    fit_isotonic_calibration,
    flat_action,
    stake_bucket_for,
    teacher_factors,
)
from market_env import RewardConfig
from train_polymarket_mappo import (
    PolicyActor,
    deterministic_action,
    factor_log_probs,
    sample_factors,
)


def market(history, outcome=1, mid="m1", volume=100000.0):
    return {
        "id": mid,
        "question": f"test {mid}",
        "volume": volume,
        "outcome": outcome,
        "history": [[1700000000 + day * 86400, price] for day, price in enumerate(history)],
    }


def zero_cost_config(seats=1):
    return PolymarketConfig(
        seats=seats,
        half_spread=0.0,
        impact_coef=0.0,
        fee_bps=0.0,
        reward=RewardConfig(downside_coef=0.0, drawdown_coef=0.0, ruin_penalty=0.0),
    )


class PolymarketEnvTest(unittest.TestCase):
    def test_clean_history_drops_terminal_resolution_print(self):
        points = [
            {"timestamp": 10, "price": 0.5},
            {"timestamp": 20, "price": 0.6},
            {"timestamp": 30, "price": 1.0},
        ]
        cleaned = clean_history(points, outcome=1)
        self.assertEqual(cleaned, [[10, 0.5], [20, 0.6]])
        # A market that resolved NO drops the 0.0 print too; intermediate zeros stay.
        cleaned_no = clean_history(
            [{"timestamp": 10, "price": 0.0}, {"timestamp": 20, "price": 0.0}], outcome=0
        )
        self.assertEqual(cleaned_no, [[10, 0.0]])

    def test_action_factor_roundtrip(self):
        for op in range(5):
            for stake in range(STAKE_BUCKETS):
                self.assertEqual(factors_from_flat(flat_action(op, stake)), (op, stake))
        self.assertEqual(stake_bucket_for(0.0), 0)
        self.assertEqual(stake_bucket_for(0.01), 0)
        self.assertEqual(stake_bucket_for(0.02), 0)
        self.assertEqual(stake_bucket_for(0.03), 1)
        self.assertEqual(stake_bucket_for(0.11), 3)
        self.assertEqual(stake_bucket_for(0.36), 5)
        self.assertEqual(stake_bucket_for(1.0), STAKE_BUCKETS - 1)

    def test_batch_episode_compounds_bankroll_across_markets(self):
        m1 = market([0.5, 0.5], outcome=1, mid="win")
        m2 = market([0.5, 0.5], outcome=0, mid="lose")
        cfg = PolymarketConfig(
            seats=1,
            batch_markets=2,
            half_spread=0.0,
            impact_coef=0.0,
            fee_bps=0.0,
            reward=RewardConfig(downside_coef=0.0, drawdown_coef=0.0, ruin_penalty=0.0),
        )
        env = PolymarketEnv([m1, m2], cfg)
        queue = []
        state = env.reset(seed=5)
        self.assertFalse(state["done"])
        queue = list(env.queue)
        self.assertEqual(sorted(queue), [0, 1])
        while not state["done"]:
            action = flat_action(OP_BUY_YES, STAKE_BUCKETS - 1) if state["index"] == 0 else flat_action(OP_WAIT, 0)
            state = env.step([action])
        # A win then a loss compounds to 1.0; a loss first ruins the bankroll.
        expected = 1.0 if queue == [0, 1] else 0.0
        self.assertAlmostEqual(env.episode_wealth()[0], expected, places=6)

    def test_buy_yes_pays_parity_on_win_and_zero_on_loss(self):
        up = [market([0.5, 0.5, 0.5], outcome=1)]
        env = PolymarketEnv(up, zero_cost_config())
        state = env.reset(market_index=0)
        state = env.step([flat_action(OP_BUY_YES, STAKE_BUCKETS - 1)])
        state = env.step([flat_action(OP_WAIT, 0)])
        state = env.step([flat_action(OP_WAIT, 0)])
        self.assertTrue(state["done"])
        self.assertAlmostEqual(env.episode_wealth()[0], 2.0, places=6)

        down = [market([0.5, 0.5, 0.5], outcome=0)]
        env_down = PolymarketEnv(down, zero_cost_config())
        env_down.reset(market_index=0)
        env_down.step([flat_action(OP_BUY_YES, STAKE_BUCKETS - 1)])
        env_down.step([flat_action(OP_WAIT, 0)])
        env_down.step([flat_action(OP_WAIT, 0)])
        self.assertAlmostEqual(env_down.episode_wealth()[0], 0.0, places=6)

    def test_no_lookahead_observation_ignores_future_prices(self):
        past = [0.5, 0.55, 0.52, 0.6]
        m1 = market(past + [0.9, 0.9], outcome=1, mid="a")
        m2 = market(past + [0.1, 0.1], outcome=0, mid="b")
        env1 = PolymarketEnv([m1], zero_cost_config())
        env2 = PolymarketEnv([m2], zero_cost_config())
        s1 = env1.reset(market_index=0)
        s2 = env2.reset(market_index=0)
        for _ in range(3):
            self.assertAlmostEqual(float(np.abs(s1["agents"][0]["vector"] - s2["agents"][0]["vector"]).max()), 0.0, places=7)
            s1 = env1.step([flat_action(OP_WAIT, 0)])
            s2 = env2.step([flat_action(OP_WAIT, 0)])

    def test_reset_is_deterministic_and_masks_follow_inventory(self):
        markets = [market([0.4, 0.5, 0.6], 1, "x"), market([0.7, 0.3, 0.2], 0, "y")]
        env = PolymarketEnv(markets, zero_cost_config(seats=2), seed=7)
        first = env.reset(seed=11, random_start=True)
        vector_first = first["agents"][0]["vector"].copy()
        again = env.reset(seed=11, random_start=True)
        np.testing.assert_array_equal(vector_first, again["agents"][0]["vector"])
        self.assertEqual(first["agents"][0]["opMask"], [1, 1, 1, 0, 0])
        after_buy = env.step([flat_action(OP_BUY_YES, 0), flat_action(OP_WAIT, 0)])
        mask = after_buy["agents"][0]["opMask"]
        self.assertEqual(mask[OP_SELL_YES], 1)
        self.assertGreater(after_buy["agents"][0]["vector"][OBS_DIM - 3], 0.0)

    def test_price_impact_makes_the_second_seat_pay_more(self):
        m = market([0.5, 0.5], outcome=1)
        cfg = PolymarketConfig(
            seats=2,
            half_spread=0.0,
            impact_coef=0.1,
            fee_bps=0.0,
            reward=RewardConfig(downside_coef=0.0, drawdown_coef=0.0, ruin_penalty=0.0),
        )
        env = PolymarketEnv([m], cfg)
        env.reset(market_index=0)
        env.step([flat_action(OP_BUY_YES, STAKE_BUCKETS - 1)] * 2)
        s0, s1 = env.seats
        self.assertGreater(s1.shares_yes, 0.0)
        self.assertLess(s1.shares_yes, s0.shares_yes)

    def test_buy_no_and_sell_yes_accounting(self):
        no_market = market([0.4, 0.5, 0.5], outcome=0)
        env = PolymarketEnv([no_market], zero_cost_config())
        env.reset(market_index=0)
        env.step([flat_action(OP_BUY_NO, STAKE_BUCKETS - 1)])
        env.step([flat_action(OP_WAIT, 0)])
        env.step([flat_action(OP_WAIT, 0)])
        self.assertAlmostEqual(env.episode_wealth()[0], 1.0 / 0.6, places=6)

        sell_market = market([0.5, 0.8, 0.8], outcome=0)
        env_sell = PolymarketEnv([sell_market], zero_cost_config())
        env_sell.reset(market_index=0)
        env_sell.step([flat_action(OP_BUY_YES, STAKE_BUCKETS - 1)])
        env_sell.step([flat_action(OP_SELL_YES, STAKE_BUCKETS - 1)])
        env_sell.step([flat_action(OP_WAIT, 0)])
        self.assertAlmostEqual(env_sell.episode_wealth()[0], 1.6, places=6)

    def test_teacher_calibration_and_actions(self):
        up = market([0.02, 0.05, 1.0], outcome=1, mid="u")
        mid = market([0.45, 0.5, 0.5], outcome=0, mid="m")
        clean_markets = []
        for m in [up, mid]:
            m = dict(m)
            m["history"] = m["history"][:-1]
            clean_markets.append(m)
        calib = fit_calibration(clean_markets)
        self.assertEqual(calib.n, 4)
        self.assertTrue(0.0 < calib.predict(0.5, 1.0) < 1.0)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = 0.5
        obs[6] = 0.0
        obs[8] = 1.0
        flat_calib = Calibration(a=0.0, b=1.0, c=0.0)
        self.assertEqual(teacher_factors(obs, flat_calib, edge=0.04), (OP_WAIT, 0))
        cheap = obs.copy()
        cheap[0] = 0.6
        op, stake = teacher_factors(cheap, Calibration(a=1.0, b=1.0, c=0.0), edge=0.04)
        self.assertEqual(op, OP_BUY_YES)
        self.assertGreaterEqual(stake, 0)
        rich = obs.copy()
        rich[0] = 0.5
        op, _stake = teacher_factors(rich, Calibration(a=-1.0, b=1.0, c=0.0), edge=0.04)
        self.assertEqual(op, OP_BUY_NO)
        holding = obs.copy()
        holding[0] = 0.8
        holding[8] = 0.1
        holding[9] = 0.9
        op, _stake = teacher_factors(holding, flat_calib, edge=0.04)
        self.assertEqual(op, OP_WAIT)
        op, _stake = teacher_factors(holding, Calibration(a=-0.5, b=1.0, c=0.0), edge=0.04)
        self.assertEqual(op, OP_SELL_YES)

    def test_isotonic_calibration_is_monotone_and_weighted(self):
        upcheap = market([0.1, 0.15, 0.2], outcome=1, mid="u")
        downcheap = market([0.1, 0.12, 0.15], outcome=0, mid="d")
        uprich = market([0.85, 0.9, 0.95], outcome=1, mid="r")
        downrich = market([0.8, 0.9, 0.92], outcome=0, mid="dr")
        calib = fit_isotonic_calibration([upcheap, downcheap, uprich, downrich], blend=0.5)
        self.assertIsInstance(calib, IsotonicCalibration)
        self.assertEqual(calib.n, 12)
        values = [calib.predict(p, 2.0) for p in [0.05, 0.2, 0.5, 0.8, 0.95]]
        self.assertEqual(values, sorted(values))
        self.assertTrue(all(0.001 <= value <= 0.999 for value in values))
        self.assertEqual(fit_isotonic_calibration([]).predict(0.5, 0.0), 0.5)
        payload = calib.to_dict()
        self.assertEqual(payload["type"], "isotonic")

    def test_teacher_respects_spread_stake_cap_and_exit_edge(self):
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = 0.5
        obs[8] = 1.0
        # Fair value 0.5498 vs ask 0.51 -> net edge 0.0398.
        calib = Calibration(a=0.2, b=1.0, c=0.0)
        self.assertEqual(
            teacher_factors(obs, calib, edge=0.06, half_spread=0.01)[0],
            OP_WAIT,
        )
        self.assertEqual(
            teacher_factors(obs, calib, edge=0.03, half_spread=0.01)[0],
            OP_BUY_YES,
        )
        op, stake = teacher_factors(
            obs, Calibration(a=1.0, b=1.0, c=0.0), edge=0.04, half_spread=0.01, max_stake=0.05
        )
        self.assertEqual(op, OP_BUY_YES)
        self.assertEqual(stake, 1)  # capped at 5% of wealth -> 5% stake bucket
        holding = obs.copy()
        holding[0] = 0.8
        holding[8] = 0.1
        holding[9] = 0.9
        # Fair 0.708, bid 0.79 -> negative edge 0.082; exit only past exit_edge.
        cheap_exit = Calibration(a=-0.5, b=1.0, c=0.0)
        self.assertEqual(
            teacher_factors(holding, cheap_exit, exit_edge=0.1)[0], OP_WAIT
        )
        self.assertEqual(
            teacher_factors(holding, cheap_exit, exit_edge=0.05)[0], OP_SELL_YES
        )

    def test_masked_bc_loss_is_finite_with_label_smoothing(self):
        from train_polymarket_mappo import masked_cross_entropy

        logits = torch.zeros(3, 5, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0, 0]] * 3, dtype=torch.float32)
        labels = torch.tensor([OP_WAIT, OP_BUY_YES, OP_WAIT])
        loss = masked_cross_entropy(logits, labels, mask, label_smoothing=0.05)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(all(-0.01 < value.item() < 3.0 for value in loss))
        loss.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 3]), 0.0)

    def test_factorized_policy_log_probs_match_and_masks_hold(self):
        torch.manual_seed(0)
        actor = PolicyActor(OBS_DIM, 16)
        obs = torch.randn(4, OBS_DIM)
        op_mask = torch.ones(4, 5)
        op_mask[:, 3:] = 0.0
        stake_mask = torch.ones(4, STAKE_BUCKETS)
        with torch.no_grad():
            op_logits, stake_logits = actor(obs)
            op, stake, flat, logp, _entropy = sample_factors(op_logits, stake_logits, op_mask, stake_mask)
            replay, _ = factor_log_probs(op_logits, stake_logits, op, stake, op_mask, stake_mask)
        self.assertTrue(torch.all(op < 3))
        self.assertTrue(torch.allclose(logp, replay, atol=1e-5))
        agent = {
            "vector": obs[0].numpy(),
            "opMask": [1, 1, 0, 1, 0],
            "stakeMask": [1] * STAKE_BUCKETS,
        }
        flat_choice = deterministic_action(actor, agent)
        chosen_op, _ = factors_from_flat(flat_choice)
        self.assertIn(chosen_op, (OP_WAIT, OP_BUY_YES, OP_SELL_YES))


if __name__ == "__main__":
    unittest.main()
