from __future__ import annotations

import datetime
import unittest

import numpy as np

from market_env import RewardConfig
from polymarket_env import (
    OP_BUY_YES,
    STAKE_BUCKETS,
    PolymarketConfig,
    PolymarketEnv,
    fit_isotonic_calibration,
    flat_action,
)
from validate_polymarket import (
    cluster_bootstrap,
    per_market_config,
    quarter_key,
    quarter_start_ts,
    run_per_market,
    summarize_records,
    walk_forward_splits,
)

BASE_TEACHER = {
    "edge": 0.09,
    "half_spread": 0.01,
    "exit_edge": 0.02,
    "max_stake": 0.3,
    "kelly_fraction": 0.5,
}


def ts_of(year: int, month: int, day: int) -> float:
    return datetime.datetime(
        year, month, day, tzinfo=datetime.timezone.utc
    ).timestamp()


def market_at(resolved_ts: float, prices: list[float], outcome: int, mid: str):
    history = [[resolved_ts - (len(prices) - 1 - i) * 86400, price] for i, price in enumerate(prices)]
    return {
        "id": mid,
        "question": mid,
        "outcome": outcome,
        "volume": 100000.0,
        "eventSlug": f"event-{mid}",
        "history": history,
    }


class TradeLogTest(unittest.TestCase):
    def test_trade_log_records_entries_and_clears_on_reset(self):
        market = market_at(ts_of(2025, 6, 1), [0.5, 0.5, 0.5], 1, "m")
        env = PolymarketEnv(
            [market],
            PolymarketConfig(
                seats=1,
                half_spread=0.0,
                impact_coef=0.0,
                reward=RewardConfig(downside_coef=0.0, drawdown_coef=0.0, ruin_penalty=0.0),
            ),
        )
        env.reset(market_index=0)
        env.step([flat_action(OP_BUY_YES, STAKE_BUCKETS - 1)])
        self.assertEqual(len(env.trade_log), 1)
        entry = env.trade_log[0]
        self.assertEqual(entry["op"], OP_BUY_YES)
        self.assertEqual(entry["stake"], STAKE_BUCKETS - 1)
        self.assertEqual(entry["price"], 0.5)
        self.assertEqual(entry["days_left"], 2)
        self.assertEqual(entry["index"], 0)
        env.reset(market_index=0)
        self.assertEqual(env.trade_log, [])


class ValidatePolymarketTest(unittest.TestCase):
    def test_quarter_helpers(self):
        self.assertEqual(quarter_key(ts_of(2025, 2, 15)), "2025Q1")
        self.assertEqual(quarter_key(ts_of(2025, 4, 1)), "2025Q2")
        self.assertEqual(quarter_start_ts(ts_of(2025, 5, 20)), ts_of(2025, 4, 1))

    def test_walk_forward_splits_only_use_earlier_resolutions(self):
        markets = [
            market_at(ts_of(2025, 1, 10), [0.5, 0.5], 1, "a"),
            market_at(ts_of(2025, 1, 20), [0.5, 0.5], 0, "b"),
            market_at(ts_of(2025, 2, 10), [0.5, 0.5], 1, "c"),
            market_at(ts_of(2025, 4, 10), [0.5, 0.5], 1, "d"),
            market_at(ts_of(2025, 4, 20), [0.5, 0.5], 0, "e"),
            market_at(ts_of(2025, 7, 10), [0.5, 0.5], 1, "f"),
        ]
        splits = walk_forward_splits(markets, min_train=3, min_test=2)
        self.assertEqual([split["quarter"] for split in splits], ["2025Q2"])
        split = splits[0]
        self.assertEqual({m["id"] for m in split["train"]}, {"a", "b", "c"})
        self.assertEqual({m["id"] for m in split["test"]}, {"d", "e"})
        start = ts_of(2025, 4, 1)
        self.assertTrue(all(m["history"][-1][0] < start for m in split["train"]))
        self.assertTrue(all(m["history"][-1][0] >= start for m in split["test"]))

    def test_run_per_market_is_independent_and_no_trade_is_flat(self):
        markets = [
            market_at(ts_of(2025, 6, 10), [0.5, 0.5, 0.5], 1, "x"),
            market_at(ts_of(2025, 6, 12), [0.4, 0.4, 0.4], 0, "y"),
        ]
        calibration = fit_isotonic_calibration([])
        records = run_per_market(
            None, markets, per_market_config(0.01, 0.0), calibration, BASE_TEACHER, "no_trade"
        )
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["log"], 0.0)
            self.assertEqual(record["ret"], 0.0)
            self.assertFalse(record["traded"])
            self.assertEqual(record["event"], f"event-{record['id']}")

    def test_cluster_bootstrap_and_summary_are_finite(self):
        records = [
            {"event": "e1", "log": 0.1, "ret": 0.1, "traded": True},
            {"event": "e1", "log": 0.4, "ret": 0.4, "traded": True},
            {"event": "e2", "log": -0.2, "ret": -0.2, "traded": True},
            {"event": "e3", "log": 0.0, "ret": 0.0, "traded": False},
        ]
        boot = cluster_bootstrap(records, "log", n_boot=500, seed=0)
        self.assertEqual(boot["n_clusters"], 3)
        self.assertAlmostEqual(boot["mean"], 0.075, places=9)
        self.assertLessEqual(boot["ci95"][0], boot["mean"])
        self.assertGreaterEqual(boot["ci95"][1], boot["mean"])
        summary = summarize_records(records, n_boot=200, seed=0)
        self.assertEqual(summary["n_markets"], 4)
        self.assertEqual(summary["n_clusters"], 3)
        self.assertAlmostEqual(summary["traded_frac"], 0.75)
        self.assertTrue(np.isfinite(summary["mean_log"]))


if __name__ == "__main__":
    unittest.main()
