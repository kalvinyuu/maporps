from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from fetch_futures_daily import parse_stoxx_v2tx
from phidias_eval import (
    INSTRUMENTS,
    START_EQUITY,
    CostModel,
    Strategy,
    build_breakout_signal,
    build_mr_signal,
    compute_rsi,
    cycle_eligible,
    funded_floor,
    simulate,
    simulate_funded_attempt,
    simulate_funded_monthly,
    size_targets,
)


def synthetic_arrays(es_close: list[float]) -> dict:
    n = len(es_close)
    arrays = {
        "open": {},
        "close": {},
        "vol": {},
        "signals": {"trend_lf": {}, "mr_none": {}},
        "v2tx_pct": np.full(n, 0.5),
    }
    for symbol in INSTRUMENTS:
        if symbol == "ES":
            closes = np.array(es_close, dtype=float)
        else:
            closes = np.full(n, 100.0)
        opens = np.concatenate([[closes[0]], closes[:-1]])
        arrays["open"][symbol] = opens
        arrays["close"][symbol] = closes
        arrays["vol"][symbol] = np.full(n, 0.2)
        arrays["signals"]["trend_lf"][symbol] = (
            np.ones(n) if symbol == "ES" else np.zeros(n)
        )
        arrays["signals"]["mr_none"][symbol] = np.zeros(n)
    return arrays


class PhidiasEvalTest(unittest.TestCase):
    def test_parse_v2tx(self):
        text = (
            "Date;Symbol;Indexvalue\n"
            "04.01.1999;V2TX;18.2033\n"
            "05.01.1999;V2TX;29.6912\n"
            "06.01.1999;OTHER;99\n"
        )
        rows = parse_stoxx_v2tx(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["date"], "1999-01-04")
        self.assertAlmostEqual(rows[1]["close"], 29.6912)

    def test_size_targets_caps_and_is_integer(self):
        arrays = synthetic_arrays([100.0, 100.0])
        for symbol in INSTRUMENTS:
            arrays["signals"]["trend_lf"][symbol] = np.ones(2)
        strategy = Strategy("all_in", (("trend_lf", 1.0),), target_vol=100.0)
        targets = size_targets(arrays, strategy, 0, START_EQUITY)
        self.assertTrue(all(isinstance(value, int) for value in targets.values()))
        self.assertLessEqual(sum(abs(value) for value in targets.values()), 170)
        self.assertGreater(sum(abs(value) for value in targets.values()), 0)
        # Sizing at day 0 must not depend on day 1 prices (no lookahead).
        changed = synthetic_arrays([100.0, 500.0])
        for symbol in INSTRUMENTS:
            changed["signals"]["trend_lf"][symbol] = np.ones(2)
        self.assertEqual(targets, size_targets(changed, strategy, 0, START_EQUITY))

    def test_eval_target_pass_and_trailing_drawdown_fail(self):
        # One micro ES at $5/pt: +20 pts/day -> +$100/day, target +$9000.
        rising = synthetic_arrays([100.0 + 20.0 * day for day in range(120)])
        strategy = Strategy("sized", (("trend_lf", 1.0),), target_vol=1000.0 / 150000.0)
        result = simulate(rising, strategy, 0, len(rising["open"]["ES"]), rules=True)
        self.assertEqual(result["status"], "pass")
        self.assertGreaterEqual(result["final_equity"], START_EQUITY + 9000.0 - 1e-6)
        self.assertEqual(result["max_drawdown"], 0.0)

        # -100 pts/day -> -$500/day -> EOD trailing breach after 9 days.
        falling = synthetic_arrays([100.0 - 100.0 * day for day in range(30)])
        result_fail = simulate(falling, strategy, 0, len(falling["open"]["ES"]), rules=True)
        self.assertEqual(result_fail["status"], "fail")
        self.assertLessEqual(result_fail["days"], 10)
        self.assertLessEqual(result_fail["final_equity"], START_EQUITY - 4500.0 + 1e-6)

    def test_simulate_costs_reduce_equity_when_flat_price(self):
        flat = synthetic_arrays([100.0] * 10)
        strategy = Strategy("tiny", (("trend_lf", 1.0),), target_vol=100.0 / 150000.0)
        result = simulate(flat, strategy, 0, len(flat["open"]["ES"]), rules=False)
        self.assertLess(result["final_equity"], START_EQUITY)

    def test_funded_floor_and_consistency_rules(self):
        self.assertEqual(funded_floor(150_000.0), 145_500.0)
        self.assertEqual(funded_floor(154_600.0), 150_100.0)
        self.assertEqual(funded_floor(170_000.0), 150_100.0)
        self.assertTrue(cycle_eligible(1500.0, 450.0, 1125.0))
        self.assertFalse(cycle_eligible(1500.0, 500.0, 1125.0))  # best day > 30%
        self.assertFalse(cycle_eligible(900.0, 100.0, 1125.0))  # below target

    def test_funded_attempt_pays_and_busts(self):
        rising = synthetic_arrays([100.0 + 20.0 * day for day in range(80)])
        strategy = Strategy("sized", (("trend_lf", 1.0),), target_vol=1000.0 / 150000.0)
        paid = simulate_funded_attempt(rising, strategy, 0, 80, target_frac=0.0075)
        self.assertEqual(paid["status"], "survived")
        self.assertGreater(paid["payout_count"], 0)
        self.assertGreater(paid["gross_payout"], 0.0)

        falling = synthetic_arrays([100.0 - 100.0 * day for day in range(30)])
        busted = simulate_funded_attempt(falling, strategy, 0, 30, target_frac=0.0075)
        self.assertEqual(busted["status"], "bust")
        self.assertEqual(busted["payout_count"], 0)

    def test_funded_monthly_goal_tracks_good_months_and_busts(self):
        rising = synthetic_arrays([100.0 + 20.0 * day for day in range(120)])
        strategy = Strategy("sized", (("trend_lf", 1.0),), target_vol=1000.0 / 150000.0)
        result = simulate_funded_monthly(rising, strategy, 0, 120, monthly_target_frac=0.0075)
        self.assertEqual(result["status"], "survived")
        self.assertGreater(result["good_months"], 0)
        self.assertGreaterEqual(result["payout_count"], 1)
        self.assertGreater(result["total_payout"], 0.0)
        falling = synthetic_arrays([100.0 - 100.0 * day for day in range(30)])
        busted = simulate_funded_monthly(falling, strategy, 0, 30, monthly_target_frac=0.0075)
        self.assertEqual(busted["status"], "bust")

    def test_fixed_sizing_ignores_vol_and_caps_per_instrument(self):
        arrays = synthetic_arrays([100.0, 100.0])
        arrays["signals"]["mr_none"]["ES"] = np.ones(2)
        arrays["signals"]["trend_lf"]["NQ"] = np.ones(2)
        strategy = Strategy(
            "fixed",
            (("trend_lf", 0.5), ("mr_none", 0.5)),
            universe=("ES", "NQ"),
            sizing="fixed",
            contracts_per_signal=2,
        )
        targets = size_targets(arrays, strategy, 0, START_EQUITY)
        self.assertEqual(targets["ES"], 2)
        self.assertEqual(targets["NQ"], 2)
        self.assertEqual(targets["GC"], 0)

    def test_fixed_cap_ranks_strongest_signals_and_throttles(self):
        arrays = synthetic_arrays([100.0, 100.0])
        arrays["signals"]["trend_lf"]["ES"] = np.ones(2)
        arrays["signals"]["trend_lf"]["NQ"] = np.ones(2)
        arrays["signals"]["trend_lf"]["GC"] = np.ones(2)
        arrays["strength"] = {
            "trend_lf": {
                "ES": np.array([0.2, 0.2]),
                "NQ": np.array([0.5, 0.5]),
                "GC": np.array([0.1, 0.1]),
            }
        }
        strategy = Strategy(
            "cap",
            (("trend_lf", 1.0),),
            sizing="fixed_cap",
            max_total_contracts=2,
            universe=("ES", "NQ", "GC"),
        )
        targets = size_targets(arrays, strategy, 0, START_EQUITY)
        self.assertEqual(targets["NQ"], 1)
        self.assertEqual(targets["ES"], 1)
        self.assertEqual(targets["GC"], 0)
        throttled = size_targets(arrays, strategy, 0, START_EQUITY, risk_scale=0.5)
        self.assertEqual(sum(abs(v) for v in throttled.values()), 1)
        from phidias_eval import strategy_risk_scale

        self.assertEqual(strategy_risk_scale(Strategy("t", (("trend_lf", 1.0),), dd_throttle=2500.0), 149000.0, 150000.0), 0.6)

    def test_breakout_signal_hysteresis(self):
        close = pd.Series([10, 11, 12, 13, 12.5, 11, 9, 8, 10, 12])
        high = close + 0.1
        low = close - 0.1
        signal = build_breakout_signal(close, high, low, entry_window=3, exit_window=2)
        self.assertEqual(signal[3], 1.0)
        self.assertEqual(signal[5], 0.0)
        self.assertTrue(set(np.unique(signal)).issubset({0.0, 1.0}))

    def test_mean_reversion_entry_and_exit_rules(self):
        close = pd.Series([10.0] * 8)
        sma = pd.Series([5.0] * 8)
        rsi = pd.Series([20.0, 5.0, 70.0, 80.0, 50.0, 50.0, 50.0, 50.0])
        signal = build_mr_signal(close, rsi, sma, max_hold=2)
        self.assertEqual(signal[1], 1.0)
        self.assertEqual(signal[2], 0.0)
        # Entry blocked when the filter is false.
        blocked = build_mr_signal(close, rsi, sma, filter_ok=np.zeros(8))
        self.assertEqual(blocked.sum(), 0.0)
        rsi2 = compute_rsi(pd.Series([10.0, 11.0, 10.0, 11.0, 10.5]))
        self.assertGreater(float(rsi2.iloc[-1]), 0.0)
        self.assertLess(float(rsi2.iloc[-1]), 100.0)
        self.assertTrue(math.isfinite(float(rsi2.iloc[-1])))


if __name__ == "__main__":
    unittest.main()
