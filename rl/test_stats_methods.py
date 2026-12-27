"""Unit tests for the Math / Stats evaluation branch."""
from __future__ import annotations

import math
import sys
import unittest

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from stats_methods import (  # noqa: E402
    bootstrap_ci,
    calibration,
    monte_carlo,
    seed_gate,
    survivorship_gap,
    summarize,
    tail_risk,
)


class StatsMethodsTest(unittest.TestCase):
    def test_summarize(self) -> None:
        s = summarize([1, 2, 3, 4])
        self.assertEqual(s["n"], 4.0)
        self.assertEqual(s["mean"], 2.5)
        self.assertEqual(s["median"], 2.5)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["max"], 4.0)
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([1.0, float("nan")])

    def test_bootstrap_ci_deterministic_and_brackets_point(self) -> None:
        vals = [10.0, 12.0, 11.0, 9.0, 13.0]
        lo1, hi1 = bootstrap_ci(vals, n=500, seed=7)
        lo2, hi2 = bootstrap_ci(vals, n=500, seed=7)
        self.assertEqual((lo1, hi1), (lo2, hi2))
        self.assertLessEqual(lo1, 11.0)
        self.assertGreaterEqual(hi1, 11.0)
        self.assertLessEqual(lo1, hi1)

    def test_seed_gate_reproduces_real_experiment_verdicts(self) -> None:
        scheduler = seed_gate(8.26, [7.07, 7.58, 7.86, 8.72, 8.73])
        self.assertEqual(scheduler["wins"], 2)
        self.assertEqual(scheduler["total"], 5)
        self.assertFalse(scheduler["passed"])

        pacing = seed_gate(-7.19, [-0.09, 0.87, 3.42, 3.84, 4.04])
        self.assertEqual(pacing["wins"], 5)
        self.assertTrue(pacing["passed"])

    def test_survivorship_gap(self) -> None:
        gap = survivorship_gap([0.365], [0.130])
        self.assertAlmostEqual(gap["gap_pp"], 23.5, places=6)
        self.assertTrue(gap["bias_detected"])
        self.assertFalse(survivorship_gap([0.10], [0.09])["bias_detected"])

    def test_calibration_perfect_vs_uniform(self) -> None:
        perfect = calibration([0.2, 0.8, 0.9, 0.1], [0, 1, 1, 0])
        self.assertLess(perfect["logloss"], 0.25)
        self.assertLess(perfect["brier"], 0.05)
        self.assertGreaterEqual(perfect["ece"], 0.0)
        uniform = calibration([0.5, 0.5, 0.5, 0.5], [0, 1, 1, 0])
        self.assertAlmostEqual(uniform["logloss"], math.log(2), places=6)
        self.assertAlmostEqual(uniform["brier"], 0.25, places=6)
        with self.assertRaises(ValueError):
            calibration([0.0, 0.5], [0, 1])

    def test_tail_risk(self) -> None:
        t = tail_risk([-100, -20, -10, 0, 10, 20, 30, 40, 50, 60], q=0.2)
        self.assertEqual(t["worst"], -100.0)
        self.assertAlmostEqual(t["p10"], -28.0, places=6)
        self.assertAlmostEqual(t["cvar"], (-100 + -20) / 2, places=6)
        self.assertEqual(tail_risk([1, 2, 3], q=0.05)["cvar"], 1.0)

    def test_monte_carlo(self) -> None:
        r1 = monte_carlo([1.0, 2.0, 3.0, 4.0], draws=400, seed=3)
        r2 = monte_carlo([1.0, 2.0, 3.0, 4.0], draws=400, seed=3)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["point"], 2.5)
        self.assertLessEqual(r1["ci_low"], r1["point"])
        self.assertGreaterEqual(r1["ci_high"], r1["point"])
        self.assertGreaterEqual(r1["prob_positive"], 0.99)


if __name__ == "__main__":
    unittest.main()
