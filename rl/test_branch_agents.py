"""Tests for the named Math / Stats core agents."""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from branch_agents import AGENTS, run  # noqa: E402


class BranchAgentsTest(unittest.TestCase):
    def test_five_core_agents_and_roles(self) -> None:
        self.assertEqual(set(AGENTS), {"Ezra", "Maya", "Milo", "Amina", "Zara"})
        self.assertEqual(
            {a["role"] for a in AGENTS.values()},
            {"Auditor", "Verifier", "Teacher", "Researcher", "Publisher"},
        )

    def test_ezra_audits_survivorship_and_tail(self) -> None:
        out = run("Ezra", {"biased": [0.365], "pit": [0.130], "values": [-100, -20, 0, 10]})
        self.assertTrue(out["reject"])
        self.assertAlmostEqual(out["survivorship"]["gap_pp"], 23.5, places=6)
        self.assertEqual(out["tail"]["worst"], -100.0)

    def test_maya_verifies_real_scheduler_and_pacing_verdicts(self) -> None:
        self.assertFalse(
            run("Maya", {"baseline": 8.26, "candidates": [7.07, 7.58, 7.86, 8.72, 8.73]})["passed"]
        )
        self.assertTrue(
            run("Maya", {"baseline": -7.19, "candidates": [-0.09, 0.87, 3.42, 3.84, 4.04]})["passed"]
        )

    def test_milo_teaches_ci_and_monte_carlo(self) -> None:
        out = run("Milo", {"values": [1.0, 2.0, 3.0, 4.0], "seed": 3})
        self.assertLessEqual(out["ci"][0], out["ci"][1])
        self.assertEqual(out["monte_carlo"]["point"], 2.5)

    def test_amina_calibrates(self) -> None:
        out = run("Amina", {"probs": [0.2, 0.8, 0.9, 0.1], "outcomes": [0, 1, 1, 0]})
        self.assertLess(out["calibration"]["brier"], 0.05)

    def test_zara_publishes(self) -> None:
        out = run("Zara", {"verdict": "partial", "evidence": "gate.json", "limitations": ["5 seeds"]})
        self.assertEqual(out["verdict"], "partial")

    def test_unknown_agent(self) -> None:
        with self.assertRaises(KeyError):
            run("Nobody", {})


if __name__ == "__main__":
    unittest.main()
