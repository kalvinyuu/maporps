from __future__ import annotations

import unittest

from build_dashboard import audit_core, risk_overlay, strategy_registry


class DashboardTest(unittest.TestCase):
    def test_risk_overlay_flags_crypto_cap_breach(self) -> None:
        latest = {
            "weights": {"commodity": 0.3, "stocks": 0.3, "crypto": 0.2},
            "cash": 0.2,
        }
        mappo = {"test": {"max_drawdown": -0.12}}
        marks = {
            "ledgers": {
                "commodity": {
                    "nav": 1.0,
                    "positions": 0,
                    "reconciliation_errors": [],
                }
            }
        }
        risk = risk_overlay(latest, mappo, marks)
        self.assertFalse(risk["ok"])
        self.assertTrue(any("Crypto" in item["name"] for item in risk["alerts"]))

        latest["weights"]["crypto"] = 0.1
        latest["weights"]["commodity"] = 0.4
        ok = risk_overlay(latest, mappo, marks)
        self.assertTrue(ok["ok"])

    def test_registry_contains_active_and_rejected_badges(self) -> None:
        registry = strategy_registry({}, {}, {})
        statuses = {item["status"] for item in registry}
        self.assertIn("active_paper", statuses)
        self.assertIn("rejected", statuses)
        self.assertTrue(all(item["badges"] for item in registry))

    def test_audit_core_detects_survivorship_gap_and_graveyard(self) -> None:
        pit = {
            "member_month_coverage_pct": 94.8,
            "results": {
                "survivor_top20": {"cagr": 0.365},
                "pit_top20_missing_zero": {"cagr": 0.1304},
            },
        }
        registry = strategy_registry({}, {}, {})
        audit = audit_core({}, pit, {}, registry)
        self.assertTrue(audit["survivorship_bias_detected"])
        self.assertGreater(audit["bias_gap_cagr"], 0.2)
        self.assertGreaterEqual(audit["rejected_count"], 5)
        self.assertTrue(audit["graveyard"])


if __name__ == "__main__":
    unittest.main()
