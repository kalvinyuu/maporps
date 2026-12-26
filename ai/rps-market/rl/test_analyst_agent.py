from __future__ import annotations

import unittest

from analyst_agent import analyze_payload, render_brief


class AnalystAgentTest(unittest.TestCase):
    def test_agent_flags_anomalies_and_renders_brief(self) -> None:
        payload = {
            "latest": {
                "as_of": "2026-10",
                "regime": {
                    "regime": "mixed",
                    "confidence": 0.5,
                    "breadth_12m": 0.67,
                    "avg_corr_12m": 0.05,
                },
                "weights": {"commodity": 0.1, "stocks": 0.1, "crypto": 0.1},
                "cash": 0.7,
                "reason": "mixed regime",
                "sleeves": {},
            },
            "risk_overlay": {"ok": True, "alerts": [], "checks": []},
            "paper_ledgers": [],
            "strategies": [],
            "audit": {
                "survivorship_bias_detected": True,
                "headline": "PIT gap detected",
                "bias_gap_cagr": 0.235,
                "member_month_coverage_pct": 94.8,
                "rejected_count": 6,
                "gates": [],
            },
            "headline_metrics": {
                "mappo_test": {"cagr": 0.19},
                "teacher_test": {"cagr": 0.32},
            },
            "risk_engine": {"intervention_counts": {"vol_target": 2}, "latest": {}},
        }
        report = analyze_payload(payload)
        codes = {item["code"] for item in report["anomalies"]}
        self.assertIn("crypto_cap_binding", codes)
        self.assertIn("high_cash", codes)
        self.assertIn("survivorship_bias_detected", codes)
        self.assertTrue(report["tldr"])
        brief = render_brief(report, payload)
        self.assertIn("Analyst Brief", brief)
        self.assertIn("Self-audit core", brief)
        self.assertIn("Anomalies", brief)


if __name__ == "__main__":
    unittest.main()
