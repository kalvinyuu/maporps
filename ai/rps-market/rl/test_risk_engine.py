from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from risk_engine import RiskLimits, apply_risk_limits, explain_trade


def _history(vol: float = 0.02, months: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    index = pd.period_range("2020-01", periods=months, freq="M")
    returns = rng.normal(0.004, vol, size=(months, 3))
    return pd.DataFrame(
        returns, index=index, columns=["commodity", "stocks", "crypto"]
    )


class RiskEngineTest(unittest.TestCase):
    def test_crypto_cap_and_circuit_breaker(self) -> None:
        history = _history(0.001)
        limits = RiskLimits(
            target_vol=10.0,
            cvar_limit=10.0,
            max_sleeve_weight=1.0,
            max_drawdown_budget=10.0,
            max_gross=10.0,
        )
        decision = apply_risk_limits(
            {"commodity": 0.0, "stocks": 0.0, "crypto": 0.5},
            history,
            None,
            0.0,
            limits,
        )
        self.assertAlmostEqual(float(decision.weights["crypto"]), 0.10)
        self.assertAlmostEqual(float(decision.weights.sum()), 0.5)
        tripped = apply_risk_limits(
            {"commodity": 0.2, "stocks": 0.2, "crypto": 0.1},
            history,
            None,
            -0.25,
            RiskLimits(max_drawdown_budget=0.20),
        )
        self.assertTrue(tripped.circuit_breaker)
        self.assertEqual(float(tripped.weights.sum()), 0.0)

    def test_vol_and_cvar_guardrails_scale_down(self) -> None:
        months = 36
        index = pd.period_range("2020-01", periods=months, freq="M")
        pattern = np.tile([0.09, -0.09], months // 2)
        history = pd.DataFrame(
            {"commodity": pattern, "stocks": pattern, "crypto": pattern},
            index=index,
        )
        decision = apply_risk_limits(
            {"commodity": 0.4, "stocks": 0.4, "crypto": 0.1},
            history,
            None,
            0.0,
            RiskLimits(),
        )
        names = {item["guardrail"] for item in decision.interventions}
        self.assertTrue({"vol_target", "cvar_cap"} & names)
        self.assertLess(float(decision.weights.sum()), 0.9)

    def test_explain_trade_has_plain_english_reason(self) -> None:
        limits = RiskLimits(
            target_vol=10.0,
            cvar_limit=10.0,
            max_sleeve_weight=1.0,
            max_drawdown_budget=10.0,
            max_gross=10.0,
        )
        history = _history(0.001)
        decision = apply_risk_limits(
            {"commodity": 0.3, "stocks": 0.1, "crypto": 0.1},
            history,
            {"commodity": 0.1, "stocks": 0.1, "crypto": 0.1},
            0.0,
            limits,
        )
        reasons = explain_trade(
            {"commodity": 0.1, "stocks": 0.1, "crypto": 0.1},
            decision,
            {
                "commodity": {"ret_12": 0.25, "vol_12": 0.18},
                "stocks": {"ret_12": 0.1, "vol_12": 0.2},
                "crypto": {"ret_12": 0.0, "vol_12": 0.4},
            },
            "risk_on",
        )
        self.assertEqual(len(reasons), 1)
        self.assertIn("commodity added", reasons[0])
        self.assertIn("trend", reasons[0])


if __name__ == "__main__":
    unittest.main()
