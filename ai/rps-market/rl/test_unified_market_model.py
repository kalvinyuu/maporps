from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research_breakout_upgrade import build_positions
from experiment_rps_pretrain_market import roc_auc
from unified_market_model import ARTIFACT_PATH, UnifiedMarketModel
from unify_market_model import promotion_checks

ROOT = Path(__file__).resolve().parents[1]


class UnifiedMarketModelTest(unittest.TestCase):
    def test_unified_artifact_keeps_only_promoted_components_active(self) -> None:
        artifact = json.loads(ARTIFACT_PATH.read_text())
        self.assertEqual(artifact["active_components"], ["commodity_breakout_24m"])
        self.assertFalse(artifact["promotion_checks"]["rps_gate_promoted"])
        self.assertFalse(artifact["promotion_checks"]["market_gate_random_promoted"])
        self.assertIsNone(artifact["inference"]["gate"])
        self.assertEqual(
            artifact["components"]["rps_pretrained_gate"]["status"],
            "rejected_transfer",
        )

    def test_unified_inference_matches_baseline_rule(self) -> None:
        rng = np.random.default_rng(11)
        index = pd.period_range("2018-01", periods=80, freq="M")
        close = pd.DataFrame(
            100.0 * np.cumprod(1.0 + rng.normal(0.004, 0.03, size=(80, 4)), axis=0),
            index=index,
            columns=["A", "B", "C", "D"],
        )
        expected = build_positions(close, mode="baseline", lookback=24)
        model = UnifiedMarketModel.load()
        actual = model.target_weights(close)
        pd.testing.assert_frame_equal(actual, expected)

    def test_promotion_gate_rejects_rps_when_etf_fails(self) -> None:
        results = {
            "baseline": {
                "futures_test": {"sharpe": 0.90},
                "etf_test": {"sharpe": 1.20},
            },
            "summary": {
                "random": {
                    "test_auc_mean": 0.54,
                    "etf_auc_mean": 0.53,
                    "futures_test_sharpe_mean": 1.0,
                    "etf_sharpe_mean": 1.25,
                },
                "rps": {
                    "test_auc_mean": 0.56,
                    "etf_auc_mean": 0.54,
                    "futures_test_sharpe_mean": 1.1,
                    "etf_sharpe_mean": 1.22,
                },
            },
        }
        checks = promotion_checks(results)
        self.assertFalse(checks["rps_gate_promoted"])
        self.assertTrue(checks["gates"]["rps_futures_auc_ge_0.55"])
        self.assertFalse(checks["gates"]["rps_etf_auc_ge_0.55"])


class RPSPretrainHelpersTest(unittest.TestCase):
    def test_auc_helper(self) -> None:
        self.assertAlmostEqual(
            roc_auc(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2])), 1.0
        )
        self.assertAlmostEqual(
            roc_auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5
        )


if __name__ == "__main__":
    unittest.main()
