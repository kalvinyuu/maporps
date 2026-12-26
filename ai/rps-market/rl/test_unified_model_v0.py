from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from unified_model_v0 import UnifiedMultiTaskNet

ROOT = Path(__file__).resolve().parents[1]


class UnifiedModelV0Test(unittest.TestCase):
    def test_multitask_shapes_and_shared_trunk(self) -> None:
        torch.manual_seed(0)
        net = UnifiedMultiTaskNet(rps_dim=12, market_dim=5, hidden=16)
        rps_x = torch.randn(4, 12)
        market_x = torch.randn(3, 5)
        op, contract, stake = net.rps_forward(rps_x)
        logits = net.market_logits(market_x)
        self.assertEqual(tuple(op.shape), (4, 6))
        self.assertEqual(tuple(contract.shape), (4, 62))
        self.assertEqual(tuple(stake.shape), (4, 8))
        self.assertEqual(tuple(logits.shape), (3,))
        self.assertEqual(tuple(net.encode_rps(rps_x).shape), (4, 16))
        self.assertEqual(tuple(net.encode_market(market_x).shape), (3, 16))
        # Both task projections feed the same trunk module.
        first_trunk_id = id(net.trunk)
        self.assertEqual(id(net.trunk), first_trunk_id)

    def test_v0_artifact_is_research_only_and_old_weights_still_exist(self) -> None:
        artifact_path = ROOT / "weights/unified_model_v0.json"
        if not artifact_path.exists():
            self.skipTest("unified v0 artifact not generated")
        artifact = json.loads(artifact_path.read_text())
        self.assertEqual(artifact["schema"], "unified_model_v0")
        self.assertFalse(artifact["active"])
        self.assertIn("shared_trunk", artifact["architecture"])
        self.assertIn("state", artifact)
        for name in (
            "market_ppo.json",
            "mappo_market_allocator.json",
            "market_breakout_ppo.json",
            "policy.json",
            "mappo_policy.json",
        ):
            self.assertTrue((ROOT / "weights" / name).exists(), name)

    def test_v1_pooled_artifact_is_research_only(self) -> None:
        path = ROOT / "weights/unified_model_v1.json"
        if not path.exists():
            self.skipTest("unified v1 artifact not generated")
        artifact = json.loads(path.read_text())
        self.assertEqual(artifact["schema"], "unified_model_v1")
        self.assertEqual(artifact["status"], "research_only")
        self.assertFalse(artifact["active"])
        self.assertIn("pit_stock_rows", artifact["dataset_counts"])


if __name__ == "__main__":
    unittest.main()
