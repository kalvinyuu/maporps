from __future__ import annotations

import unittest

import torch

from rl_common import BUY_BASE, OP_BUY, STAKE_BUCKETS, factors_from_flat
from train_rps_personality import RpsPersonaSkillNet, remap_action


class RpsPersonalityTest(unittest.TestCase):
    def test_remap_uses_persona_extreme_allowed_stake(self) -> None:
        action = BUY_BASE + 3 * STAKE_BUCKETS + 2
        mask = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        cons = remap_action(action, "conservative", mask)
        bal = remap_action(action, "balanced", mask)
        aggr = remap_action(action, "aggressive", mask)
        self.assertEqual(factors_from_flat(cons)[2], 2)
        self.assertEqual(factors_from_flat(bal)[2], 2)
        self.assertEqual(factors_from_flat(aggr)[2], 5)
        self.assertEqual(factors_from_flat(cons)[0], OP_BUY)

    def test_persona_skill_network_shapes(self) -> None:
        net = RpsPersonaSkillNet(obs_dim=12, hidden=8, emb=4)
        x = torch.randn(5, 12)
        p = torch.tensor([0, 1, 2, 0, 1])
        s = torch.tensor([0, 1, 2, 2, 0])
        op, contract, stake = net(x, p, s)
        self.assertEqual(tuple(op.shape), (5, 6))
        self.assertEqual(tuple(contract.shape), (5, 62))
        self.assertEqual(tuple(stake.shape), (5, 8))
        self.assertEqual(tuple(net.persona_emb.weight.shape), (3, 4))
        self.assertEqual(tuple(net.skill_emb.weight.shape), (3, 4))

    def test_persona_agent_value_output(self) -> None:
        from train_rps_personality_rl import PersonaAgent

        agent = PersonaAgent(obs_dim=12, hidden=8, emb=4)
        x = torch.randn(3, 12)
        p = torch.tensor([0, 1, 2])
        s = torch.tensor([0, 1, 2])
        op, contract, stake, value = agent(x, p, s)
        self.assertEqual(tuple(op.shape), (3, 6))
        self.assertEqual(tuple(contract.shape), (3, 62))
        self.assertEqual(tuple(stake.shape), (3, 8))
        self.assertEqual(tuple(value.shape), (3,))


if __name__ == "__main__":
    unittest.main()
