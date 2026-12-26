import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pacing_env import OP_SEND, OP_WAIT, OBS_DIM, STAKE_BUCKETS, PacingEnv  # noqa: E402


def rollout(seed):
    env = PacingEnv(seed=seed)
    state = env.reset()
    trace = []
    steps = 0
    while True:
        ops = [OP_SEND] * env.config.seats
        stakes = [3] * env.config.seats
        state = env.step(ops, stakes)
        trace.append((list(state["rewards"]), [a["vector"].tolist() for a in state["agents"]]))
        steps += 1
        if state["done"]:
            break
    return trace, steps


class PacingEnvTest(unittest.TestCase):
    def test_obs_shape_and_masks(self):
        env = PacingEnv(seed=1)
        state = env.reset()
        for agent in state["agents"]:
            self.assertEqual(len(agent["vector"]), OBS_DIM)
            self.assertEqual(len(agent["opMask"]), 2)
            self.assertEqual(len(agent["stakeMask"]), STAKE_BUCKETS)
            self.assertTrue(all(0 <= v <= 3 for v in agent["vector"]))

    def test_deterministic_and_terminates(self):
        trace_a, steps_a = rollout(5)
        trace_b, steps_b = rollout(5)
        self.assertEqual(steps_a, PacingEnv().config.episode_len)
        self.assertEqual(steps_a, steps_b)
        self.assertEqual(trace_a, trace_b)

    def test_wait_on_empty_queue_is_noop(self):
        env = PacingEnv(seed=2)
        state = env.reset()
        for mb in env.mailboxes:
            mb.queue = 0
        state = env.state([0.0] * env.config.seats, False)
        for agent in state["agents"]:
            self.assertEqual(agent["opMask"][OP_SEND], 0)
            self.assertEqual(agent["opMask"][OP_WAIT], 1)


if __name__ == "__main__":
    unittest.main()
