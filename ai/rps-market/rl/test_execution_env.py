import unittest
from execution_baselines import BookSnapshot
from execution_env import ExecutionEnv, ExecEnvConfig

def snaps(n=6):
    return [BookSnapshot(ts_ms=i,bid=0.49,ask=0.51,bid_size=1000,ask_size=1000) for i in range(n)]

class ExecutionEnvTest(unittest.TestCase):
    def test_market_slices_complete(self):
        env=ExecutionEnv(snaps(), ExecEnvConfig(side='buy', quantity=100, fee_bps=0.0))
        obs=env.reset(); done=False
        while not done:
            obs,r,done,info=env.step(1)
        rep=env.report()
        self.assertAlmostEqual(rep.filled_qty,100.0)
        self.assertAlmostEqual(rep.shortfall_bps,200.0,places=3)

    def test_wait_then_terminal_mop_up(self):
        env=ExecutionEnv(snaps(), ExecEnvConfig(side='buy', quantity=100, fee_bps=0.0))
        env.reset(); done=False
        while not done:
            _,r,done,info=env.step(0)
        rep=env.report()
        self.assertGreater(rep.filled_qty,0.0) # terminal mop up
        self.assertLessEqual(rep.filled_qty,100.0)

if __name__=='__main__': unittest.main()
