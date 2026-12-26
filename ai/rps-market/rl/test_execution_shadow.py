from __future__ import annotations

import unittest

from execution_baselines import BookSnapshot, ParentOrder, run_immediate_market
from execution_shadow import compare, record_from_report


class ExecutionShadowTest(unittest.TestCase):
    def test_compare_expected_vs_observed(self):
        snaps = [BookSnapshot(ts_ms=1, bid=0.49, ask=0.51, bid_size=100, ask_size=100)]
        report = run_immediate_market(ParentOrder(side='buy', quantity=50), snaps, fee_bps=0.0)
        rec = record_from_report(
            ts_ms=1, market='demo', report=report,
            observed_qty=48.0, observed_avg_price=0.515, observed_fees=0.01,
            note='partial fill + slippage'
        )
        out = compare([rec])
        self.assertEqual(out['n'], 1)
        self.assertAlmostEqual(out['avg_qty_error'], -2.0)
        # (0.515-0.51)/0.51*10000
        self.assertAlmostEqual(out['avg_price_error_bps'], 98.0392156862745, places=5)

    def test_empty(self):
        self.assertEqual(compare([])['n'], 0)


if __name__ == '__main__':
    unittest.main()
