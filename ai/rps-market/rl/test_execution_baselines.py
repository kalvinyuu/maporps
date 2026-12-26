from __future__ import annotations

import unittest

from execution_baselines import (
    BookSnapshot,
    ParentOrder,
    run_immediate_market,
    run_limit_then_market,
    run_twap_market,
)


def flat_book(n=10, bid=0.49, ask=0.51, size=100.0):
    return [
        BookSnapshot(ts_ms=1_700_000_000_000 + i * 60_000, bid=bid, ask=ask, bid_size=size, ask_size=size)
        for i in range(n)
    ]


class ExecutionBaselinesTest(unittest.TestCase):
    def test_immediate_market_buy_full_fill(self):
        snaps = flat_book()
        report = run_immediate_market(ParentOrder(side="buy", quantity=50), snaps, fee_bps=0.0)
        self.assertAlmostEqual(report.filled_qty, 50.0)
        self.assertAlmostEqual(report.unfilled_qty, 0.0)
        self.assertAlmostEqual(report.avg_fill_price, 0.51)
        self.assertAlmostEqual(report.arrival_mid, 0.50)
        # Buy at ask above mid => positive shortfall.
        self.assertAlmostEqual(report.shortfall_bps, 200.0, places=6)
        self.assertAlmostEqual(report.completion_rate, 1.0)

    def test_immediate_market_sell_full_fill(self):
        snaps = flat_book()
        report = run_immediate_market(ParentOrder(side="sell", quantity=50), snaps, fee_bps=0.0)
        self.assertAlmostEqual(report.avg_fill_price, 0.49)
        self.assertAlmostEqual(report.shortfall_bps, 200.0, places=6)

    def test_twap_slices_across_window(self):
        snaps = flat_book(n=5)
        report = run_twap_market(ParentOrder(side="buy", quantity=50), snaps, fee_bps=0.0, slices=5)
        self.assertAlmostEqual(report.filled_qty, 50.0)
        self.assertEqual(len(report.fills), 5)
        self.assertTrue(all(f.quantity == 10.0 for f in report.fills))
        self.assertAlmostEqual(report.shortfall_bps, 200.0, places=6)

    def test_fees_increase_shortfall(self):
        snaps = flat_book()
        no_fee = run_immediate_market(ParentOrder(side="buy", quantity=50), snaps, fee_bps=0.0)
        with_fee = run_immediate_market(ParentOrder(side="buy", quantity=50), snaps, fee_bps=10.0)
        self.assertGreater(with_fee.shortfall_bps, no_fee.shortfall_bps)
        self.assertAlmostEqual(with_fee.fees, 50 * 0.51 * 10 / 10_000)

    def test_limit_then_market_can_get_better_price_when_crossed(self):
        # Price dips so buy limit at mid gets filled at mid (0.50) not ask (0.51).
        snaps = [
            BookSnapshot(ts_ms=0, bid=0.49, ask=0.51, bid_size=100, ask_size=100),
            BookSnapshot(ts_ms=1, bid=0.48, ask=0.50, bid_size=100, ask_size=100),  # ask crosses limit 0.50
            BookSnapshot(ts_ms=2, bid=0.49, ask=0.51, bid_size=100, ask_size=100),
        ]
        report = run_limit_then_market(
            ParentOrder(side="buy", quantity=50), snaps, fee_bps=0.0, limit_offset_bps=0.0, fallback_after_frac=0.9
        )
        self.assertAlmostEqual(report.filled_qty, 50.0)
        self.assertAlmostEqual(report.avg_fill_price, 0.50)
        self.assertAlmostEqual(report.shortfall_bps, 0.0, places=6)

    def test_unfilled_when_no_liquidity(self):
        snaps = [BookSnapshot(ts_ms=i, bid=0.49, ask=0.51, bid_size=0, ask_size=0) for i in range(3)]
        report = run_immediate_market(ParentOrder(side="buy", quantity=50), snaps)
        self.assertAlmostEqual(report.filled_qty, 0.0)
        self.assertAlmostEqual(report.completion_rate, 0.0)
        self.assertIsNone(report.shortfall_bps)

    def test_no_lookahead_window_respected(self):
        snaps = flat_book(n=5)
        # Start late: arrival mid is same here but window should limit indices.
        report = run_twap_market(ParentOrder(side="buy", quantity=10, start_index=3, end_index=4), snaps, slices=2)
        self.assertTrue(all(f.index in (3, 4) for f in report.fills))


if __name__ == "__main__":
    unittest.main()
