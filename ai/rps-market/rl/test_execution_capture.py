from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from execution_baselines import BookSnapshot
from execution_capture import (
    SCHEMA_VERSION,
    CaptureMeta,
    load_jsonl_snapshots,
    replay_baselines,
    snapshot_from_row,
    write_jsonl_capture,
)


class ExecutionCaptureTest(unittest.TestCase):
    def test_snapshot_from_row_validates(self):
        snap = snapshot_from_row(
            {"ts_ms": 1000, "bid": 0.49, "ask": 0.51, "bid_size": 10, "ask_size": 12, "last_trade": 0.5}
        )
        self.assertEqual(snap.mid, 0.5)
        with self.assertRaises(ValueError):
            snapshot_from_row({"ts_ms": 1000, "bid": 0.51, "ask": 0.49, "bid_size": 10, "ask_size": 12})

    def test_snapshot_from_row_accepts_v1_optional_fields(self):
        snap = snapshot_from_row(
            {
                "ts_ms": 1000,
                "bid": 0.49,
                "ask": 0.51,
                "bid_size": 10,
                "ask_size": 12,
                "fee_bps": 2.0,
                "tick_size": 0.01,
                "min_order_size": 5,
                "latency_ms": 120,
                "trades": [{"price": 0.5, "size": 1}],
            }
        )
        self.assertEqual(snap.fee_bps, 2.0)
        self.assertEqual(snap.tick_size, 0.01)
        self.assertEqual(snap.min_order_size, 5.0)
        self.assertEqual(snap.latency_ms, 120.0)
        self.assertEqual(snap.trades[0]["price"], 0.5)

    def test_write_and_load_jsonl_roundtrip(self):
        snaps = [
            BookSnapshot(ts_ms=2, bid=0.48, ask=0.52, bid_size=100, ask_size=100, fee_bps=1.5),
            BookSnapshot(ts_ms=1, bid=0.49, ask=0.51, bid_size=100, ask_size=100, fee_bps=1.5),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cap.jsonl"
            write_jsonl_capture(path, snaps, meta=CaptureMeta(market="demo"))
            loaded = load_jsonl_snapshots(path)
        self.assertEqual([s.ts_ms for s in loaded], [1, 2])  # sorted
        self.assertEqual(loaded[0].ask, 0.51)
        self.assertEqual(loaded[0].fee_bps, 1.5)

    def test_load_rejects_bad_row(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.jsonl"
            path.write_text(json.dumps({"ts_ms": 1, "bid": 0.5}) + "\n")
            with self.assertRaises(ValueError):
                load_jsonl_snapshots(path)

    def test_replay_baselines_on_capture(self):
        snaps = [
            BookSnapshot(ts_ms=i, bid=0.49, ask=0.51, bid_size=100, ask_size=100)
            for i in range(5)
        ]
        report = replay_baselines(snaps, side="buy", quantity=50, fee_bps=0.0)
        self.assertEqual(report["schema"], SCHEMA_VERSION)
        self.assertEqual(report["snapshots"], 5)
        self.assertAlmostEqual(report["reports"]["immediate_market"]["filled_qty"], 50.0)
        self.assertAlmostEqual(report["reports"]["immediate_market"]["shortfall_bps"], 200.0)
        self.assertAlmostEqual(report["reports"]["twap_market"]["completion_rate"], 1.0)

    def test_replay_uses_snapshot_fee_bps_when_not_overridden(self):
        snaps = [BookSnapshot(ts_ms=i, bid=0.49, ask=0.51, bid_size=100, ask_size=100, fee_bps=2.0) for i in range(3)]
        report = replay_baselines(snaps, side="buy", quantity=50)
        self.assertEqual(report["fee_bps_source"], "snapshot")
        self.assertGreater(report["reports"]["immediate_market"]["shortfall_bps"], 200.0)

    def test_meta_row_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cap.jsonl"
            rows = [
                {"schema": SCHEMA_VERSION, "market": "demo"},
                {"ts_ms": 1, "bid": 0.49, "ask": 0.51, "bid_size": 1, "ask_size": 1},
            ]
            path.write_text("\n".join(json.dumps(r) for r in rows))
            loaded = load_jsonl_snapshots(path)
        self.assertEqual(len(loaded), 1)


if __name__ == "__main__":
    unittest.main()
