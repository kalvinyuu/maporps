from __future__ import annotations

import unittest
from datetime import datetime, timezone

from fetch_trending_microcaps import parse_trending_payload


def _pool(name: str, fdv: str, liq: str, vol: str, created: str, price: str = "0.01") -> dict:
    return {
        "attributes": {
            "address": f"pool_{name}",
            "name": name,
            "fdv_usd": fdv,
            "reserve_in_usd": liq,
            "base_token_price_usd": price,
            "pool_created_at": created,
            "volume_usd": {"h24": vol},
            "price_change_percentage": {"h24": "12.5"},
            "transactions": {"h24": {"buys": 10, "sells": 8}},
        },
        "relationships": {
            "base_token": {"data": {"id": f"solana_{name}"}},
            "quote_token": {"data": {"id": "solana_SOL"}},
            "dex": {"data": {"id": "pumpswap"}},
        },
    }


class TrendingMicrocapsTest(unittest.TestCase):
    def test_filters_microcaps_and_excludes_stables_and_new_pools(self) -> None:
        now = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
        payload = {
            "data": [
                _pool("GOOD / SOL", "500000", "50000", "200000", "2026-12-23T00:00:00Z"),
                _pool("TOOBIG / SOL", "90000000", "50000", "200000", "2026-12-23T00:00:00Z"),
                _pool("THIN / SOL", "500000", "5000", "200000", "2026-12-23T00:00:00Z"),
                _pool("QUIET / SOL", "500000", "50000", "1000", "2026-12-23T00:00:00Z"),
                _pool("NEW / SOL", "500000", "50000", "200000", "2026-12-24T10:00:00Z"),
                _pool("USDC / SOL", "500000", "50000", "200000", "2026-12-23T00:00:00Z"),
                _pool("SECOND / USDC", "2000000", "80000", "500000", "2026-12-20T00:00:00Z"),
            ]
        }
        rows = parse_trending_payload(payload, now=now)
        self.assertEqual([row["base_symbol"] for row in rows], ["GOOD", "SECOND"])
        self.assertEqual(rows[0]["pool"], "pool_GOOD / SOL")
        self.assertAlmostEqual(rows[0]["age_hours"], 36.0)

    def test_respects_max_selected(self) -> None:
        now = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
        payload = {
            "data": [
                _pool(f"T{i} / SOL", "500000", "50000", "200000", "2026-12-23T00:00:00Z")
                for i in range(5)
            ]
        }
        self.assertEqual(len(parse_trending_payload(payload, now=now, max_selected=2)), 2)


if __name__ == "__main__":
    unittest.main()
