"""Forward-capture Polymarket CLOB book snapshots to JSONL (public endpoint).

NO ORDERS. Public market-data only. Use for execution-simulator replay.

Example:
  python3 rps-market/rl/capture_polymarket_book.py --token-id <TOKEN_ID> \
    --out data/market/polymarket/book_capture/<token>.jsonl --iterations 60 --interval 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from execution_capture import SCHEMA_VERSION


def fetch_book(token_id: str, timeout: float = 10.0) -> dict:
    url = f"https://clob.polymarket.com/book?token_id={token_id}"
    result = subprocess.run(
        ["curl", "-sS", "-L", "--max-time", str(int(timeout)), url],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def best_levels(book: dict) -> tuple[float, float, float, float]:
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    # CLOB returns bids sorted low->high and asks high->low in examples; be defensive.
    bid = max((float(x["price"]) for x in bids), default=0.0)
    ask = min((float(x["price"]) for x in asks), default=0.0)
    bid_size = sum(float(x["size"]) for x in bids if float(x["price"]) == bid)
    ask_size = sum(float(x["size"]) for x in asks if float(x["price"]) == ask)
    return bid, ask, bid_size, ask_size


def row_from_book(book: dict, token_id: str, latency_ms: float, fee_bps: float | None = None, market_name: str = "") -> dict:
    bid, ask, bid_size, ask_size = best_levels(book)
    row = {
        "schema_row": "book_snapshot",
        "ts_ms": int(time.time() * 1000),
        "token_id": token_id,
        "market": book.get("market"),
        "market_name": market_name,
        "bid": bid,
        "ask": ask,
        "bid_size": bid_size,
        "ask_size": ask_size,
        "last_trade": float(book["last_trade_price"]) if book.get("last_trade_price") not in (None, "") else None,
        "tick_size": float(book["tick_size"]) if book.get("tick_size") not in (None, "") else None,
        "min_order_size": float(book["min_order_size"]) if book.get("min_order_size") not in (None, "") else None,
        "latency_ms": latency_ms,
        "fee_bps": fee_bps,
    }
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--market-name", default="")
    ap.add_argument("--fee-bps", type=float, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": SCHEMA_VERSION,
        "source": "polymarket-clob",
        "token_id": args.token_id,
        "market": args.market_name,
        "fee_bps": args.fee_bps,
        "note": "public book capture; no orders",
    }
    if not out.exists():
        out.write_text(json.dumps(meta, sort_keys=True) + "\n")
    for i in range(args.iterations):
        t0 = time.time()
        book = fetch_book(args.token_id, timeout=args.timeout)
        latency_ms = (time.time() - t0) * 1000
        row = row_from_book(book, args.token_id, latency_ms, fee_bps=args.fee_bps, market_name=args.market_name)
        with out.open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        print(
            f"[{i+1}/{args.iterations}] ts_ms={row['ts_ms']} bid={row['bid']} ask={row['ask']} "
            f"bid_size={row['bid_size']} ask_size={row['ask_size']} latency_ms={latency_ms:.0f}",
            flush=True,
        )
        if i < args.iterations - 1:
            time.sleep(max(0.0, args.interval))


if __name__ == "__main__":
    main()
