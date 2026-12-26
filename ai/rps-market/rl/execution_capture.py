"""Forward-capture schema and replay adapter for execution baselines.

Purpose: record CLOB book/trade observations for conservative replay.
This module does NOT place orders or call authenticated endpoints.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from execution_baselines import (
    BookSnapshot,
    ParentOrder,
    run_immediate_market,
    run_limit_then_market,
    run_twap_market,
)

SCHEMA_VERSION = "rps-execution-capture/v1"


@dataclass(frozen=True)
class CaptureMeta:
    schema: str = SCHEMA_VERSION
    market: str = ""
    token_id: str = ""
    source: str = "polymarket-clob"
    fee_bps: float = 0.0
    tick_size: float | None = None
    min_order_size: float | None = None
    note: str = ""


@dataclass(frozen=True)
class CaptureEvent:
    """Optional execution/shadow event record (no live order placement required)."""

    ts_ms: int
    event: str  # e.g. expected_fill, observed_fill, cancel, latency
    details: dict[str, Any] = field(default_factory=dict)


def _num(value: Any, name: str) -> float:
    if isinstance(value, (int, float)) and value == value and value not in (float("inf"), float("-inf")):
        return float(value)
    raise ValueError(f"{name} must be a finite number")


def _opt_num(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _num(value, name)


def snapshot_from_row(row: dict[str, Any]) -> BookSnapshot:
    """Validate one captured row into a BookSnapshot.

    Required (v1): ts_ms, bid, ask, bid_size, ask_size.
    Optional: last_trade, fee_bps, tick_size, min_order_size, latency_ms, trades.
    """
    ts_ms = int(_num(row.get("ts_ms"), "ts_ms"))
    bid = _num(row.get("bid"), "bid")
    ask = _num(row.get("ask"), "ask")
    bid_size = _num(row.get("bid_size"), "bid_size")
    ask_size = _num(row.get("ask_size"), "ask_size")
    if bid < 0 or ask < 0 or bid_size < 0 or ask_size < 0:
        raise ValueError("book fields must be non-negative")
    if ask < bid:
        raise ValueError(f"crossed book: ask {ask} < bid {bid}")
    last_trade = _opt_num(row.get("last_trade"), "last_trade")
    fee_bps = _opt_num(row.get("fee_bps"), "fee_bps")
    tick_size = _opt_num(row.get("tick_size"), "tick_size")
    min_order_size = _opt_num(row.get("min_order_size"), "min_order_size")
    latency_ms = _opt_num(row.get("latency_ms"), "latency_ms")
    trades = row.get("trades")
    if trades is not None and not isinstance(trades, list):
        raise ValueError("trades must be a list")
    return BookSnapshot(
        ts_ms=ts_ms,
        bid=bid,
        ask=ask,
        bid_size=bid_size,
        ask_size=ask_size,
        last_trade=last_trade,
        fee_bps=fee_bps,
        tick_size=tick_size,
        min_order_size=min_order_size,
        latency_ms=latency_ms,
        trades=trades,
    )


def load_jsonl_snapshots(path: str | Path) -> list[BookSnapshot]:
    rows: list[BookSnapshot] = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} row must be object")
        # Allow a metadata header row.
        if row.get("schema") in {SCHEMA_VERSION, "rps-execution-capture/v0"} and "bid" not in row:
            continue
        try:
            rows.append(snapshot_from_row(row))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no} {exc}") from exc
    rows.sort(key=lambda snap: snap.ts_ms)
    return rows


def write_jsonl_capture(
    path: str | Path, snapshots: Iterable[BookSnapshot], *, meta: CaptureMeta | None = None
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as handle:
        if meta is not None:
            handle.write(json.dumps(asdict(meta), sort_keys=True) + "\n")
        for snap in snapshots:
            handle.write(json.dumps(asdict(snap), sort_keys=True) + "\n")
    return p


def replay_baselines(
    snapshots: list[BookSnapshot],
    *,
    side: str = "buy",
    quantity: float = 100.0,
    fee_bps: float | None = None,
    limit_offset_bps: float = 0.0,
) -> dict[str, Any]:
    if not snapshots:
        raise ValueError("snapshots required")
    fee = float(snapshots[0].fee_bps) if fee_bps is None and snapshots[0].fee_bps is not None else float(fee_bps or 0.0)
    order = ParentOrder(side=side, quantity=quantity)  # type: ignore[arg-type]
    reports = {
        "immediate_market": run_immediate_market(order, snapshots, fee_bps=fee),
        "twap_market": run_twap_market(order, snapshots, fee_bps=fee),
        "limit_then_market": run_limit_then_market(
            order, snapshots, fee_bps=fee, limit_offset_bps=limit_offset_bps
        ),
    }
    return {
        "schema": SCHEMA_VERSION,
        "snapshots": len(snapshots),
        "arrival_mid": snapshots[0].mid,
        "side": side,
        "quantity": quantity,
        "fee_bps": fee,
        "fee_bps_source": "snapshot" if fee_bps is None and snapshots[0].fee_bps is not None else "argument/default",
        "reports": {
            name: {
                "filled_qty": r.filled_qty,
                "unfilled_qty": r.unfilled_qty,
                "completion_rate": r.completion_rate,
                "avg_fill_price": r.avg_fill_price,
                "shortfall_bps": r.shortfall_bps,
                "fees": r.fees,
                "notional": r.notional,
                "n_fills": len(r.fills),
            }
            for name, r in reports.items()
        },
    }
