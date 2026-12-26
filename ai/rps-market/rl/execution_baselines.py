"""Parent-order execution baselines and conservative simulation.

This is a small, no-lookahead simulator for execution research. It is NOT a
live trading connector. Fill assumptions are intentionally conservative:
market orders consume visible top-of-book size only; limit orders fill only
when a future snapshot crosses the limit price. Real queue position is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class BookSnapshot:
    ts_ms: int
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    last_trade: float | None = None
    fee_bps: float | None = None
    tick_size: float | None = None
    min_order_size: float | None = None
    latency_ms: float | None = None
    trades: list[dict] | None = None

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class ParentOrder:
    side: Side
    quantity: float
    start_index: int = 0
    end_index: int | None = None  # inclusive

    def window(self, n: int) -> tuple[int, int]:
        start = max(0, min(self.start_index, n - 1))
        end = n - 1 if self.end_index is None else max(start, min(self.end_index, n - 1))
        return start, end


@dataclass
class Fill:
    ts_ms: int
    index: int
    side: Side
    quantity: float
    price: float
    fee: float
    kind: str


@dataclass
class ExecutionReport:
    side: Side
    requested_qty: float
    filled_qty: float
    unfilled_qty: float
    arrival_mid: float
    avg_fill_price: float | None
    shortfall_bps: float | None
    fees: float
    notional: float
    fills: list[Fill] = field(default_factory=list)

    @property
    def completion_rate(self) -> float:
        if self.requested_qty <= 0:
            return 0.0
        return self.filled_qty / self.requested_qty


def _fee(notional: float, fee_bps: float) -> float:
    return notional * fee_bps / 10_000.0


def _market_fill(
    snapshot: BookSnapshot,
    index: int,
    side: Side,
    qty: float,
    fee_bps: float,
) -> Fill | None:
    if qty <= 0:
        return None
    if side == "buy":
        fill_qty = min(qty, max(0.0, snapshot.ask_size))
        price = snapshot.ask
    else:
        fill_qty = min(qty, max(0.0, snapshot.bid_size))
        price = snapshot.bid
    if fill_qty <= 0:
        return None
    notional = fill_qty * price
    return Fill(
        ts_ms=snapshot.ts_ms,
        index=index,
        side=side,
        quantity=fill_qty,
        price=price,
        fee=_fee(notional, fee_bps),
        kind="market",
    )


def _limit_cross_fill(
    snapshot: BookSnapshot,
    index: int,
    side: Side,
    qty: float,
    limit_price: float,
    fee_bps: float,
) -> Fill | None:
    """Conservative limit fill: only when the market crosses the limit."""
    if qty <= 0:
        return None
    if side == "buy":
        # Buy limit fills when ask is at/below limit; assume fill at limit.
        if snapshot.ask <= limit_price:
            fill_qty = min(qty, max(0.0, snapshot.ask_size))
            if fill_qty <= 0:
                return None
            price = limit_price
        else:
            return None
    else:
        # Sell limit fills when bid is at/above limit.
        if snapshot.bid >= limit_price:
            fill_qty = min(qty, max(0.0, snapshot.bid_size))
            if fill_qty <= 0:
                return None
            price = limit_price
        else:
            return None
    notional = fill_qty * price
    return Fill(
        ts_ms=snapshot.ts_ms,
        index=index,
        side=side,
        quantity=fill_qty,
        price=price,
        fee=_fee(notional, fee_bps),
        kind="limit",
    )


def summarize_execution(
    order: ParentOrder, snapshots: list[BookSnapshot], fills: list[Fill]
) -> ExecutionReport:
    start, _ = order.window(len(snapshots))
    arrival_mid = snapshots[start].mid
    filled_qty = sum(fill.quantity for fill in fills)
    notional = sum(fill.quantity * fill.price for fill in fills)
    fees = sum(fill.fee for fill in fills)
    avg_fill_price = notional / filled_qty if filled_qty > 0 else None
    shortfall_bps = None
    if avg_fill_price is not None and arrival_mid > 0:
        # Positive shortfall means worse than arrival for both sides.
        if order.side == "buy":
            shortfall_bps = (avg_fill_price - arrival_mid) / arrival_mid * 10_000.0
        else:
            shortfall_bps = (arrival_mid - avg_fill_price) / arrival_mid * 10_000.0
        # Include fees in bps of arrival notional.
        shortfall_bps += (fees / (filled_qty * arrival_mid)) * 10_000.0
    return ExecutionReport(
        side=order.side,
        requested_qty=order.quantity,
        filled_qty=filled_qty,
        unfilled_qty=max(0.0, order.quantity - filled_qty),
        arrival_mid=arrival_mid,
        avg_fill_price=avg_fill_price,
        shortfall_bps=shortfall_bps,
        fees=fees,
        notional=notional,
        fills=fills,
    )


def run_immediate_market(
    order: ParentOrder, snapshots: list[BookSnapshot], *, fee_bps: float = 0.0
) -> ExecutionReport:
    """Cross the spread immediately at arrival; no slicing."""
    start, end = order.window(len(snapshots))
    remaining = order.quantity
    fills: list[Fill] = []
    for i in range(start, end + 1):
        fill = _market_fill(snapshots[i], i, order.side, remaining, fee_bps)
        if fill is None:
            continue
        fills.append(fill)
        remaining -= fill.quantity
        if remaining <= 1e-12:
            break
    return summarize_execution(order, snapshots, fills)


def run_twap_market(
    order: ParentOrder,
    snapshots: list[BookSnapshot],
    *,
    fee_bps: float = 0.0,
    slices: int | None = None,
) -> ExecutionReport:
    """Equal-sized market slices across the window."""
    start, end = order.window(len(snapshots))
    window = list(range(start, end + 1))
    if not window:
        return summarize_execution(order, snapshots, [])
    n = max(1, min(slices or len(window), len(window)))
    # Choose evenly spaced decision indices.
    decision_indices = [window[round(j * (len(window) - 1) / max(1, n - 1))] for j in range(n)]
    # If n==1, place at start.
    if n == 1:
        decision_indices = [window[0]]
    target_per_slice = order.quantity / n
    remaining = order.quantity
    fills: list[Fill] = []
    for i in decision_indices:
        if remaining <= 1e-12:
            break
        qty = min(target_per_slice, remaining)
        fill = _market_fill(snapshots[i], i, order.side, qty, fee_bps)
        if fill is None:
            continue
        fills.append(fill)
        remaining -= fill.quantity
    # If not filled, mop up across the window (including decision indices).
    if remaining > 1e-12:
        for i in range(start, end + 1):
            fill = _market_fill(snapshots[i], i, order.side, remaining, fee_bps)
            if fill is None:
                continue
            fills.append(fill)
            remaining -= fill.quantity
            if remaining <= 1e-12:
                break
    return summarize_execution(order, snapshots, fills)


def run_limit_then_market(
    order: ParentOrder,
    snapshots: list[BookSnapshot],
    *,
    fee_bps: float = 0.0,
    limit_offset_bps: float = 0.0,
    fallback_after_frac: float = 0.7,
) -> ExecutionReport:
    """Post a passive limit, then cross the spread for remaining qty.

    Limit price is arrival mid minus/plus offset (buy/sell). This is
    conservative: no queue priority, fill only on cross.
    """
    start, end = order.window(len(snapshots))
    arrival_mid = snapshots[start].mid
    if order.side == "buy":
        limit_price = arrival_mid * (1.0 - limit_offset_bps / 10_000.0)
    else:
        limit_price = arrival_mid * (1.0 + limit_offset_bps / 10_000.0)
    remaining = order.quantity
    fills: list[Fill] = []
    fallback_index = start + int((end - start) * fallback_after_frac)
    for i in range(start, end + 1):
        if remaining <= 1e-12:
            break
        if i < fallback_index:
            fill = _limit_cross_fill(snapshots[i], i, order.side, remaining, limit_price, fee_bps)
        else:
            fill = _market_fill(snapshots[i], i, order.side, remaining, fee_bps)
        if fill is None:
            continue
        fills.append(fill)
        remaining -= fill.quantity
    return summarize_execution(order, snapshots, fills)
