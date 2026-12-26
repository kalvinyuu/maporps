"""Expected-vs-observed execution shadow log.

For paper/shadow mode: record what the simulator expected and what was
actually observed (or simulated as observed in tests). No live order placement.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from execution_baselines import ExecutionReport


@dataclass(frozen=True)
class ShadowRecord:
    ts_ms: int
    market: str
    side: str
    expected_qty: float
    expected_avg_price: float | None
    expected_shortfall_bps: float | None
    observed_qty: float
    observed_avg_price: float | None
    observed_fees: float = 0.0
    note: str = ""


def record_from_report(
    *,
    ts_ms: int,
    market: str,
    report: ExecutionReport,
    observed_qty: float,
    observed_avg_price: float | None,
    observed_fees: float = 0.0,
    note: str = "",
) -> ShadowRecord:
    return ShadowRecord(
        ts_ms=ts_ms,
        market=market,
        side=report.side,
        expected_qty=report.filled_qty,
        expected_avg_price=report.avg_fill_price,
        expected_shortfall_bps=report.shortfall_bps,
        observed_qty=observed_qty,
        observed_avg_price=observed_avg_price,
        observed_fees=observed_fees,
        note=note,
    )


def compare(records: list[ShadowRecord]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    qty_err = []
    px_err_bps = []
    for r in records:
        qty_err.append(r.observed_qty - r.expected_qty)
        if r.expected_avg_price and r.observed_avg_price and r.expected_avg_price > 0:
            # positive = observed worse for buys, better for sells? keep signed raw.
            px_err_bps.append((r.observed_avg_price - r.expected_avg_price) / r.expected_avg_price * 10_000)
    def avg(xs):
        return sum(xs) / len(xs) if xs else None
    return {
        "n": len(records),
        "avg_qty_error": avg(qty_err),
        "avg_price_error_bps": avg(px_err_bps),
        "max_abs_qty_error": max((abs(x) for x in qty_err), default=None),
        "max_abs_price_error_bps": max((abs(x) for x in px_err_bps), default=None),
        "records": [asdict(r) for r in records],
    }


def write_shadow_log(path: str | Path, records: list[ShadowRecord]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in records:
            f.write(json.dumps(asdict(r), sort_keys=True) + "\n")
    return p
