"""Snapshot trending Solana micro-cap pools from GeckoTerminal's free API.

Phantom's trending feed is live-only, so there is no free historical "what was
trending on date X" dataset. This script starts a forward archive under
data/market/trending/ so a paper strategy can be evaluated later without
look-ahead. It is deliberately discovery-only: no fills, no fake backtest.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRENDING_DIR = ROOT / "data/market/trending"
API_URL = "https://api.geckoterminal.com/api/v2/networks/solana/trending_pools?page=1"

MIN_FDV_USD = 100_000.0
MAX_FDV_USD = 50_000_000.0
MIN_LIQUIDITY_USD = 30_000.0
MIN_VOLUME_24H_USD = 100_000.0
MIN_AGE_HOURS = 6.0
MAX_SELECTED = 10
EXCLUDED_BASE = {"SOL", "WSOL", "USDC", "USDT", "USD1"}


def _fetch_json(url: str) -> dict:
    proc = subprocess.run(
        [
            "curl",
            "--http1.1",
            "-sS",
            "--fail",
            "--max-time",
            "25",
            "-A",
            "Mozilla/5.0",
            "-H",
            "Accept: application/json",
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"GeckoTerminal fetch failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _num(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def parse_trending_payload(
    payload: dict,
    *,
    now: datetime | None = None,
    max_selected: int = MAX_SELECTED,
) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    selected: list[dict] = []
    for item in payload.get("data", []):
        attributes = item.get("attributes", {})
        relationships = item.get("relationships", {})
        pool_name = str(attributes.get("name") or "")
        base_symbol = pool_name.split("/")[0].strip().upper()
        if base_symbol in EXCLUDED_BASE:
            continue
        size = _num(attributes.get("fdv_usd"))
        if size is None:
            size = _num(attributes.get("market_cap_usd"))
        liquidity = _num(attributes.get("reserve_in_usd"))
        volume = _num((attributes.get("volume_usd") or {}).get("h24"))
        price = _num(attributes.get("base_token_price_usd"))
        created_raw = attributes.get("pool_created_at")
        if None in (size, liquidity, volume, price) or not created_raw:
            continue
        created = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
        age_hours = (now - created).total_seconds() / 3600.0
        if not (MIN_FDV_USD <= size <= MAX_FDV_USD):
            continue
        if liquidity < MIN_LIQUIDITY_USD or volume < MIN_VOLUME_24H_USD:
            continue
        if age_hours < MIN_AGE_HOURS:
            continue
        changes = attributes.get("price_change_percentage") or {}
        txns = (attributes.get("transactions") or {}).get("h24") or {}
        selected.append(
            {
                "pool": attributes.get("address"),
                "name": pool_name,
                "base_symbol": base_symbol,
                "base_token": (relationships.get("base_token") or {}).get("data", {}).get("id"),
                "quote_token": (relationships.get("quote_token") or {}).get("data", {}).get("id"),
                "dex": (relationships.get("dex") or {}).get("data", {}).get("id"),
                "created_at": created_raw,
                "age_hours": round(age_hours, 2),
                "price_usd": price,
                "size_usd": size,
                "liquidity_usd": liquidity,
                "volume_24h_usd": volume,
                "change_24h_pct": _num(changes.get("h24")),
                "buys_24h": txns.get("buys"),
                "sells_24h": txns.get("sells"),
            }
        )
        if len(selected) >= max_selected:
            break
    return selected


def main() -> None:
    payload = _fetch_json(API_URL)
    now = datetime.now(timezone.utc)
    selected = parse_trending_payload(payload, now=now)
    snapshot = {
        "captured_at": now.isoformat(),
        "source": API_URL,
        "filters": {
            "min_fdv_usd": MIN_FDV_USD,
            "max_fdv_usd": MAX_FDV_USD,
            "min_liquidity_usd": MIN_LIQUIDITY_USD,
            "min_volume_24h_usd": MIN_VOLUME_24H_USD,
            "min_age_hours": MIN_AGE_HOURS,
            "max_selected": MAX_SELECTED,
        },
        "raw_pools": len(payload.get("data", [])),
        "selected": selected,
    }
    TRENDING_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    path = TRENDING_DIR / f"solana_{stamp}.json"
    path.write_text(json.dumps(snapshot, indent=2))
    (TRENDING_DIR / "latest.json").write_text(json.dumps(snapshot, indent=2))
    print(f"captured={now.isoformat()} raw={snapshot['raw_pools']} selected={len(selected)}")
    for row in selected:
        print(
            f"  {row['base_symbol']:10s} fdv=${row['size_usd'] / 1e6:6.2f}M "
            f"liq=${row['liquidity_usd'] / 1e3:7.1f}K "
            f"vol24=${row['volume_24h_usd'] / 1e6:5.2f}M "
            f"chg24={row['change_24h_pct'] or 0:+7.1f}% age={row['age_hours']:.0f}h"
        )
    print(f"saved={path}")


if __name__ == "__main__":
    main()
