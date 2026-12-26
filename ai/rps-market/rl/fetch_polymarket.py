"""Fetch resolved binary Polymarket markets + daily YES price history.

Uses the public Gamma keyset discovery API and the Data API price-history
endpoint. Keyset paging reaches past the ~2000 offset cap, and `--max-per-event`
caps multi-candidate events so longshot lists cannot dominate the sample.
Curl is used instead of urllib because this pyenv's ssl module is broken (same
pattern as market_data.py). Everything is cached under data/market/polymarket.

Usage:
  python3 rps-market/rl/fetch_polymarket.py --limit 1500 --max-per-event 2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "market", "polymarket")
GAMMA = "https://gamma-api.polymarket.com/markets/keyset"
DATA = "https://data-api.polymarket.com/v2/prices-history"


def curl_json(url: str, retries: int = 3) -> object:
    last = None
    for attempt in range(retries):
        proc = subprocess.run(
            ["curl", "--http1.1", "-sS", "--fail", "--max-time", "30", url],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            try:
                return json.loads(proc.stdout)
            except json.JSONDecodeError as error:
                last = error
        else:
            last = RuntimeError(proc.stderr.strip() or f"curl exit {proc.returncode}")
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"failed {url}: {last}")


def parse_list(value: object) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def is_binary_resolved(market: dict) -> tuple[bool, int | None]:
    outcomes = parse_list(market.get("outcomes"))
    prices = parse_list(market.get("outcomePrices"))
    if [str(o).lower() for o in outcomes] != ["yes", "no"]:
        return False, None
    if len(prices) != 2:
        return False, None
    try:
        yes, no = float(prices[0]), float(prices[1])
    except (TypeError, ValueError):
        return False, None
    if abs((yes + no) - 1.0) > 1e-6:
        return False, None
    if yes == 1.0 and no == 0.0:
        return True, 1
    if yes == 0.0 and no == 1.0:
        return True, 0
    return False, None


def discover(
    limit: int,
    max_pages: int,
    min_volume: float,
    max_per_event: int = 2,
) -> list[dict]:
    kept: list[dict] = []
    seen: set[str] = set()
    event_counts: dict[str, int] = {}
    cursor: str | None = None
    for _page in range(max_pages):
        url = f"{GAMMA}?closed=true&limit=100&order=volumeNum&ascending=false"
        if cursor:
            url += f"&after_cursor={cursor}"
        payload = curl_json(url)
        if not isinstance(payload, dict):
            break
        rows = payload.get("markets")
        if not isinstance(rows, list) or not rows:
            break
        for market in rows:
            mid = str(market.get("id", ""))
            if not mid or mid in seen:
                continue
            seen.add(mid)
            ok, outcome = is_binary_resolved(market)
            if not ok:
                continue
            volume = float(market.get("volumeNum") or market.get("volume") or 0)
            if volume < min_volume:
                continue
            tokens = parse_list(market.get("clobTokenIds"))
            if len(tokens) != 2:
                continue
            if not market.get("startDateIso") or not market.get("endDateIso"):
                continue
            event_slug = None
            if isinstance(market.get("events"), list) and market["events"]:
                event_slug = market["events"][0].get("slug")
            # Multi-candidate events list dozens of near-zero longshots; cap
            # per event so politics/sports candidate lists cannot dominate.
            event_key = str(event_slug or market.get("slug") or mid)
            if max_per_event > 0 and event_counts.get(event_key, 0) >= max_per_event:
                continue
            event_counts[event_key] = event_counts.get(event_key, 0) + 1
            kept.append(
                {
                    "id": mid,
                    "conditionId": market.get("conditionId"),
                    "question": market.get("question"),
                    "slug": market.get("slug"),
                    "yesToken": str(tokens[0]),
                    "noToken": str(tokens[1]),
                    "volume": volume,
                    "liquidity": float(market.get("liquidityNum") or 0),
                    "startDate": market.get("startDateIso"),
                    "endDate": market.get("endDateIso"),
                    "closedTime": market.get("closedTime"),
                    "outcome": outcome,
                    "eventSlug": event_slug,
                    "negRisk": bool(market.get("negRisk")),
                    "tickSize": market.get("orderPriceMinTickSize"),
                }
            )
            if len(kept) >= limit:
                return kept
        cursor = payload.get("next_cursor")
        if not cursor:
            break
    return kept


def clean_history(points: list[dict], outcome: int) -> list[list[float]]:
    rows: list[list[float]] = []
    previous_ts = None
    for point in points:
        try:
            ts = int(point["timestamp"])
            price = float(point["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if previous_ts is not None and ts <= previous_ts:
            continue
        if price < 0.0 or price > 1.0:
            continue
        previous_ts = ts
        rows.append([ts, round(price, 6)])
    # The terminal snapshot is the resolution print (1.0 for YES, 0.0 for NO);
    # it is the outcome, not a tradable price, so drop it when present.
    terminal = float(outcome)
    while len(rows) > 1 and abs(rows[-1][1] - terminal) < 1e-9:
        rows.pop()
    return rows


def fetch_history(token: str, cache_dir: str) -> list[dict] | None:
    cache_path = os.path.join(cache_dir, f"{token}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as handle:
                cached = json.load(handle)
            if isinstance(cached, list):
                return cached
        except (OSError, json.JSONDecodeError):
            pass
    url = f"{DATA}?tokenId={token}&interval=max&bucketSeconds=86400"
    try:
        payload = curl_json(url)
    except RuntimeError:
        return None
    data = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(data, list):
        return None
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "w") as handle:
        json.dump(data, handle)
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--max-pages", type=int, default=50)
    parser.add_argument("--min-volume", type=float, default=20000.0)
    parser.add_argument("--max-per-event", type=int, default=2)
    parser.add_argument("--min-points", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    cache_dir = os.path.join(args.out_dir, "hist")
    os.makedirs(args.out_dir, exist_ok=True)
    candidates = discover(
        args.limit, args.max_pages, args.min_volume, args.max_per_event
    )
    print(f"discovered {len(candidates)} resolved binary markets")

    def enrich(market: dict) -> dict | None:
        raw = fetch_history(market["yesToken"], cache_dir)
        if not raw:
            return None
        history = clean_history(raw, market["outcome"])
        if len(history) < args.min_points:
            return None
        market = dict(market)
        market["history"] = history
        return market

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        enriched = list(pool.map(enrich, candidates))
    markets = [m for m in enriched if m is not None]
    markets.sort(key=lambda m: m["history"][-1][0])
    out_path = os.path.join(args.out_dir, "markets.json")
    with open(out_path, "w") as handle:
        json.dump(markets, handle)
    points = sum(len(m["history"]) for m in markets)
    years: dict[str, int] = {}
    for market in markets:
        year = str(market["endDate"])[:4]
        years[year] = years.get(year, 0) + 1
    print(
        f"kept {len(markets)}/{len(candidates)} markets, {points} daily points, "
        f"{time.time() - started:.1f}s -> {out_path}"
    )
    print("by end year:", dict(sorted(years.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
