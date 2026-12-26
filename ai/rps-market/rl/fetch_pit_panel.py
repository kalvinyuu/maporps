"""Fetch monthly histories for every S&P 500 member since 2017 (point-in-time).

Uses the free fja05680/sp500 historical-components CSV already cached in
data/market/panel/sp500_historical_components.csv. Histories go to a separate
cache (data/market/stocks_pit) so the current-constituent panel stays intact.
Removed/delisted tickers are fetched where StockAnalysis still serves them;
coverage is reported honestly because some delisted symbols are missing.
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import pandas as pd

from market_data import fetch_stockanalysis_history

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/market/panel"
CACHE = ROOT / "data/market/stocks_pit"
CSV = PANEL / "sp500_historical_components.csv"
REPORT = PANEL / "pit_fetch_report.json"
START = "2017-01-01"


def load_components() -> pd.DataFrame:
    frame = pd.read_csv(CSV, parse_dates=["date"])
    frame = frame[frame["date"] >= START].reset_index(drop=True)
    frame["tickers"] = frame["tickers"].map(
        lambda value: [
            part.strip() for part in str(value).split(",") if part.strip()
        ]
    )
    return frame


def ticker_sets(frame: pd.DataFrame) -> tuple[list[str], set[str]]:
    all_tickers: set[str] = set()
    for tickers in frame["tickers"]:
        all_tickers.update(tickers)
    current = set(frame["tickers"].iloc[-1])
    return sorted(all_tickers), current


def fetch_one(ticker: str) -> tuple[str, str, int]:
    try:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=CACHE,
            kind="s",
        )
        return ticker, "ok", len(frame)
    except Exception as exc:
        return ticker, f"fail: {str(exc)[:80]}", 0


def main() -> None:
    components = load_components()
    tickers, current = ticker_sets(components)
    CACHE.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_one, t): t for t in tickers}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            ticker, status, count = future.result()
            results[ticker] = {"status": status, "rows": count}
            if index % 100 == 0:
                ok = sum(1 for v in results.values() if v["status"] == "ok")
                print(f"fetched {index}/{len(tickers)} ok={ok}", flush=True)
    removed = [t for t in tickers if t not in current]
    report = {
        "start": START,
        "historical_rows": len(components),
        "unique_tickers": len(tickers),
        "current_tickers": len(current),
        "removed_tickers": len(removed),
        "fetched_ok": sum(1 for v in results.values() if v["status"] == "ok"),
        "removed_fetched_ok": sum(
            1 for t in removed if results[t]["status"] == "ok"
        ),
        "failed": {
            t: results[t]["status"]
            for t in tickers
            if results[t]["status"] != "ok"
        },
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "failed"}, indent=2))


if __name__ == "__main__":
    main()
