"""Fetch UK/global stock histories with the free API keys in ai/.env.

UK list comes from the FTSE 100 constituents table. Alpha Vantage's free key
gives monthly adjusted history (.LON suffix); EODHD's free key gives ~1 year of
daily history (.LSE suffix). Calls are cached and quota errors stop that
provider gracefully; rerun later to fill the remaining names.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from backtest_market import DATA_DIR
from market_data import (
    fetch_alpha_vantage_monthly,
    fetch_eodhd_daily,
)

PANEL_DIR = DATA_DIR / "panel"
UK_STOCK_DIR = DATA_DIR / "stocks_global"
UK_SOURCES = ("alpha_vantage", "eodhd")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"


def ftse100_tickers(refresh: bool = False) -> list[str]:
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    cache = PANEL_DIR / "ftse100.html"
    if not cache.exists() or refresh:
        proc = subprocess.run(
            [
                "curl", "--http1.1", "-sS", "-L", "--max-time", "30",
                "-A", UA, "https://en.wikipedia.org/wiki/FTSE_100_Index",
                "-o", str(cache),
            ],
            check=False,
        )
        if proc.returncode != 0 or not cache.exists():
            raise RuntimeError("Could not download FTSE 100 list")
    soup = BeautifulSoup(cache.read_text(encoding="utf-8"), "html.parser")
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 50:
            continue
        headers = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
        if not any("Ticker" in h for h in headers) or not any("Company" in h for h in headers):
            continue
        ticker_idx = next(i for i, h in enumerate(headers) if "Ticker" in h)
        tickers = []
        for row in rows[1:]:
            cells = row.find_all(["td", "th"])
            if ticker_idx >= len(cells):
                continue
            ticker = cells[ticker_idx].get_text(" ", strip=True).replace("\u200b", "").strip()
            if ticker and ticker not in tickers:
                tickers.append(ticker)
        if len(tickers) >= 80:
            return tickers[:100]
    raise RuntimeError("FTSE 100 constituent table not found")


def cached(ticker: str) -> list[str]:
    found = []
    for provider in UK_SOURCES:
        if provider == "alpha_vantage":
            if (UK_STOCK_DIR / f"{ticker}.LON_monthly.csv").exists():
                found.append(provider)
        elif (UK_STOCK_DIR / f"{ticker}.LSE_daily.csv").exists():
            found.append(provider)
    return found


def run(args: argparse.Namespace) -> None:
    tickers = ftse100_tickers(refresh=args.refresh)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    (PANEL_DIR / "uk100_tickers.json").write_text(json.dumps(tickers, indent=2))
    print(f"FTSE100 list: {len(tickers)} tickers")
    paths = {
        "alpha_vantage": UK_STOCK_DIR,
        "eodhd": UK_STOCK_DIR,
    }
    av_exhausted = False
    eodhd_exhausted = False
    fetched = {"alpha_vantage": 0, "eodhd": 0}
    failed = []
    to_fetch = tickers[: args.limit] if args.limit else tickers
    today = pd.Timestamp.today().normalize()
    from_date = str((today - pd.DateOffset(days=400)).date())
    to_date = str(today.date())
    for ticker in to_fetch:
        existing = cached(ticker)
        if existing:
            continue
        ok = False
        if not av_exhausted:
            try:
                fetch_alpha_vantage_monthly(
                    f"{ticker}.LON", paths["alpha_vantage"], refresh=args.refresh
                )
                fetched["alpha_vantage"] += 1
                ok = True
                time.sleep(args.av_delay)
            except Exception as exc:
                msg = str(exc).lower()
                if any(
                    x in msg
                    for x in (
                        "rate", "limit", "credit", "information", "premium",
                        "thank you", "api requests",
                    )
                ):
                    av_exhausted = True
                else:
                    failed.append((ticker, "av", str(exc)[:100]))
        if not ok and not eodhd_exhausted:
            try:
                fetch_eodhd_daily(
                    ticker,
                    "LSE",
                    paths["eodhd"],
                    from_date=from_date,
                    to_date=to_date,
                    refresh=args.refresh,
                )
                fetched["eodhd"] += 1
                ok = True
                time.sleep(args.eod_delay)
            except Exception as exc:
                msg = str(exc).lower()
                if any(
                    x in msg
                    for x in ("401", "403", "limit", "quota", "token", "forbidden", "non-json")
                ):
                    eodhd_exhausted = True
                else:
                    failed.append((ticker, "eod", str(exc)[:100]))
        if av_exhausted and eodhd_exhausted:
            break
    report = {
        "ftse100": len(tickers),
        "fetched": fetched,
        "av_exhausted": av_exhausted,
        "eodhd_exhausted": eodhd_exhausted,
        "failed": failed,
    }
    (PANEL_DIR / "uk_fetch_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--av-delay", type=float, default=1.1)
    parser.add_argument("--eod-delay", type=float, default=0.25)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
