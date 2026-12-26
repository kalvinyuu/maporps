"""Fetch daily futures + volatility data for the Phidias eval research.

Yahoo chart API provides 10y daily OHLC for continuous CME futures symbols;
STOXX provides the full VSTOXX (V2TX) history as a semicolon text file. Curl
is used because this pyenv's ssl module is broken. Everything is cached under
data/market/futures_daily.

Usage:
  python3 rps-market/rl/fetch_futures_daily.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "market", "futures_daily")
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart"
STOXX_V2TX = "https://www.stoxx.com/document/Indices/Current/HistoricalData/h_v2tx.txt"
DEFAULT_SYMBOLS = [
    "ES=F",
    "NQ=F",
    "YM=F",
    "RTY=F",
    "GC=F",
    "CL=F",
    "6E=F",
    "NG=F",
    "^VIX",
]
UA = "Mozilla/5.0"


def curl(url: str, timeout: int = 30) -> str:
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "-m", str(timeout), "-A", UA, url],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"curl exit {proc.returncode}")
    return proc.stdout


def safe_name(symbol: str) -> str:
    return symbol.replace("=F", "_F").replace("^", "").replace("/", "_")


def fetch_yahoo(symbol: str, range_: str) -> list[dict]:
    encoded = urllib.parse.quote(symbol, safe="")
    url = f"{YAHOO}/{encoded}?range={range_}&interval=1d"
    payload = json.loads(curl(url))
    result = payload["chart"]["result"][0]
    timestamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]
    rows = []
    for index, ts in enumerate(timestamps):
        try:
            close = quote["close"][index]
            open_ = quote["open"][index]
            high = quote["high"][index]
            low = quote["low"][index]
        except (KeyError, IndexError):
            continue
        if close is None or open_ is None or high is None or low is None:
            continue
        day = time.strftime("%Y-%m-%d", time.gmtime(ts))
        rows.append(
            {
                "date": day,
                "open": round(float(open_), 6),
                "high": round(float(high), 6),
                "low": round(float(low), 6),
                "close": round(float(close), 6),
            }
        )
    dedup: dict[str, dict] = {}
    for row in rows:
        dedup[row["date"]] = row
    return [dedup[key] for key in sorted(dedup)]


def parse_stoxx_v2tx(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(";")
        if len(parts) < 3 or parts[1].strip() != "V2TX":
            continue
        try:
            day = time.strftime(
                "%Y-%m-%d", time.strptime(parts[0].strip(), "%d.%m.%Y")
            )
            value = float(parts[2].strip())
        except ValueError:
            continue
        rows.append({"date": day, "close": round(value, 6)})
    rows.sort(key=lambda row: row["date"])
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--range", default="10y")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    symbols = [part.strip() for part in args.symbols.split(",") if part.strip()]
    for symbol in symbols:
        path = os.path.join(args.out_dir, f"{safe_name(symbol)}.csv")
        if os.path.exists(path) and not args.refresh:
            print(f"cached {symbol} -> {path}")
            continue
        try:
            rows = fetch_yahoo(symbol, args.range)
            write_csv(path, rows)
            print(f"fetched {symbol}: {len(rows)} rows -> {path}")
        except Exception as error:
            print(f"FAILED {symbol}: {error}", flush=True)
        time.sleep(0.5)

    v2tx_path = os.path.join(args.out_dir, "V2TX.csv")
    if os.path.exists(v2tx_path) and not args.refresh:
        print(f"cached V2TX -> {v2tx_path}")
    else:
        try:
            rows = parse_stoxx_v2tx(curl(STOXX_V2TX, 60))
            write_csv(v2tx_path, rows)
            print(f"fetched V2TX: {len(rows)} rows -> {v2tx_path}")
        except Exception as error:
            print(f"FAILED V2TX: {error}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
