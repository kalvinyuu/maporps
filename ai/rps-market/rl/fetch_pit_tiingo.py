"""Fill failed point-in-time tickers via Tiingo daily history.

Only writes a monthly cache file when the Tiingo series looks like the removed
S&P 500 company (data ends near the ticker's final index interval; rejects
reused tickers such as post-delisting new companies) and has enough history.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from market_data import fetch_tiingo_daily, load_ohlc_csv

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/market/panel"
PIT_CACHE = ROOT / "data/market/stocks_pit"


def monthly_from_daily(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    ratio = (
        (frame["adj_close"] / frame["close"])
        .replace([float("inf"), float("-inf")], 1.0)
        .fillna(1.0)
    )
    adj = pd.DataFrame(
        {
            "Open": frame["open"] * ratio,
            "High": frame["high"] * ratio,
            "Low": frame["low"] * ratio,
            "AdjClose": frame["adj_close"],
            "Volume": frame["volume"].fillna(0.0),
        }
    )
    period = adj.index.to_period("M")
    grouped = adj.groupby(period)
    monthly = pd.DataFrame(
        {
            "Date": [p.to_timestamp().strftime("%Y-%m-%d") for p in grouped.groups.keys()],
            "Open": grouped["Open"].first().to_numpy(),
            "High": grouped["High"].max().to_numpy(),
            "Low": grouped["Low"].min().to_numpy(),
            "Close": grouped["AdjClose"].last().to_numpy(),
            "Adj Close": grouped["AdjClose"].last().to_numpy(),
            "Volume": grouped["Volume"].sum().to_numpy(),
        }
    )
    return monthly


def main() -> None:
    report = json.loads((PANEL / "pit_fetch_report.json").read_text())
    failed = list(report["failed"].keys())
    intervals = pd.read_csv(
        PANEL / "sp500_ticker_intervals.csv", parse_dates=["start_date", "end_date"]
    )
    interval_end: dict[str, pd.Timestamp | None] = {}
    for ticker, group in intervals.groupby("ticker"):
        if group["end_date"].isna().any():
            interval_end[str(ticker).upper()] = None
        else:
            interval_end[str(ticker).upper()] = group["end_date"].max()

    tiingo_cache = ROOT / "data/market/tiingo_pit"
    added, rejected, unavailable = [], [], []
    quota_hit = False
    for ticker in failed:
        existing = PIT_CACHE / f"{ticker}_monthly.csv"
        if existing.exists() and len(load_ohlc_csv(existing)) >= 13:
            continue
        if quota_hit:
            break
        try:
            daily = fetch_tiingo_daily(ticker, tiingo_cache, start_date="2013-01-01")
        except Exception as exc:
            msg = str(exc).lower()
            if "allocation" in msg or "limit" in msg or "quota" in msg:
                quota_hit = True
                print(f"Tiingo quota hit at {ticker}", flush=True)
            else:
                unavailable.append(ticker)
            continue
        if len(daily) < 60:
            unavailable.append(ticker)
            continue
        end = interval_end.get(ticker)
        last = pd.to_datetime(daily["date"]).max()
        first = pd.to_datetime(daily["date"]).min()
        # Removed tickers whose data keeps trading years after index removal are
        # likely ticker reuse; reject rather than train on the wrong company.
        if end is not None and last > end + pd.Timedelta(days=60):
            rejected.append((ticker, str(last.date()), str(end.date())))
            continue
        if first > pd.Timestamp("2024-01-01"):
            rejected.append((ticker, f"late start {first.date()}", ""))
            continue
        monthly = monthly_from_daily(daily)
        if len(monthly) < 24:
            unavailable.append(ticker)
            continue
        PIT_CACHE.mkdir(parents=True, exist_ok=True)
        monthly.to_csv(existing, index=False)
        added.append(ticker)
    out = {
        "added": added,
        "rejected": rejected,
        "unavailable": unavailable,
        "quota_hit": quota_hit,
    }
    (PANEL / "pit_tiingo_report.json").write_text(json.dumps(out, indent=2))
    print(
        f"added={len(added)} rejected={len(rejected)} "
        f"unavailable={len(unavailable)} quota_hit={quota_hit}"
    )
    print("added:", added[:30])
    print("rejected:", rejected[:15])


if __name__ == "__main__":
    main()
