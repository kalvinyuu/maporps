"""Local price CSV loading for the market teacher/backtest.

Accepts Yahoo-style CSVs (Date, Open, High, Low, Close, Adj Close, Volume) and
FRED-style CSVs (observation_date, SERIES) by matching date/close headers
case-insensitively. Put files in ``ai/rps-market/data/market/commodities/``
with the ticker as the filename stem (e.g. ``GC=F.csv`` or ``CL=F.csv``).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import quote as url_quote

import pandas as pd

AI_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

STOCKANALYSIS_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
DATE_COLUMNS = ("date", "datetime", "time", "observation_date", "timestamp")
CLOSE_COLUMNS = ("adj close", "adj_close", "adjusted close", "close", "price", "value")


def load_price_csv(path: str | Path) -> pd.DataFrame:
    """Load one CSV into a normalized date/close frame, dropping missing rows."""
    path = Path(path)
    raw = pd.read_csv(path)
    if raw.empty:
        raise ValueError(f"{path} is empty")

    normalized = {str(column).strip().lower(): column for column in raw.columns}
    date_col = next(
        (normalized[name] for name in DATE_COLUMNS if name in normalized),
        None,
    )
    if date_col is None:
        date_col = raw.columns[0]

    close_col = next(
        (normalized[name] for name in CLOSE_COLUMNS if name in normalized),
        None,
    )
    if close_col is None:
        numeric = [
            column
            for column in raw.columns
            if column != date_col
            and pd.to_numeric(raw[column], errors="coerce").notna().any()
        ]
        if len(numeric) != 1:
            raise ValueError(
                f"{path}: cannot identify a close column; columns={list(raw.columns)}"
            )
        close_col = numeric[0]

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce", utc=False),
            "close": pd.to_numeric(raw[close_col], errors="coerce"),
        }
    )
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    # Negative settlement prices (e.g. WTI Apr 2020) break simple returns.
    frame = frame[frame["close"] > 0]
    frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"{path}: no valid date/close rows")
    return frame


def load_local_universe(
    data_dir: str | Path,
    symbols: str | list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load ``<symbol>.csv`` files from a directory, or all CSVs if no symbols."""
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(
            f"{directory} not found. Download commodity CSVs into it "
            "(see ai/rps-market/README.md for links)."
        )
    if isinstance(symbols, str):
        wanted = [part.strip() for part in symbols.split(",") if part.strip()]
    elif symbols:
        wanted = list(symbols)
    else:
        wanted = []

    files = (
        [directory / f"{symbol}.csv" for symbol in wanted]
        if wanted
        else sorted(directory.glob("*.csv"))
    )
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {directory}. Add CSVs such as GC=F.csv, CL=F.csv."
        )
    universe: dict[str, pd.DataFrame] = {}
    for file in files:
        if not file.exists():
            raise FileNotFoundError(f"Missing local CSV: {file}")
        universe[file.stem] = load_price_csv(file)
    return universe


def fetch_fred_series(
    series_id: str,
    cache_dir: str | Path,
    name: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download a FRED CSV series (no API key) and cache it locally."""
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f"{name or series_id}.csv"
    if cache.exists() and not refresh:
        return load_price_csv(cache)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    proc = subprocess.run(
        ["curl", "--http1.1", "-sS", "--fail", "--max-time", "30", url],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"FRED fetch failed for {series_id}: {proc.stderr.strip()}"
        )
    if not proc.stdout.startswith("observation_date,"):
        raise RuntimeError(f"FRED returned non-CSV for {series_id}")
    cache.write_text(proc.stdout)
    return load_price_csv(cache)


def load_ohlc_csv(path: str | Path) -> pd.DataFrame:
    """Load a Yahoo-style OHLCV CSV with raw close and adjusted close."""
    raw = pd.read_csv(path)
    normalized = {str(column).strip().lower(): column for column in raw.columns}

    def column(*names: str) -> str | None:
        return next(
            (normalized[name] for name in names if name in normalized), None
        )

    date_col = column(*DATE_COLUMNS) or raw.columns[0]
    close_col = column("close")
    adj_col = column("adj close", "adj_close", "adjusted close") or close_col
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce"),
            "open": pd.to_numeric(raw.get(column("open")), errors="coerce")
            if column("open")
            else pd.to_numeric(raw[close_col], errors="coerce"),
            "high": pd.to_numeric(raw.get(column("high")), errors="coerce")
            if column("high")
            else pd.to_numeric(raw[close_col], errors="coerce"),
            "low": pd.to_numeric(raw.get(column("low")), errors="coerce")
            if column("low")
            else pd.to_numeric(raw[close_col], errors="coerce"),
            "close": pd.to_numeric(raw[close_col], errors="coerce"),
            "adj_close": pd.to_numeric(raw[adj_col], errors="coerce"),
            "volume": pd.to_numeric(raw.get(column("volume")), errors="coerce")
            if column("volume")
            else 0.0,
        }
    )
    frame = frame.dropna(subset=["date", "close", "adj_close"])
    frame = frame[frame["close"] > 0]
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    return frame.reset_index(drop=True)


def load_env_file(path: Path = AI_ENV_PATH) -> None:
    """Load KEY=VALUE pairs from ai/.env without overwriting exported env."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def api_key(name: str) -> str:
    load_env_file()
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}; add it to ai/.env")
    return value


def _curl_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict | list:
    cmd = ["curl", "--http1.1", "-sS", "--max-time", str(timeout), "-A", STOCKANALYSIS_UA]
    for key, value in (headers or {}).items():
        cmd += ["-H", f"{key}: {value}"]
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"API curl failed: {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        raise RuntimeError(f"Non-JSON API response: {proc.stdout[:200]}") from exc


def _save_yahoo_csv(
    frame: pd.DataFrame,
    cache: Path,
) -> pd.DataFrame:
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.sort_values("Date").drop_duplicates("Date", keep="last")
    frame.to_csv(cache, index=False)
    return load_ohlc_csv(cache)


def fetch_twelve_data_monthly(
    symbol: str,
    cache_dir: str | Path,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    cache = Path(cache_dir) / f"{symbol.upper()}_monthly.csv"
    if cache.exists() and not refresh:
        return load_ohlc_csv(cache)
    key = api_key("TWELVEDATA_API_KEY")
    url = (
        "https://api.twelvedata.com/time_series?"
        f"symbol={url_quote(symbol)}&interval=1month&outputsize=5000"
        f"&apikey={url_quote(key)}"
    )
    payload = _curl_json(url)
    if not isinstance(payload, dict) or "values" not in payload:
        raise RuntimeError(f"Twelve Data failed for {symbol}: {str(payload)[:200]}")
    rows = []
    for row in reversed(payload["values"]):
        rows.append(
            {
                "Date": row["datetime"],
                "Open": float(row["open"]),
                "High": float(row["high"]),
                "Low": float(row["low"]),
                "Close": float(row["close"]),
                "Adj Close": float(row["close"]),
                "Volume": float(row.get("volume") or 0.0),
            }
        )
    return _save_yahoo_csv(pd.DataFrame(rows), cache)


def fetch_alpha_vantage_monthly(
    symbol: str,
    cache_dir: str | Path,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    cache = Path(cache_dir) / f"{symbol.upper()}_monthly.csv"
    if cache.exists() and not refresh:
        return load_ohlc_csv(cache)
    key = api_key("ALPHAVANTAGE_API_KEY")
    url = (
        "https://www.alphavantage.co/query?function=TIME_SERIES_MONTHLY_ADJUSTED"
        f"&symbol={url_quote(symbol)}&apikey={url_quote(key)}"
    )
    payload = _curl_json(url)
    series = payload.get("Monthly Adjusted Time Series") if isinstance(payload, dict) else None
    if not series:
        raise RuntimeError(f"Alpha Vantage failed for {symbol}: {str(payload)[:220]}")
    rows = []
    for day, row in sorted(series.items()):
        rows.append(
            {
                "Date": day,
                "Open": float(row["1. open"]),
                "High": float(row["2. high"]),
                "Low": float(row["3. low"]),
                "Close": float(row["4. close"]),
                "Adj Close": float(row["5. adjusted close"]),
                "Volume": float(row["6. volume"]),
            }
        )
    return _save_yahoo_csv(pd.DataFrame(rows), cache)


def fetch_eodhd_daily(
    symbol: str,
    exchange: str,
    cache_dir: str | Path,
    *,
    from_date: str,
    to_date: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    ticker = f"{symbol.upper()}.{exchange.upper()}"
    cache = Path(cache_dir) / f"{symbol.upper()}_{exchange.upper()}_daily.csv"
    if cache.exists() and not refresh:
        return load_ohlc_csv(cache)
    key = api_key("EODHD_API_KEY")
    url = (
        f"https://eodhd.com/api/eod/{url_quote(ticker)}?api_token={url_quote(key)}"
        f"&fmt=json&from={from_date}"
        + (f"&to={to_date}" if to_date else "")
    )
    payload = _curl_json(url)
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"EODHD failed for {ticker}: {str(payload)[:220]}")
    rows = []
    for row in payload:
        adj = float(row.get("adjusted_close", row["close"]))
        close = float(row["close"])
        ratio = adj / close if close else 1.0
        rows.append(
            {
                "Date": row["date"],
                "Open": float(row["open"]) * ratio,
                "High": float(row["high"]) * ratio,
                "Low": float(row["low"]) * ratio,
                "Close": close,
                "Adj Close": adj,
                "Volume": float(row.get("volume") or 0.0),
            }
        )
    return _save_yahoo_csv(pd.DataFrame(rows), cache)


def fetch_tiingo_daily(
    symbol: str,
    cache_dir: str | Path,
    *,
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    cache = Path(cache_dir) / f"{symbol.upper()}_daily.csv"
    if cache.exists() and not refresh:
        return load_ohlc_csv(cache)
    key = api_key("TIINGO_API_KEY")
    url = (
        f"https://api.tiingo.com/tiingo/daily/{url_quote(symbol)}/prices"
        f"?startDate={start_date}&token={url_quote(key)}"
        + (f"&endDate={end_date}" if end_date else "")
    )
    payload = _curl_json(url)
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"Tiingo failed for {symbol}: {str(payload)[:220]}")
    rows = []
    for row in payload:
        rows.append(
            {
                "Date": str(row["date"])[:10],
                "Open": float(row["open"]),
                "High": float(row["high"]),
                "Low": float(row["low"]),
                "Close": float(row["close"]),
                "Adj Close": float(row.get("adjClose", row["close"])),
                "Volume": float(row.get("volume") or 0.0),
            }
        )
    return _save_yahoo_csv(pd.DataFrame(rows), cache)


def fetch_stockanalysis_history(
    symbol: str,
    *,
    period: str = "Monthly",
    range_: str = "10Y",
    cache_dir: str | Path,
    refresh: bool = False,
    kind: str = "e",
) -> pd.DataFrame:
    """Fetch free ETF/stock OHLC history from stockanalysis.com and cache it."""
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f"{symbol.upper()}_{period.lower()}.csv"
    if cache.exists() and not refresh:
        return load_ohlc_csv(cache)

    url = (
        f"https://stockanalysis.com/api/symbol/{kind}/{symbol.upper()}/history"
        f"?range={range_}&period={period}"
    )
    proc = subprocess.run(
        [
            "curl",
            "--http1.1",
            "-sS",
            "--fail",
            "--max-time",
            "30",
            "-A",
            STOCKANALYSIS_UA,
            "-H",
            "Accept: application/json, text/plain, */*",
            "-H",
            f"Referer: https://stockanalysis.com/etf/{symbol.lower()}/history/",
            url,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"stockanalysis fetch failed for {symbol}: {proc.stderr.strip()}"
        )
    import json

    payload = json.loads(proc.stdout)
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"stockanalysis returned no rows for {symbol}: {str(payload)[:160]}")
    frame = pd.DataFrame(
        [
            {
                "Date": row["t"],
                "Open": row.get("o"),
                "High": row.get("h"),
                "Low": row.get("l"),
                "Close": row.get("c"),
                "Adj Close": row.get("a", row.get("c")),
                "Volume": row.get("v"),
            }
            for row in rows
        ]
    ).sort_values("Date")
    frame.to_csv(cache, index=False)
    return load_ohlc_csv(cache)
