"""Free point-in-time annual fundamentals from SEC XBRL company facts.

Pulls annual diluted EPS (fallback basic), weighted-average diluted shares and
derives split adjustments to match split-adjusted stock prices. All records are
dated by SEC filing date so monthly signals only use facts already filed.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd

from backtest_market import DATA_DIR

SEC_DIR = DATA_DIR / "sec"
SEC_UA = "opencode-research research@example.com"
COMMON_SPLITS = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0)


def _get_json(url: str, path: Path, *, timeout: int = 60) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "curl",
            "--http1.1",
            "-sS",
            "--fail",
            "--max-time",
            str(timeout),
            "-A",
            SEC_UA,
            "-H",
            "Accept: application/json",
            url,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SEC fetch failed {url}: {proc.stderr.strip()}")
    path.write_text(proc.stdout)
    time.sleep(0.12)
    return json.loads(proc.stdout)


def cik_map() -> dict[str, int]:
    payload = _get_json(
        "https://www.sec.gov/files/company_tickers.json",
        SEC_DIR / "company_tickers.json",
    )
    return {
        row["ticker"].upper(): int(row["cik_str"])
        for row in payload.values()
    }


def company_facts(ticker: str) -> dict:
    ciks = cik_map()
    symbol = ticker.upper()
    if symbol not in ciks:
        raise KeyError(f"No SEC CIK for {ticker}")
    cik = ciks[symbol]
    path = SEC_DIR / "companyfacts" / f"{symbol}.json"
    return _get_json(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
        path,
    )


def _annual_entries(
    facts: dict, concepts: tuple[str, ...]
) -> list[dict]:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in concepts:
        item = us_gaap.get(concept)
        if not item:
            continue
        best_out: list[dict] = []
        for unit_name, entries in item.get("units", {}).items():
            if unit_name not in ("USD/shares", "USD/shares", "USD/shares") and "share" not in unit_name.lower():
                # Keep pure/share units too; they occur in older filings.
                pass
            out = []
            for entry in entries:
                if "start" not in entry or "end" not in entry:
                    continue
                try:
                    start = pd.Timestamp(entry["start"])
                    end = pd.Timestamp(entry["end"])
                except Exception:
                    continue
                days = (end - start).days
                if days < 300 or days > 400:
                    continue
                form = str(entry.get("form", ""))
                if not form.startswith("10-K"):
                    continue
                out.append(
                    {
                        "start": start,
                        "end": end,
                        "filed": pd.Timestamp(entry["filed"]),
                        "accn": entry.get("accn"),
                        "val": float(entry["val"]),
                    }
                )
            if len(out) > len(best_out) or (
                len(out) == len(best_out) and "share" in unit_name.lower()
            ):
                best_out = out
        if best_out:
            return best_out
    return []


def _nearest_split(ratio: float) -> float:
    nearest = min(COMMON_SPLITS, key=lambda value: abs(value - ratio))
    if abs(nearest - ratio) / nearest <= 0.22:
        return nearest
    return 1.0


def annual_fundamentals(ticker: str) -> pd.DataFrame:
    """Annual EPS/shares records with split-adjusted EPS and filing dates."""
    facts = company_facts(ticker)
    eps_entries = _annual_entries(
        facts,
        (
            "EarningsPerShareDiluted",
            "EarningsPerShareBasic",
            "EarningsPerShareBasicAndDiluted",
        ),
    )
    share_entries = _annual_entries(
        facts,
        (
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic",
            "CommonStockSharesOutstanding",
        ),
    )
    if not eps_entries:
        raise RuntimeError(f"No annual EPS facts for {ticker}")
    share_lookup = {
        (entry["accn"], entry["end"]): entry["val"] for entry in share_entries
    }
    records = []
    for entry in eps_entries:
        shares = share_lookup.get((entry["accn"], entry["end"]))
        if shares is None:
            # Foreign/older filings may not share the accession; match end.
            matches = [
                item["val"] for item in share_entries if item["end"] == entry["end"]
            ]
            shares = matches[-1] if matches else float("nan")
        records.append(
            {
                "filed": entry["filed"],
                "end": entry["end"],
                "eps": entry["val"],
                "shares": shares,
            }
        )
    frame = pd.DataFrame(records).drop_duplicates(["end", "filed"])
    # Use the first filing for each fiscal year (original as-reported basis) so
    # restatements cannot leak backward and split adjustment is unambiguous.
    frame = (
        frame.sort_values(["end", "filed"])
        .groupby("end", as_index=False)
        .first()
        .sort_values("end")
        .reset_index(drop=True)
    )

    # Detect splits from year-over-year diluted share-count jumps in original
    # filings, then convert each year's EPS to the current split-adjusted basis
    # used by the price series.
    yearly = frame.dropna(subset=["shares"]).reset_index(drop=True)
    split_at: dict[pd.Timestamp, float] = {}
    for index in range(1, len(yearly)):
        previous = float(yearly.loc[index - 1, "shares"])
        current = float(yearly.loc[index, "shares"])
        if previous <= 0 or current <= 0:
            continue
        ratio = current / previous
        if ratio > 1.35:
            factor = _nearest_split(ratio)
            if factor > 1.0:
                split_at[yearly.loc[index, "end"]] = factor

    factors_after: dict[pd.Timestamp, float] = {}
    cumulative = 1.0
    for end in sorted(yearly["end"], reverse=True):
        factors_after[end] = cumulative
        cumulative *= split_at.get(end, 1.0)

    frame["split_factor_after"] = frame["end"].map(factors_after).fillna(1.0)
    frame["adj_eps"] = frame["eps"] / frame["split_factor_after"]
    frame["available"] = frame["filed"] + pd.Timedelta(days=1)
    frame = frame.sort_values("available").reset_index(drop=True)
    return frame


def fetch_universe_fundamentals(tickers: list[str]) -> dict[str, pd.DataFrame]:
    return {ticker.upper(): annual_fundamentals(ticker) for ticker in tickers}
