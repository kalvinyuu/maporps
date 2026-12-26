"""Fetch real English Premier League results + bookmaker/Betfair odds.

Source: football-data.co.uk season CSVs (E0.csv), which include results and
B365 (bookmaker) plus BFE (Betfair Exchange) 1X2 prices. Uses curl because the
local pyenv's ssl module is broken. Writes data/real/epl_matches.csv.
"""
from __future__ import annotations

import csv
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "real")
OUT_PATH = os.path.join(OUT_DIR, "epl_matches.csv")
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
FIELDS = [
    "season",
    "date",
    "time",
    "home",
    "away",
    "fthg",
    "ftag",
    "ftr",
    "b365h",
    "b365d",
    "b365a",
    "bfeh",
    "bfed",
    "bfea",
    "avgh",
    "avgd",
    "avga",
    "maxh",
    "maxd",
    "maxa",
]


def curl(url: str) -> str:
    return subprocess.check_output(
        ["curl", "-sL", "--max-time", "40", "-A", "Mozilla/5.0", url], text=True
    )


def parse_float(text: str) -> str:
    return text.strip() if text and text.strip() else ""


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for season in SEASONS:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
        text = curl(url)
        reader = csv.DictReader(text.lstrip("\ufeff").splitlines())
        count = 0
        for rec in reader:
            if rec.get("FTR") not in ("H", "D", "A"):
                continue
            b365 = [parse_float(rec.get(k, "")) for k in ("B365H", "B365D", "B365A")]
            bfe = [parse_float(rec.get(k, "")) for k in ("BFEH", "BFED", "BFEA")]
            avg = [parse_float(rec.get(k, "")) for k in ("AvgH", "AvgD", "AvgA")]
            mx = [parse_float(rec.get(k, "")) for k in ("MaxH", "MaxD", "MaxA")]
            if not all(b365):
                continue
            rows.append(
                {
                    "season": season,
                    "date": rec.get("Date", "").strip(),
                    "time": rec.get("Time", "").strip(),
                    "home": rec.get("HomeTeam", "").strip(),
                    "away": rec.get("AwayTeam", "").strip(),
                    "fthg": rec.get("FTHG", "").strip(),
                    "ftag": rec.get("FTAG", "").strip(),
                    "ftr": rec.get("FTR", "").strip(),
                    "b365h": b365[0],
                    "b365d": b365[1],
                    "b365a": b365[2],
                    "bfeh": bfe[0] if all(bfe) else "",
                    "bfed": bfe[1] if all(bfe) else "",
                    "bfea": bfe[2] if all(bfe) else "",
                    "avgh": avg[0] if all(avg) else "",
                    "avgd": avg[1] if all(avg) else "",
                    "avga": avg[2] if all(avg) else "",
                    "maxh": mx[0] if all(mx) else "",
                    "maxd": mx[1] if all(mx) else "",
                    "maxa": mx[2] if all(mx) else "",
                }
            )
            count += 1
        print(f"{season}: {count} matches", flush=True)
    with open(OUT_PATH, "w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
