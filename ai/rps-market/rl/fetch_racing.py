"""Fetch real horse-racing results + SP odds for 3 UK/Ireland tracks.

Source: Sporting Life results pages (public HTML with __NEXT_DATA__ JSON).
Scans day pages in a date range, keeps meetings at Ascot, Newmarket and
Leopardstown, then fetches each race page for runners, finish positions and
starting prices (SP). Caches day/race JSON under data/real/racing_cache/ so
runs resume. Writes racing_runners.csv and racing_races.csv under data/real/.

Racing Post / Betfair historical odds are licensed; Sporting Life result
pages are used here as a public results source (SP odds only, no exchange).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "real")
CACHE_DIR = os.path.join(OUT_DIR, "racing_cache")
TRACKS = ("Ascot", "Newmarket", "Leopardstown")
TRACK_ALIASES = {
    "Ascot": "Ascot",
    "Royal Ascot": "Ascot",
    "Newmarket": "Newmarket",
    "Leopardstown": "Leopardstown",
}
FINAL_STAGES = {"WEIGHEDIN", "RESULT", "ABANDONED"}
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)
NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
NON_RUNNER = {"NONRUNNER", "WITHDRAWN"}

RACE_FIELDS = [
    "race_id",
    "date",
    "course",
    "off_time",
    "race_name",
    "race_class",
    "age",
    "distance",
    "going",
    "surface",
    "handicap",
    "runner_count",
    "winner_odds",
]
RUNNER_FIELDS = [
    "race_id",
    "date",
    "course",
    "horse",
    "horse_id",
    "age",
    "sex",
    "weight_lbs",
    "draw",
    "jockey",
    "trainer",
    "sp",
    "finish_position",
    "last_ran_days",
    "form",
]

_last_request = 0.0


def curl(url: str, delay: float) -> str:
    global _last_request
    wait = delay - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    for attempt in range(3):
        try:
            return subprocess.check_output(
                ["curl", "-sL", "--max-time", "30", "-A", UA, "-H", "Accept-Language: en-GB", url],
                text=True,
            )
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def page_props(html: str) -> dict:
    match = NEXT_DATA_RE.search(html)
    if not match:
        raise ValueError("no __NEXT_DATA__")
    return json.loads(match.group(1))["props"]["pageProps"]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_sp(text) -> float | None:
    if text is None:
        return None
    text = str(text).strip().lower().replace(" ", "")
    if not text or text in {"sp", "-", ""}:
        return None
    if text in {"evens", "evs", "1/1"}:
        return 2.0
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if match:
        num, den = int(match.group(1)), int(match.group(2))
        if den == 0:
            return None
        return round(1.0 + num / den, 3)
    try:
        return float(text)
    except ValueError:
        return None


def parse_weight(text) -> float | None:
    if not text:
        return None
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(text))
    if match:
        return float(int(match.group(1)) * 14 + int(match.group(2)))
    try:
        return float(text)
    except ValueError:
        return None


def day_cache_path(day: date) -> str:
    return os.path.join(CACHE_DIR, "days", f"{day.isoformat()}.json")


def scan_day(day: date, delay: float) -> list[dict]:
    path = day_cache_path(day)
    if os.path.exists(path):
        return json.load(open(path))
    url = f"https://www.sportinglife.com/racing/results/{day.isoformat()}"
    props = page_props(curl(url, delay))
    kept = []
    for meeting in props.get("meetings") or []:
        for race in meeting.get("races") or []:
            raw_course = race.get("course_name")
            course = TRACK_ALIASES.get(raw_course)
            if course is None:
                continue
            if race.get("race_stage") not in FINAL_STAGES:
                continue
            kept.append(
                {
                    "race_id": race["race_summary_reference"]["id"],
                    "date": race.get("date"),
                    "course_name": course,
                    "course_page": raw_course,
                    "name": race.get("name"),
                    "time": race.get("time"),
                    "race_class": race.get("race_class"),
                    "age": race.get("age"),
                    "distance": race.get("distance"),
                    "going": race.get("going"),
                    "surface": (race.get("course_surface") or {}).get("surface"),
                    "handicap": race.get("has_handicap"),
                    "ride_count": race.get("ride_count"),
                    "race_stage": race.get("race_stage"),
                }
            )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(kept, open(path, "w"))
    return kept


def race_cache_path(race_id) -> str:
    return os.path.join(CACHE_DIR, "races", f"{race_id}.json")


def fetch_race(meta: dict, delay: float) -> dict | None:
    path = race_cache_path(meta["race_id"])
    if os.path.exists(path):
        return json.load(open(path))
    url = (
        f"https://www.sportinglife.com/racing/results/{meta['date']}/"
        f"{slugify(meta.get('course_page') or meta['course_name'])}/"
        f"{meta['race_id']}/{slugify(meta['name'])}"
    )
    try:
        props = page_props(curl(url, delay))
    except Exception as error:  # noqa: BLE001
        print(f"race {meta['race_id']} failed: {error}", flush=True)
        return None
    race = props.get("race")
    if not race:
        return None
    payload = {
        "race_summary": race.get("race_summary"),
        "rides": race.get("rides"),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(payload, open(path, "w"))
    return payload


def parse_race(meta: dict, payload: dict) -> tuple[dict, list[dict]]:
    summary = payload.get("race_summary") or {}
    rides = payload.get("rides") or []
    runners = []
    for ride in rides:
        if ride.get("ride_status") in NON_RUNNER:
            continue
        horse = ride.get("horse") or {}
        betting = ride.get("betting") or {}
        sp = parse_sp(betting.get("current_odds"))
        if sp is None:
            continue
        runners.append(
            {
                "race_id": meta["race_id"],
                "date": meta["date"],
                "course": meta["course_name"],
                "horse": horse.get("name"),
                "horse_id": (horse.get("horse_reference") or {}).get("id"),
                "age": horse.get("age"),
                "sex": (horse.get("sex") or {}).get("type"),
                "weight_lbs": parse_weight(ride.get("handicap")),
                "draw": ride.get("draw_number"),
                "jockey": (ride.get("jockey") or {}).get("name"),
                "trainer": (ride.get("trainer") or {}).get("name"),
                "sp": sp,
                "finish_position": ride.get("finish_position"),
                "last_ran_days": horse.get("last_ran_days"),
                "form": (horse.get("formsummary") or {}).get("display_text"),
            }
        )
    winner = next((r for r in runners if r["finish_position"] == 1), None)
    race_row = {
        "race_id": meta["race_id"],
        "date": meta["date"],
        "course": meta["course_name"],
        "off_time": summary.get("time") or meta.get("time"),
        "race_name": summary.get("name") or meta.get("name"),
        "race_class": summary.get("race_class") or meta.get("race_class"),
        "age": summary.get("age") or meta.get("age"),
        "distance": summary.get("distance") or meta.get("distance"),
        "going": summary.get("going") or meta.get("going"),
        "surface": (summary.get("course_surface") or {}).get("surface")
        or meta.get("surface"),
        "handicap": summary.get("has_handicap"),
        "runner_count": len(runners),
        "winner_odds": winner["sp"] if winner else None,
    }
    return race_row, runners


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    parser.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    parser.add_argument("--delay", type=float, default=0.3)
    parser.add_argument("--max-races", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(os.path.join(CACHE_DIR, "days"), exist_ok=True)
    os.makedirs(os.path.join(CACHE_DIR, "races"), exist_ok=True)

    race_rows = []
    runner_rows = []
    day = args.start
    while day <= args.end:
        metas = scan_day(day, args.delay)
        if metas:
            print(f"{day} {len(metas)} races", flush=True)
        for meta in metas:
            if args.max_races and len(race_rows) >= args.max_races:
                break
            payload = fetch_race(meta, args.delay)
            if not payload:
                continue
            race_row, runners = parse_race(meta, payload)
            race_rows.append(race_row)
            runner_rows.extend(runners)
        if args.max_races and len(race_rows) >= args.max_races:
            break
        day += timedelta(days=1)

    # Merge with existing CSVs by race_id so incremental ranges accumulate.
    existing_races = {}
    races_path = os.path.join(OUT_DIR, "racing_races.csv")
    if os.path.exists(races_path):
        for row in csv.DictReader(open(races_path)):
            existing_races[row["race_id"]] = row
    for row in race_rows:
        existing_races[str(row["race_id"])] = row
    with open(races_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, RACE_FIELDS)
        writer.writeheader()
        writer.writerows(existing_races.values())

    existing_runners = {}
    runners_path = os.path.join(OUT_DIR, "racing_runners.csv")
    if os.path.exists(runners_path):
        for row in csv.DictReader(open(runners_path)):
            existing_runners[(row["race_id"], row["horse"])] = row
    for row in runner_rows:
        existing_runners[(str(row["race_id"]), row["horse"])] = row
    with open(runners_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, RUNNER_FIELDS)
        writer.writeheader()
        writer.writerows(existing_runners.values())
    print(
        f"races={len(existing_races)} runners={len(existing_runners)} -> {OUT_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
