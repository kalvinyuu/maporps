"""Real-data forecast models: English Premier League 1X2 + 3 UK/IE tracks.

EPL: multinomial logistic regression on pre-match Elo / form / goal features,
trained on 2020-21..2023-24, validated/held out on 2024-25 and 2025-26.
Horses: one conditional-logit winner model per track (Ascot, Newmarket,
Leopardstown) on runner features (SP, draw, weight, age, layoff, recent form,
causal jockey/trainer/horse strike rates), chronological split per track.

Predictions and metrics are written under data/real/; RL/betting code reads
the prediction CSVs. No future information is used in any feature.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "real")
REPORT_PATH = os.path.join(DATA_DIR, "real_models_report.json")
EPL_PRED_PATH = os.path.join(DATA_DIR, "epl_model_predictions.csv")
RACING_PRED_PATH = os.path.join(DATA_DIR, "racing_model_predictions.csv")

EPL_TRAIN_SEASONS = {"1920", "2021", "2122", "2223", "2324"}
EPL_HOLDOUT_SEASONS = {"2425", "2526"}
TRACKS = ("Ascot", "Newmarket", "Leopardstown")


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shift = logits - logits.max(axis=-1, keepdims=True)
    return shift - np.log(np.exp(shift).sum(axis=-1, keepdims=True))


def _parse_date_epl(text: str) -> datetime:
    return datetime.strptime(text.strip(), "%d/%m/%Y")


def load_epl(path: str) -> list[dict]:
    rows = []
    with open(path) as handle:
        for rec in csv.DictReader(handle):
            try:
                row = {
                    "season": rec["season"],
                    "date": rec["date"],
                    "time": rec["time"],
                    "home": rec["home"],
                    "away": rec["away"],
                    "fthg": int(rec["fthg"]),
                    "ftag": int(rec["ftag"]),
                    "ftr": rec["ftr"],
                    "b365": [float(rec["b365h"]), float(rec["b365d"]), float(rec["b365a"])],
                    "bfe": (
                        [float(rec["bfeh"]), float(rec["bfed"]), float(rec["bfea"])]
                        if rec.get("bfeh")
                        else None
                    ),
                    "avg": (
                        [float(rec["avgh"]), float(rec["avgd"]), float(rec["avga"])]
                        if rec.get("avgh")
                        else None
                    ),
                    "max": (
                        [float(rec["maxh"]), float(rec["maxd"]), float(rec["maxa"])]
                        if rec.get("maxh")
                        else None
                    ),
                }
            except (KeyError, ValueError):
                continue
            rows.append(row)
    rows.sort(key=lambda r: (_parse_date_epl(r["date"]), r.get("time", ""), r["home"]))
    return rows


def build_epl_features(rows: list[dict]) -> np.ndarray:
    elo = defaultdict(lambda: 1500.0)
    results = defaultdict(list)  # points last 5
    goals_for = defaultdict(list)
    goals_against = defaultdict(list)
    feats = []
    for row in rows:
        home, away = row["home"], row["away"]
        eh, ea = elo[home], elo[away]

        def form(team):
            recent = results[team][-5:]
            return sum(recent) / max(1, len(recent)) if recent else 1.0

        def avg(lst):
            return sum(lst[-10:]) / max(1, len(lst[-10:])) if lst else 1.3

        feats.append(
            [
                1.0,
                (eh - ea) / 100.0,
                (eh - 1500.0) / 100.0,
                (ea - 1500.0) / 100.0,
                form(home),
                form(away),
                avg(goals_for[home]),
                avg(goals_against[home]),
                avg(goals_for[away]),
                avg(goals_against[away]),
            ]
        )
        gh, ga = row["fthg"], row["ftag"]
        score_h = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        expected = 1.0 / (1.0 + 10.0 ** (-((eh + 60.0) - ea) / 400.0))
        margin = 1.0 + math.log1p(abs(gh - ga))
        elo[home] = eh + 20.0 * margin * (score_h - expected)
        elo[away] = ea + 20.0 * margin * ((1.0 - score_h) - (1.0 - expected))
        pts_h = 3 if score_h == 1.0 else 1 if score_h == 0.5 else 0
        pts_a = 3 if score_h == 0.0 else 1 if score_h == 0.5 else 0
        results[home].append(pts_h)
        results[away].append(pts_a)
        goals_for[home].append(gh)
        goals_against[home].append(ga)
        goals_for[away].append(ga)
        goals_against[away].append(gh)
    return np.array(feats, dtype=np.float64)


def _metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    probs = np.clip(probs, 1e-9, 1.0)
    n = len(labels)
    logloss = -np.mean(np.log(probs[np.arange(n), labels]))
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), labels] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    acc = float(np.mean(probs.argmax(axis=1) == labels))
    return {"n": n, "logloss": float(logloss), "brier": brier, "accuracy": acc}


def train_epl(rows: list[dict]) -> tuple[dict, list[dict]]:
    x = build_epl_features(rows)
    label_map = {"H": 0, "D": 1, "A": 2}
    y = np.array([label_map[r["ftr"]] for r in rows])
    train_mask = np.array([r["season"] in EPL_TRAIN_SEASONS for r in rows])
    xt = torch.tensor(x[train_mask], dtype=torch.float32)
    yt = torch.tensor(y[train_mask], dtype=torch.long)
    torch.manual_seed(7)
    model = nn.Linear(x.shape[1], 3)
    opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(400):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        model_probs = torch.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=-1).numpy()

    report = {
        "model": "epl_multinomial_logistic",
        "features": x.shape[1],
        "splits": {},
        "market_b365": {},
        "market_bfe": {},
    }
    for name, seasons in [("train", EPL_TRAIN_SEASONS), ("holdout_2425", {"2425"}), ("holdout_2526", {"2526"})]:
        mask = np.array([r["season"] in seasons for r in rows])
        if mask.sum() == 0:
            continue
        report["splits"][name] = _metrics(model_probs[mask], y[mask])
        b365 = np.array([r["b365"] for r in rows])[mask]
        b365p = (1.0 / b365) / (1.0 / b365).sum(axis=1, keepdims=True)
        report["market_b365"][name] = _metrics(b365p, y[mask])
        bfe_idx = [i for i, r in enumerate(rows) if r["season"] in seasons and r.get("bfe")]
        if bfe_idx:
            bfe = np.array([rows[i]["bfe"] for i in bfe_idx])
            bfep = (1.0 / bfe) / (1.0 / bfe).sum(axis=1, keepdims=True)
            report["market_bfe"][name] = _metrics(bfep, y[bfe_idx])

    preds = []
    for i, row in enumerate(rows):
        probs = model_probs[i]
        preds.append(
            {
                "season": row["season"],
                "date": row["date"],
                "time": row["time"],
                "home": row["home"],
                "away": row["away"],
                "ftr": row["ftr"],
                "model_h": round(float(probs[0]), 5),
                "model_d": round(float(probs[1]), 5),
                "model_a": round(float(probs[2]), 5),
                "b365h": row["b365"][0],
                "b365d": row["b365"][1],
                "b365a": row["b365"][2],
                "bfeh": row["bfe"][0] if row.get("bfe") else "",
                "bfed": row["bfe"][1] if row.get("bfe") else "",
                "bfea": row["bfe"][2] if row.get("bfe") else "",
            }
        )
    return report, preds


def load_racing() -> tuple[list[dict], dict]:
    runners_by_race = defaultdict(list)
    with open(os.path.join(DATA_DIR, "racing_runners.csv")) as handle:
        for rec in csv.DictReader(handle):
            try:
                rec2 = {
                    "race_id": rec["race_id"],
                    "date": rec["date"],
                    "course": rec["course"],
                    "horse": rec["horse"],
                    "age": float(rec["age"]) if rec["age"] else 4.0,
                    "weight_lbs": float(rec["weight_lbs"]) if rec["weight_lbs"] else 133.0,
                    "draw": float(rec["draw"]) if rec["draw"] else 0.0,
                    "jockey": rec["jockey"],
                    "trainer": rec["trainer"],
                    "sp": float(rec["sp"]),
                    "pos": int(rec["finish_position"]) if rec["finish_position"] else 0,
                    "last_ran_days": float(rec["last_ran_days"])
                    if rec["last_ran_days"]
                    else 0.0,
                    "form": rec.get("form") or "",
                }
            except (KeyError, ValueError):
                continue
            runners_by_race[rec2["race_id"]].append(rec2)
    races = []
    with open(os.path.join(DATA_DIR, "racing_races.csv")) as handle:
        for rec in csv.DictReader(handle):
            rid = rec["race_id"]
            runners = runners_by_race.pop(rid, [])
            if len(runners) < 2:
                continue
            if sum(1 for r in runners if r["pos"] == 1) != 1:
                continue
            races.append(
                {
                    "race_id": rid,
                    "date": rec["date"],
                    "off_time": rec.get("off_time") or "",
                    "course": rec["course"],
                    "race_class": rec.get("race_class") or "",
                    "going": rec.get("going") or "",
                    "handicap": rec.get("handicap") or "",
                    "runners": runners,
                }
            )
    races.sort(key=lambda r: (r["date"], r["off_time"], r["race_id"]))
    return races


# Runner feature order (shared across track models).
RACING_FEATURE_NAMES = [
    "intercept",
    "log_market_prob",
    "market_prob",
    "draw_frac",
    "weight_frac",
    "age_frac",
    "layoff_frac",
    "form_win_rate",
    "form_top3_rate",
    "jockey_win_rate",
    "trainer_win_rate",
    "horse_win_rate",
    "field_frac",
    "class_num",
    "handicap_flag",
]


def _parse_form(form: str) -> tuple[float, float]:
    digits = [int(ch) for ch in re.findall(r"[0-9]", form or "")][-6:]
    if not digits:
        return 0.1, 0.25
    wins = sum(1 for d in digits if d == 1) / len(digits)
    top3 = sum(1 for d in digits if 0 < d <= 3) / len(digits)
    return wins, top3


def build_racing_races(races: list[dict]) -> tuple[list[dict], dict]:
    jockey_stats = defaultdict(lambda: [0, 0])
    trainer_stats = defaultdict(lambda: [0, 0])
    horse_stats = defaultdict(lambda: [0, 0])
    out = []
    for race in races:
        runners = race["runners"]
        field = len(runners)
        inv = np.array([1.0 / r["sp"] for r in runners])
        market_probs = inv / inv.sum()
        feats = []
        for idx, runner in enumerate(runners):
            j_w, j_n = jockey_stats[runner["jockey"]]
            t_w, t_n = trainer_stats[runner["trainer"]]
            h_w, h_n = horse_stats[(runner["horse"], runner["trainer"])]
            form_w, form_t3 = _parse_form(runner["form"])
            try:
                cls = float(re.findall(r"\d+", race["race_class"])[0])
            except (IndexError, ValueError):
                cls = 4.0
            feats.append(
                [
                    1.0,
                    math.log(max(market_probs[idx], 1e-5)),
                    float(market_probs[idx]),
                    runner["draw"] / max(1.0, field),
                    (runner["weight_lbs"] - 133.0) / 20.0,
                    (runner["age"] - 4.0) / 2.0,
                    min(runner["last_ran_days"], 180.0) / 30.0,
                    form_w,
                    form_t3,
                    (j_w + 1.0) / (j_n + 5.0),
                    (t_w + 1.0) / (t_n + 5.0),
                    (h_w + 1.0) / (h_n + 5.0),
                    field / 10.0,
                    cls / 5.0,
                    1.0 if str(race["handicap"]).lower() == "true" else 0.0,
                ]
            )
        out.append(
            {
                "race_id": race["race_id"],
                "date": race["date"],
                "course": race["course"],
                "field": field,
                "runners": runners,
                "market_probs": market_probs,
                "features": np.array(feats, dtype=np.float64),
                "winner": next(i for i, r in enumerate(runners) if r["pos"] == 1),
            }
        )
        for runner in runners:
            win = runner["pos"] == 1
            for stats, key in (
                (jockey_stats, runner["jockey"]),
                (trainer_stats, runner["trainer"]),
                (horse_stats, (runner["horse"], runner["trainer"])),
            ):
                stats[key][1] += 1
                if win:
                    stats[key][0] += 1
    return out, {}


def train_racing_models(races: list[dict]) -> tuple[dict, list[dict]]:
    report = {"model": "per_track_conditional_logit", "tracks": {}}
    preds = []
    feature_dim = len(RACING_FEATURE_NAMES)
    for track in TRACKS:
        track_races = [r for r in races if r["course"] == track]
        if not track_races:
            report["tracks"][track] = {"races": 0}
            continue
        dates = sorted({r["date"] for r in track_races})
        years = sorted({r["date"][:4] for r in track_races})
        if len(years) >= 2:
            # Earlier years train, the latest year is the held-out test set.
            cutoff = f"{years[-2]}-12-31"
        else:
            # Last ~35% of race dates are held out for out-of-sample evaluation.
            cut_idx = max(0, int(len(dates) * 0.65) - 1)
            cutoff = dates[cut_idx]
        train_races = [r for r in track_races if r["date"] <= cutoff]
        test_races = [r for r in track_races if r["date"] > cutoff]
        if len(test_races) == 0 and len(train_races) > 4:
            split = len(track_races) - max(1, len(track_races) // 3)
            train_races, test_races = track_races[:split], track_races[split:]
        if len(train_races) < 3:
            report["tracks"][track] = {
                "races": len(track_races),
                "train_races": len(train_races),
                "test_races": len(test_races),
                "note": "too few races to fit",
            }
            for race in track_races:
                for i, runner in enumerate(race["runners"]):
                    preds.append(_racing_pred_row(race, i, float(race["market_probs"][i]), "insufficient"))
            continue

        torch.manual_seed(11)
        linear = nn.Linear(feature_dim, 1)
        opt = torch.optim.Adam(linear.parameters(), lr=0.05, weight_decay=2e-2)
        tensors = [
            (
                torch.tensor(r["features"], dtype=torch.float32),
                r["winner"],
            )
            for r in train_races
        ]
        for _ in range(300):
            opt.zero_grad()
            losses = []
            for x, winner in tensors:
                logits = linear(x).squeeze(-1)
                losses.append(nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([winner])))
            loss = torch.stack(losses).mean()
            loss.backward()
            opt.step()

        def predict(race):
            with torch.no_grad():
                logits = linear(torch.tensor(race["features"], dtype=torch.float32)).squeeze(-1)
                probs = torch.softmax(logits, dim=0).numpy()
            return probs

        report["tracks"][track] = {
            "races": len(track_races),
            "train_races": len(train_races),
            "test_races": len(test_races),
            "cutoff": cutoff,
        }
        for name, subset in [("train", train_races), ("test", test_races)]:
            if not subset:
                continue
            model_probs = [predict(r) for r in subset]
            market_probs = [r["market_probs"] for r in subset]
            y = [r["winner"] for r in subset]

            def cond_metrics(prob_list):
                nll, brier = [], []
                for probs, race, winner in zip(prob_list, subset, y):
                    probs = np.clip(probs, 1e-9, 1.0)
                    probs = probs / probs.sum()
                    nll.append(-math.log(float(probs[winner])))
                    onehot = np.zeros(len(probs))
                    onehot[winner] = 1.0
                    brier.append(float(np.mean((probs - onehot) ** 2)))
                fav_hits = sum(
                    int(np.argmax(probs) == winner) for probs, winner in zip(prob_list, y)
                ) / len(y)
                return {
                    "n_races": len(subset),
                    "logloss": float(np.mean(nll)),
                    "brier": float(np.mean(brier)),
                    "top_pick_accuracy": float(fav_hits),
                }

            report["tracks"][track][f"{name}_model"] = cond_metrics(model_probs)
            report["tracks"][track][f"{name}_market"] = cond_metrics(market_probs)
            if name == "test":
                for race, probs in zip(subset, model_probs):
                    for i in range(len(race["runners"])):
                        preds.append(
                            _racing_pred_row(race, i, float(probs[i]), "test")
                        )
            else:
                # Save in-sample train predictions too, flagged for training only.
                for race, probs in zip(subset, model_probs):
                    for i in range(len(race["runners"])):
                        preds.append(
                            _racing_pred_row(race, i, float(probs[i]), "train")
                        )
    return report, preds


def _racing_pred_row(race: dict, idx: int, model_prob: float, split: str) -> dict:
    runner = race["runners"][idx]
    return {
        "race_id": race["race_id"],
        "date": race["date"],
        "course": race["course"],
        "horse": runner["horse"],
        "sp": runner["sp"],
        "model_prob": round(model_prob, 6),
        "market_prob": round(float(race["market_probs"][idx]), 6),
        "winner": 1 if runner["pos"] == 1 else 0,
        "split": split,
    }


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    report: dict = {}
    epl_path = os.path.join(DATA_DIR, "epl_matches.csv")
    if os.path.exists(epl_path):
        epl_rows = load_epl(epl_path)
        epl_report, epl_preds = train_epl(epl_rows)
        report["epl"] = epl_report
        fields = list(epl_preds[0].keys())
        with open(EPL_PRED_PATH, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(epl_preds)
        print("EPL:", json.dumps(epl_report["splits"], indent=2))
        print("EPL market b365:", json.dumps(epl_report["market_b365"], indent=2))

    racing_runners = os.path.join(DATA_DIR, "racing_runners.csv")
    racing_races = os.path.join(DATA_DIR, "racing_races.csv")
    if os.path.exists(racing_runners) and os.path.exists(racing_races):
        races, _ = build_racing_races(load_racing())
        racing_report, racing_preds = train_racing_models(races)
        report["racing"] = racing_report
        with open(RACING_PRED_PATH, "w", newline="") as handle:
            fields = [
                "race_id",
                "date",
                "course",
                "horse",
                "sp",
                "model_prob",
                "market_prob",
                "winner",
                "split",
            ]
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(racing_preds)
        print("Racing:", json.dumps(racing_report, indent=2))

    with open(REPORT_PATH, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"saved report -> {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
