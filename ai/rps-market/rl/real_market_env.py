"""Combined real-market betting env: 3 UK/IE horse tracks + EPL, MAPPO-ready.

Loads out-of-sample model predictions from real_models.py plus real odds:
- Horse races (Ascot/Newmarket/Leopardstown): real Sporting Life starting
  prices (SP), real race results, per-track model win probabilities. Only
  bookmaker back (value) bets are allowed; no exchange prices exist for horses.
- EPL: B365 bookmaker 1X2 odds, Betfair Exchange BFE 1X2 back prices, real
  results and EPL model probabilities. Exchange lay odds are approximated as
  BFE back * (1 + LAY_SPREAD). All ops available (matched, book value,
  back/lay exchange).

Both sports share one bankroll per seat in the same event stream.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np

MAX_OUTCOMES = 8
OP_WAIT = 0
OP_MATCHED = 1
OP_BOOK = 2
OP_BACK_EX = 3
OP_LAY_EX = 4
OP_COUNT = 5
OP_NAMES = ["wait", "matched", "book_back", "back_ex", "lay_ex"]
STAKE_BUCKETS = 8
STAKE_FRACS = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
INITIAL_BANKROLL = 1000.0
COMMISSION = 0.05
MIN_STAKE = 1.0
BOOK_CAP_FRAC = 0.05
EX_LIQUIDITY_FRAC = 0.3
LAY_SPREAD = 0.02
SPORT_NAMES = ("Ascot", "Newmarket", "Leopardstown", "EPL")
GLOBAL_FEATURES = 11
OUTCOME_FEATURES = 12
OBS_DIM = GLOBAL_FEATURES + MAX_OUTCOMES * OUTCOME_FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.join(ROOT, "data", "real")


def equal_profit_lay_stake(back_stake, back_odds, lay_odds, commission=COMMISSION):
    denom = lay_odds - commission
    if denom <= 0:
        return 0.0
    return back_stake * back_odds / denom


def matched_roi(back_odds, lay_odds, commission=COMMISSION):
    denom = lay_odds - commission
    if denom <= 0:
        return -1.0
    lay_stake = equal_profit_lay_stake(1.0, back_odds, lay_odds, commission)
    win_pnl = (back_odds - 1.0) - lay_stake * (lay_odds - 1.0)
    lose_pnl = -1.0 + lay_stake * (1.0 - commission)
    return 0.5 * (win_pnl + lose_pnl)


@dataclass
class RealEvent:
    sport: int
    date: str
    label: str
    n_outcomes: int
    model_probs: list[float]
    book_odds: list[float]
    ex_back: list[float]
    ex_lay: list[float]
    liquidity: list[float]
    winner: int


@dataclass(frozen=True)
class RealMarketConfig:
    seats: int = 2
    events_per_episode: int = 18
    initial_bankroll: float = INITIAL_BANKROLL
    reward_scale: float = 100.0
    risk_penalty: float = 0.5
    ruin_penalty: float = 1.0
    sequential: bool = False


def _epl_events(season: str) -> list[RealEvent]:
    path = os.path.join(REAL_DIR, "epl_model_predictions.csv")
    if not os.path.exists(path):
        return []
    events = []
    winner_idx = {"H": 0, "D": 1, "A": 2}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            if row["season"] != season or not row.get("bfeh"):
                continue
            try:
                model = [float(row["model_h"]), float(row["model_d"]), float(row["model_a"])]
                book = [float(row["b365h"]), float(row["b365d"]), float(row["b365a"])]
                ex_back = [float(row["bfeh"]), float(row["bfed"]), float(row["bfea"])]
            except (KeyError, ValueError):
                continue
            if min(book) <= 1.0 or min(ex_back) <= 1.0:
                continue
            ex_lay = [round(odd * (1.0 + LAY_SPREAD), 3) for odd in ex_back]
            events.append(
                RealEvent(
                    sport=3,
                    date=row["date"],
                    label=f"{row['home']} v {row['away']}",
                    n_outcomes=3,
                    model_probs=model,
                    book_odds=book,
                    ex_back=ex_back,
                    ex_lay=ex_lay,
                    liquidity=[EX_LIQUIDITY_FRAC * INITIAL_BANKROLL] * 3,
                    winner=winner_idx[row["ftr"]],
                )
            )
    return events


def _racing_events(split: str) -> list[RealEvent]:
    path = os.path.join(REAL_DIR, "racing_model_predictions.csv")
    if not os.path.exists(path):
        return []
    by_race: dict[str, list[dict]] = {}
    meta: dict[str, tuple[str, str]] = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            rid = row["race_id"]
            by_race.setdefault(rid, []).append(row)
            meta[rid] = (row["date"], row["course"])
    kind_map = {"Ascot": 0, "Newmarket": 1, "Leopardstown": 2}
    events = []
    for rid, runners in by_race.items():
        date, course = meta[rid]
        runners.sort(key=lambda r: float(r["sp"]))
        chosen = runners[:MAX_OUTCOMES]
        if len(chosen) < 2:
            continue
        winner = -1
        for i, runner in enumerate(chosen):
            if runner["winner"] == "1":
                winner = i
                break
        events.append(
            RealEvent(
                sport=kind_map[course],
                date=date,
                label=f"{course} {date} race {rid}",
                n_outcomes=len(chosen),
                model_probs=[float(r["model_prob"]) for r in chosen],
                book_odds=[float(r["sp"]) for r in chosen],
                ex_back=[0.0] * len(chosen),
                ex_lay=[0.0] * len(chosen),
                liquidity=[0.0] * len(chosen),
                winner=winner,
            )
        )
    events.sort(key=lambda e: (e.date, e.label))
    return events


def load_real_event_splits() -> dict[str, list[RealEvent]]:
    """Train: EPL 2024-25 + early 2025 horse holdout (all out-of-sample model).
    Test: EPL 2025-26 + later 2025 horse holdout."""
    epl_train = _epl_events("2425")
    epl_test = _epl_events("2526")
    horse_all = _racing_events("test")  # 2025 model holdout
    horse_dates = sorted({e.date for e in horse_all})
    if len(horse_dates) >= 2:
        cutoff = horse_dates[max(0, int(len(horse_dates) * 0.6) - 1)]
        horses_train = [e for e in horse_all if e.date <= cutoff]
        horses_test = [e for e in horse_all if e.date > cutoff]
    else:
        horses_train, horses_test = horse_all, horse_all
    train_events = epl_train + horses_train
    test_events = epl_test + horses_test
    return {
        "train": train_events,
        "test": test_events,
        "epl_train": epl_train,
        "epl_test": epl_test,
        "racing_train": horses_train,
        "racing_test": horses_test,
    }


class RealMarketEnv:
    def __init__(
        self,
        events: list[RealEvent],
        config: RealMarketConfig | None = None,
        seed: int = 0,
    ) -> None:
        if not events:
            raise ValueError("RealMarketEnv needs at least one event")
        self.events = events
        self.config = config or RealMarketConfig()
        self.rng = np.random.default_rng(seed)
        self.episode_index = 0
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.start = 0
        self.t = 0
        self.event = events[0]
        self.reset()

    def _pick_start(self) -> int:
        horizon = self.config.events_per_episode
        n = len(self.events)
        if self.config.sequential:
            return (self.episode_index * horizon) % n
        if n <= horizon:
            return 0
        return int(self.rng.integers(0, n - horizon + 1))

    def reset(self) -> dict:
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.start = self._pick_start()
        self.episode_index += 1
        self.t = 0
        self.event = self.events[self.start % len(self.events)]
        return self.state([0.0] * self.config.seats, False)

    def _max_stake(self, op: int, i: int, free_cash: float, event: RealEvent) -> float:
        if i >= event.n_outcomes:
            return 0.0
        if op == OP_BOOK:
            return min(free_cash, self.config.initial_bankroll * BOOK_CAP_FRAC)
        if op == OP_BACK_EX:
            return min(free_cash, event.liquidity[i])
        if op == OP_LAY_EX:
            lay = event.ex_lay[i]
            if lay <= 1.0:
                return 0.0
            return min(event.liquidity[i], free_cash / (lay - 1.0))
        if op == OP_MATCHED:
            book = event.book_odds[i]
            lay = event.ex_lay[i]
            if book <= 1.0 or lay <= 1.0 or event.liquidity[i] <= 0:
                return 0.0
            ratio = equal_profit_lay_stake(1.0, book, lay, COMMISSION)
            if ratio <= 0:
                return 0.0
            return min(free_cash / (1.0 + ratio * (lay - 1.0)), event.liquidity[i] / ratio)
        return 0.0

    def _masks(self, seat: int) -> tuple[list[int], list[list[int]]]:
        event = self.event
        free_cash = float(self.bankroll[seat])
        rows = [[1] * MAX_OUTCOMES] + [[0] * MAX_OUTCOMES for _ in range(OP_COUNT - 1)]
        for i in range(event.n_outcomes):
            if free_cash < MIN_STAKE:
                continue
            if event.book_odds[i] > 1.0:
                if self._max_stake(OP_BOOK, i, free_cash, event) >= MIN_STAKE:
                    rows[OP_BOOK][i] = 1
            if event.ex_back[i] > 1.0:
                if self._max_stake(OP_BACK_EX, i, free_cash, event) >= MIN_STAKE:
                    rows[OP_BACK_EX][i] = 1
            if event.ex_lay[i] > 1.0:
                if self._max_stake(OP_LAY_EX, i, free_cash, event) >= MIN_STAKE:
                    rows[OP_LAY_EX][i] = 1
            if event.book_odds[i] > 1.0 and event.ex_lay[i] > 1.0:
                if self._max_stake(OP_MATCHED, i, free_cash, event) >= MIN_STAKE:
                    rows[OP_MATCHED][i] = 1
        op_mask = [1] + [1 if any(row) else 0 for row in rows[1:]]
        return op_mask, rows

    def _obs(self, seat: int) -> np.ndarray:
        cfg = self.config
        event = self.event
        b0 = cfg.initial_bankroll
        bankroll = float(self.bankroll[seat])
        venue = [1.0 if i == event.sport else 0.0 for i in range(len(SPORT_NAMES))]
        max_book_value = 0.0
        max_matched = -1.0
        positive_values = 0
        for i in range(event.n_outcomes):
            prob = event.model_probs[i]
            if event.book_odds[i] > 1.0:
                edge = prob * event.book_odds[i] - 1.0
                max_book_value = max(max_book_value, edge)
                if edge > 0.0:
                    positive_values += 1
            if event.book_odds[i] > 1.0 and event.ex_lay[i] > 1.0:
                max_matched = max(
                    max_matched, matched_roi(event.book_odds[i], event.ex_lay[i])
                )
        total_liq = sum(event.liquidity) / b0 if event.liquidity else 0.0
        vec = [
            min(bankroll / b0, 2.0),
            self.t / cfg.events_per_episode,
            *venue,
            event.n_outcomes / MAX_OUTCOMES,
            float(np.clip(max_book_value * 5.0, -1.5, 1.5)),
            float(np.clip(max(0.0, max_matched) * 5.0, -1.5, 1.5)),
            positive_values / MAX_OUTCOMES,
            min(total_liq, 3.0),
        ]
        for i in range(MAX_OUTCOMES):
            if i < event.n_outcomes:
                prob = event.model_probs[i]
                book = event.book_odds[i]
                ex_b = event.ex_back[i]
                ex_l = event.ex_lay[i]
                book_implied = 1.0 / book if book > 1.0 else 0.0
                ex_b_implied = 1.0 / ex_b if ex_b > 1.0 else 0.0
                ex_l_implied = 1.0 / ex_l if ex_l > 1.0 else 0.0
                roi = matched_roi(book, ex_l) if book > 1.0 and ex_l > 1.0 else -1.0
                book_value = prob * book - 1.0 if book > 1.0 else 0.0
                back_ex_edge = prob * ex_b - 1.0 if ex_b > 1.0 else 0.0
                lay_ex_edge = 1.0 - prob * ex_l if ex_l > 1.0 else 0.0
                market_implied = book_implied or ex_b_implied or ex_l_implied
                vec.extend(
                    [
                        1.0,
                        prob,
                        book_implied,
                        ex_b_implied,
                        ex_l_implied,
                        float(np.clip(roi * 5.0, -1.5, 1.5)),
                        float(np.clip(book_value * 5.0, -1.5, 1.5)),
                        float(np.clip(back_ex_edge * 5.0, -1.5, 1.5)),
                        float(np.clip(lay_ex_edge * 5.0, -1.5, 1.5)),
                        event.liquidity[i] / b0,
                        min(math.log1p(book) / 4.0, 1.5) if book > 1.0 else 0.0,
                        float(np.clip((prob - market_implied) * 5.0, -1.5, 1.5)),
                    ]
                )
            else:
                vec.extend([0.0] * OUTCOME_FEATURES)
        return np.array(vec, dtype=np.float32)

    def state(self, rewards: list[float], done: bool) -> dict:
        agents = []
        for seat in range(self.config.seats):
            op_mask, contract_mask = self._masks(seat)
            agents.append(
                {
                    "vector": self._obs(seat),
                    "opMask": op_mask,
                    "contractMask": contract_mask,
                    "stakeMask": [1] * STAKE_BUCKETS,
                }
            )
        return {"agents": agents, "rewards": rewards, "done": done}

    def step(self, ops: list[int], contracts: list[int], stakes: list[int]) -> dict:
        cfg = self.config
        n_seats = cfg.seats
        if len(ops) != n_seats or len(contracts) != n_seats or len(stakes) != n_seats:
            raise ValueError("need one op, contract and stake per seat")
        event = self.event
        remaining = list(event.liquidity)
        rewards = []
        pnls = []
        counts = {"matched": 0, "book": 0, "back_ex": 0, "lay_ex": 0}
        for seat in range(n_seats):
            op = int(ops[seat])
            idx = int(contracts[seat])
            bucket = int(stakes[seat])
            bankroll = float(self.bankroll[seat])
            book_pnl = 0.0
            ex_pnl = 0.0
            if op != OP_WAIT and 0 <= idx < event.n_outcomes and bankroll >= MIN_STAKE:
                book = event.book_odds[idx]
                ex_b = event.ex_back[idx]
                ex_l = event.ex_lay[idx]
                frac = STAKE_FRACS[max(0, min(bucket, STAKE_BUCKETS - 1))]
                win = event.winner == idx
                if op == OP_BOOK and book > 1.0:
                    max_stake = self._max_stake(OP_BOOK, idx, bankroll, event)
                    s = frac * max_stake
                    book_pnl += s * (book - 1.0) if win else -s
                    counts["book"] += 1
                elif op == OP_BACK_EX and ex_b > 1.0:
                    max_stake = min(bankroll, remaining[idx])
                    s = frac * max_stake
                    ex_pnl += s * (ex_b - 1.0) if win else -s
                    remaining[idx] = max(0.0, remaining[idx] - s)
                    counts["back_ex"] += 1
                elif op == OP_LAY_EX and ex_l > 1.0:
                    max_stake = min(remaining[idx], bankroll / (ex_l - 1.0))
                    s = frac * max_stake
                    ex_pnl += -s * (ex_l - 1.0) if win else s
                    remaining[idx] = max(0.0, remaining[idx] - s)
                    counts["lay_ex"] += 1
                elif op == OP_MATCHED and book > 1.0 and ex_l > 1.0:
                    ratio = equal_profit_lay_stake(1.0, book, ex_l, COMMISSION)
                    if ratio > 0 and remaining[idx] > 0:
                        max_sb = min(
                            bankroll / (1.0 + ratio * (ex_l - 1.0)),
                            remaining[idx] / ratio,
                        )
                        s_b = frac * max_sb
                        s_l = s_b * ratio
                        book_pnl += s_b * (book - 1.0) if win else -s_b
                        ex_pnl += -s_l * (ex_l - 1.0) if win else s_l
                        remaining[idx] = max(0.0, remaining[idx] - s_l)
                        counts["matched"] += 1
            pnl = book_pnl + ex_pnl - COMMISSION * max(0.0, ex_pnl)
            new_bankroll = max(0.0, bankroll + pnl)
            ruined = bankroll >= MIN_STAKE and new_bankroll < MIN_STAKE
            self.bankroll[seat] = new_bankroll
            scaled = cfg.reward_scale * pnl / cfg.initial_bankroll
            if pnl < 0:
                scaled -= cfg.risk_penalty * cfg.reward_scale * (-pnl) / cfg.initial_bankroll
            if ruined:
                scaled -= cfg.ruin_penalty
            rewards.append(float(scaled))
            pnls.append(float(pnl))

        info = {
            "pnl": pnls,
            "sport": event.sport,
            "label": event.label,
            "date": event.date,
            **counts,
        }
        self.t += 1
        done = self.t >= cfg.events_per_episode
        if not done:
            self.event = self.events[(self.start + self.t) % len(self.events)]
        return {**self.state(rewards, done), "info": info}
