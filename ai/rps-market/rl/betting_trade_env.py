"""Pre-race exchange trading env for MAPPO (3 UK/Ireland tracks).

Extends the matched-betting spike with more than matched bets: each race has 4
pre-off ticks with moving exchange back/lay odds converging toward the hidden
true probability. Seats (2) share exchange liquidity and bankroll and choose
op (wait / back exchange / lay exchange / matched bookie+exchange / bookie
back-only) x horse x stake bucket. Positions accumulate across ticks and settle
at the race result; exchange net winnings pay commission, bookmaker bets do
not. Tracks: Ascot, Newmarket, Leopardstown (6 races each, 18 races).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_HORSES = 8
OP_WAIT = 0
OP_BACK_EX = 1
OP_LAY_EX = 2
OP_MATCHED = 3
OP_BACK_BOOK = 4
OP_COUNT = 5
OP_NAMES = ["wait", "back_ex", "lay_ex", "matched", "back_book"]
STAKE_BUCKETS = 8
STAKE_FRACS = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
INITIAL_BANKROLL = 1000.0
COMMISSION = 0.05
MIN_STAKE = 1.0
TICKS_PER_RACE = 4
# Bookmaker price-boost / value bets have a small max stake (fraction of bankroll).
BOOK_BET_CAP_FRAC = 0.05

TRACK_NAMES = ("Ascot", "Newmarket", "Leopardstown")


@dataclass(frozen=True)
class TrackProfile:
    name: str
    field_low: int
    field_high: int
    spread: float
    book_margin: float
    liquidity: float
    boost_prob: float
    boost_edge: float
    boost_sd: float
    mispricing_sd: float
    convergence: float
    step_noise: float
    signal_sd: float


TRACK_PROFILES = (
    TrackProfile("Ascot", 6, 8, 0.02, 0.06, 0.9, 0.35, 0.075, 0.04, 0.04, 0.22, 0.02, 0.10),
    TrackProfile(
        "Newmarket", 5, 8, 0.03, 0.08, 0.6, 0.32, 0.075, 0.04, 0.05, 0.20, 0.025, 0.12
    ),
    TrackProfile(
        "Leopardstown", 5, 7, 0.04, 0.10, 0.4, 0.30, 0.08, 0.045, 0.06, 0.18, 0.03, 0.14
    ),
)

GLOBAL_FEATURES = 9
HORSE_FEATURES = 13
OBS_DIM = GLOBAL_FEATURES + MAX_HORSES * HORSE_FEATURES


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


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class RaceCard:
    track: int
    probs: np.ndarray
    market_prob: np.ndarray
    form_prob: np.ndarray
    lay_odds: np.ndarray
    back_odds: np.ndarray
    book_odds: np.ndarray
    liquidity: np.ndarray


@dataclass(frozen=True)
class BettingTradeConfig:
    seats: int = 2
    races_per_track: int = 6
    ticks_per_race: int = TICKS_PER_RACE
    commission: float = COMMISSION
    initial_bankroll: float = INITIAL_BANKROLL
    reward_scale: float = 100.0
    risk_penalty: float = 0.5
    ruin_penalty: float = 1.0


class BettingTradeEnv:
    def __init__(self, config: BettingTradeConfig | None = None, seed: int = 0) -> None:
        self.config = config or BettingTradeConfig()
        self.total_races = self.config.races_per_track * len(TRACK_PROFILES)
        self.rng = np.random.default_rng(seed)
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.committed = np.zeros(self.config.seats)
        self.trades: list[list[tuple]] = [[] for _ in range(self.config.seats)]
        self.race_idx = 0
        self.tick = 0
        self.card: RaceCard | None = None
        self.reset()

    def reset(self) -> dict:
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.committed = np.zeros(self.config.seats)
        self.trades = [[] for _ in range(self.config.seats)]
        self.race_idx = 0
        self.tick = 0
        self._make_race()
        return self.state([0.0] * self.config.seats, False)

    def _quotes(self, market_prob, prof: TrackProfile):
        lay = np.maximum(1.01, np.round(1.0 / (market_prob * (1.0 - prof.spread / 2.0)), 2))
        back = np.maximum(1.01, np.round(1.0 / (market_prob * (1.0 + prof.spread / 2.0)), 2))
        return lay, back

    def _make_race(self) -> None:
        prof = TRACK_PROFILES[self.race_idx % len(TRACK_PROFILES)]
        track = self.race_idx % len(TRACK_PROFILES)
        n = int(self.rng.integers(prof.field_low, prof.field_high + 1))
        strengths = self.rng.gamma(1.8, 1.0, size=n)
        probs = strengths / strengths.sum()
        form = np.clip(probs + self.rng.normal(0.0, prof.signal_sd, size=n), 0.01, 0.99)
        form = form / form.sum()
        mispriced = _sigmoid(_logit(probs) + self.rng.normal(0.0, prof.mispricing_sd, size=n))
        market_prob = np.clip(mispriced, 0.005, 0.97)
        lay, back = self._quotes(market_prob, prof)
        book_noise = np.exp(self.rng.normal(0.0, 0.03, size=n))
        book = np.maximum(
            1.01, np.round(1.0 / (probs * (1.0 + prof.book_margin) * book_noise), 2)
        )
        if self.rng.random() < prof.boost_prob:
            horse = int(self.rng.integers(0, n))
            extra = float(np.clip(self.rng.normal(prof.boost_edge, prof.boost_sd), -0.01, 0.2))
            book[horse] = max(book[horse], round(float(lay[horse]) * (1.0 + extra), 2))
        liquidity = np.maximum(
            MIN_STAKE,
            np.round(
                prof.liquidity * self.config.initial_bankroll * self.rng.uniform(0.3, 1.0, size=n),
                1,
            ),
        )
        self.card = RaceCard(track, probs, market_prob, form, lay, back, book, liquidity)

    def _advance_market(self) -> None:
        card = self.card
        assert card is not None
        prof = TRACK_PROFILES[card.track]
        current = _logit(card.market_prob)
        target = _logit(card.probs)
        moved = current + prof.convergence * (target - current) + self.rng.normal(
            0.0, prof.step_noise, size=len(current)
        )
        card.market_prob = np.clip(_sigmoid(moved), 0.005, 0.97)
        card.lay_odds, card.back_odds = self._quotes(card.market_prob, prof)

    def _free_cash(self, seat: int) -> float:
        return max(0.0, float(self.bankroll[seat] - self.committed[seat]))

    def _masks(self, seat: int) -> tuple[list[int], list[list[int]]]:
        card = self.card
        assert card is not None
        free_cash = self._free_cash(seat)
        c = self.config.commission
        rows = [[1] * MAX_HORSES] + [[0] * MAX_HORSES for _ in range(OP_COUNT - 1)]
        for i in range(len(card.probs)):
            L = float(card.lay_odds[i])
            Q = float(card.liquidity[i])
            if free_cash < MIN_STAKE:
                continue
            if Q >= MIN_STAKE:
                rows[OP_BACK_EX][i] = 1
            if Q >= MIN_STAKE and L > 1.0 and free_cash / (L - 1.0) >= MIN_STAKE:
                rows[OP_LAY_EX][i] = 1
            ratio = equal_profit_lay_stake(1.0, float(card.book_odds[i]), L, c)
            if ratio > 0 and Q > 0:
                max_sb = min(free_cash / (1.0 + ratio * (L - 1.0)), Q / ratio)
                if max_sb >= MIN_STAKE:
                    rows[OP_MATCHED][i] = 1
            rows[OP_BACK_BOOK][i] = 1
        op_mask = [1] + [1 if any(row) else 0 for row in rows[1:]]
        return op_mask, rows

    def _obs(self, seat: int) -> np.ndarray:
        cfg = self.config
        card = self.card
        assert card is not None
        b0 = cfg.initial_bankroll
        bankroll = float(self.bankroll[seat])
        free_cash = self._free_cash(seat)
        committed = float(self.committed[seat])
        n = len(card.probs)
        position = [[0.0, 0.0, 0.0] for _ in range(MAX_HORSES)]
        for kind, horse, stake, _ in self.trades[seat]:
            if kind == "book_back":
                position[horse][0] += stake
            elif kind == "ex_back":
                position[horse][1] += stake
            else:
                position[horse][2] += stake
        track_onehot = [1.0 if i == card.track else 0.0 for i in range(len(TRACK_PROFILES))]
        ticks_left = cfg.ticks_per_race - self.tick
        vec = [
            min(bankroll / b0, 2.0),
            min(free_cash / b0, 2.0),
            self.race_idx / self.total_races,
            ticks_left / cfg.ticks_per_race,
            *track_onehot,
            n / MAX_HORSES,
            min(committed / b0, 2.0),
        ]
        for i in range(MAX_HORSES):
            if i < n:
                L = float(card.lay_odds[i])
                Bex = float(card.back_odds[i])
                Bbook = float(card.book_odds[i])
                Q = float(card.liquidity[i])
                form = float(card.form_prob[i])
                back_edge = form * Bex - 1.0
                lay_edge = 1.0 - form * L
                roi = matched_roi(Bbook, L, cfg.commission)
                market_prob = 0.5 * (1.0 / Bex + 1.0 / L)
                book_value_edge = market_prob * Bbook - 1.0
                vec.extend(
                    [
                        1.0,
                        form,
                        min(1.0 / Bex, 1.0),
                        min(math.log1p(L) / 4.0, 1.5),
                        float(np.clip(back_edge * 5.0, -1.5, 1.5)),
                        float(np.clip(lay_edge * 5.0, -1.5, 1.5)),
                        float(np.clip(roi * 5.0, -1.5, 1.5)),
                        min(math.log1p(Bbook) / 4.0, 1.5),
                        min(Q / b0, 2.0),
                        min(position[i][0] / b0, 1.5),
                        min(position[i][1] / b0, 1.5),
                        min(position[i][2] / b0, 1.5),
                        float(np.clip(book_value_edge * 5.0, -1.5, 1.5)),
                    ]
                )
            else:
                vec.extend([0.0] * HORSE_FEATURES)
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
        card = self.card
        assert card is not None
        c = cfg.commission
        remaining = card.liquidity.astype(np.float64).copy()
        for seat in range(n_seats):
            op = int(ops[seat])
            horse = int(contracts[seat])
            bucket = int(stakes[seat])
            if op == OP_WAIT:
                continue
            if op not in range(1, OP_COUNT):
                raise ValueError("invalid op")
            if horse < 0 or horse >= len(card.probs):
                continue
            free_cash = self._free_cash(seat)
            if free_cash < MIN_STAKE:
                continue
            L = float(card.lay_odds[horse])
            Bex = float(card.back_odds[horse])
            Bbook = float(card.book_odds[horse])
            Q = float(remaining[horse])
            frac = STAKE_FRACS[max(0, min(bucket, STAKE_BUCKETS - 1))]
            if op == OP_BACK_EX:
                if Q < MIN_STAKE:
                    continue
                s = frac * min(free_cash, Q)
                self.committed[seat] += s
                remaining[horse] = max(0.0, Q - s)
                self.trades[seat].append(("ex_back", horse, s, Bex))
            elif op == OP_LAY_EX:
                if Q < MIN_STAKE or L <= 1.0:
                    continue
                max_s = min(Q, free_cash / (L - 1.0))
                s = frac * max_s
                if s <= 0:
                    continue
                self.committed[seat] += s * (L - 1.0)
                remaining[horse] = max(0.0, Q - s)
                self.trades[seat].append(("ex_lay", horse, s, L))
            elif op == OP_MATCHED:
                ratio = equal_profit_lay_stake(1.0, Bbook, L, c)
                if ratio <= 0 or Q <= 0:
                    continue
                max_sb = min(free_cash / (1.0 + ratio * (L - 1.0)), Q / ratio)
                s_b = frac * max_sb
                if s_b <= 0:
                    continue
                s_l = s_b * ratio
                self.committed[seat] += s_b + s_l * (L - 1.0)
                remaining[horse] = max(0.0, Q - s_l)
                self.trades[seat].append(("book_back", horse, s_b, Bbook))
                self.trades[seat].append(("ex_lay", horse, s_l, L))
            else:
                cap = cfg.initial_bankroll * BOOK_BET_CAP_FRAC
                s = frac * min(free_cash, cap)
                self.committed[seat] += s
                self.trades[seat].append(("book_back", horse, s, Bbook))

        if self.tick + 1 < cfg.ticks_per_race:
            self.tick += 1
            self._advance_market()
            info = {"settled": False}
            return {**self.state([0.0] * n_seats, False), "info": info}

        return self._settle_race()

    def _settle_race(self) -> dict:
        cfg = self.config
        card = self.card
        assert card is not None
        c = cfg.commission
        probs = card.probs / float(np.sum(card.probs))
        winner = int(self.rng.choice(len(probs), p=probs))
        rewards = []
        pnls = []
        counts = {"book_back": 0, "ex_back": 0, "ex_lay": 0}
        for seat in range(cfg.seats):
            book_pnl = 0.0
            ex_pnl = 0.0
            for kind, horse, stake, odds in self.trades[seat]:
                counts[kind] += 1
                win = winner == horse
                if kind == "ex_lay":
                    ex_pnl += -stake * (odds - 1.0) if win else stake
                elif kind == "ex_back":
                    ex_pnl += stake * (odds - 1.0) if win else -stake
                else:
                    book_pnl += stake * (odds - 1.0) if win else -stake
            pnl = book_pnl + ex_pnl - c * max(0.0, ex_pnl)
            bankroll = float(self.bankroll[seat])
            new_bankroll = max(0.0, bankroll + pnl)
            ruined = bankroll >= MIN_STAKE and new_bankroll < MIN_STAKE
            self.bankroll[seat] = new_bankroll
            self.committed[seat] = 0.0
            self.trades[seat] = []
            scaled = cfg.reward_scale * pnl / cfg.initial_bankroll
            if pnl < 0:
                scaled -= cfg.risk_penalty * cfg.reward_scale * (-pnl) / cfg.initial_bankroll
            if ruined:
                scaled -= cfg.ruin_penalty
            rewards.append(float(scaled))
            pnls.append(float(pnl))
        info = {"settled": True, "pnl": pnls, "winner": winner, **counts}
        self.race_idx += 1
        self.tick = 0
        done = self.race_idx >= self.total_races
        if not done:
            self._make_race()
        return {**self.state(rewards, done), "info": info}
