"""Matched-betting horse-racing env for MAPPO (Betfair-exchange-like).

Three UK/Ireland tracks (Ascot, Newmarket, Leopardstown) rotate through an
18-race day. Seats are matched bettors sharing one exchange's lay liquidity.
A race's boosted bookmaker price can make back-and-lay profitable against the
exchange lay price; seats pick wait / matched / back-only / lay-only x horse
x stake bucket. Lay odds can drift on fill, commission is taken on exchange
winnings and a downside penalty keeps risk-aware sizing meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_HORSES = 8
OP_WAIT = 0
OP_MATCHED = 1
OP_BACK = 2
OP_LAY = 3
OP_COUNT = 4
OP_NAMES = ["wait", "matched", "back", "lay"]
STAKE_BUCKETS = 8
STAKE_FRACS = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
INITIAL_BANKROLL = 1000.0
COMMISSION = 0.05
MIN_STAKE = 1.0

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
    drift_prob: float
    drift_max: float


TRACK_PROFILES = (
    TrackProfile("Ascot", 6, 8, 0.02, 0.06, 0.9, 0.55, 0.075, 0.04, 0.08, 0.04),
    TrackProfile("Newmarket", 5, 8, 0.03, 0.08, 0.6, 0.50, 0.075, 0.04, 0.12, 0.06),
    TrackProfile("Leopardstown", 5, 7, 0.04, 0.10, 0.4, 0.45, 0.08, 0.045, 0.18, 0.08),
)

GLOBAL_FEATURES = 10
HORSE_FEATURES = 7
OBS_DIM = GLOBAL_FEATURES + MAX_HORSES * HORSE_FEATURES


def equal_profit_lay_stake(back_stake, back_odds, lay_odds, commission=COMMISSION):
    """Lay stake that equalises win/lose profit at the quoted lay odds."""
    denom = lay_odds - commission
    if denom <= 0:
        return 0.0
    return back_stake * back_odds / denom


def matched_roi(back_odds, lay_odds, commission=COMMISSION):
    """Guaranteed profit per unit backed (equal-profit hedge, quoted lay odds)."""
    denom = lay_odds - commission
    if denom <= 0:
        return -1.0
    lay_stake = equal_profit_lay_stake(1.0, back_odds, lay_odds, commission)
    win_pnl = (back_odds - 1.0) - lay_stake * (lay_odds - 1.0)
    lose_pnl = -1.0 + lay_stake * (1.0 - commission)
    return 0.5 * (win_pnl + lose_pnl)


@dataclass
class RaceCard:
    track: int
    probs: np.ndarray
    lay_odds: np.ndarray
    back_odds: np.ndarray
    liquidity: np.ndarray


@dataclass(frozen=True)
class BettingConfig:
    seats: int = 2
    races_per_track: int = 6
    commission: float = COMMISSION
    initial_bankroll: float = INITIAL_BANKROLL
    reward_scale: float = 100.0
    risk_penalty: float = 0.5
    ruin_penalty: float = 1.0


class BettingEnv:
    def __init__(self, config: BettingConfig | None = None, seed: int = 0) -> None:
        self.config = config or BettingConfig()
        self.total_races = self.config.races_per_track * len(TRACK_PROFILES)
        self.rng = np.random.default_rng(seed)
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.race_idx = 0
        self.card: RaceCard | None = None
        self.reset()

    def reset(self) -> dict:
        self.bankroll = np.full(self.config.seats, self.config.initial_bankroll)
        self.race_idx = 0
        self._make_race()
        return self.state([0.0] * self.config.seats, False)

    def _make_race(self) -> None:
        prof = TRACK_PROFILES[self.race_idx % len(TRACK_PROFILES)]
        track = self.race_idx % len(TRACK_PROFILES)
        n = int(self.rng.integers(prof.field_low, prof.field_high + 1))
        strengths = self.rng.gamma(1.8, 1.0, size=n)
        probs = strengths / strengths.sum()
        lay = np.maximum(1.01, np.round(1.0 / (probs * (1.0 - prof.spread / 2.0)), 2))
        book = np.maximum(1.01, np.round(1.0 / (probs * (1.0 + prof.book_margin)), 2))
        if self.rng.random() < prof.boost_prob:
            horse = int(self.rng.integers(0, n))
            extra = float(np.clip(self.rng.normal(prof.boost_edge, prof.boost_sd), -0.01, 0.2))
            book[horse] = max(book[horse], round(float(lay[horse]) * (1.0 + extra), 2))
        liquidity = np.maximum(
            MIN_STAKE,
            np.round(
                prof.liquidity * self.config.initial_bankroll * self.rng.uniform(0.25, 1.0, size=n),
                1,
            ),
        )
        self.card = RaceCard(track, probs, lay, book, liquidity)

    def _max_matched_back_stake(self, bankroll, back_odds, lay_odds, liquidity):
        c = self.config.commission
        ratio = equal_profit_lay_stake(1.0, back_odds, lay_odds, c)
        if ratio <= 0 or bankroll < MIN_STAKE or liquidity < MIN_STAKE:
            return 0.0
        liability = ratio * (lay_odds - 1.0)
        return float(min(bankroll / (1.0 + liability), liquidity / ratio))

    def _masks(self, bankroll: float, card: RaceCard) -> tuple[list[int], list[list[int]]]:
        n = len(card.probs)
        matched = [0] * MAX_HORSES
        back = [0] * MAX_HORSES
        lay = [0] * MAX_HORSES
        for i in range(n):
            L = float(card.lay_odds[i])
            B = float(card.back_odds[i])
            Q = float(card.liquidity[i])
            if self._max_matched_back_stake(bankroll, B, L, Q) >= MIN_STAKE:
                matched[i] = 1
            if bankroll >= MIN_STAKE:
                back[i] = 1
            if Q >= MIN_STAKE and L > 1.0 and min(Q, bankroll / (L - 1.0)) >= MIN_STAKE:
                lay[i] = 1
        op_mask = [
            1,
            1 if any(matched) else 0,
            1 if any(back) else 0,
            1 if any(lay) else 0,
        ]
        contract_mask = [[1] * MAX_HORSES, matched, back, lay]
        return op_mask, contract_mask

    def _obs(self, seat: int) -> np.ndarray:
        cfg = self.config
        card = self.card
        assert card is not None
        b0 = cfg.initial_bankroll
        bankroll = float(self.bankroll[seat])
        n = len(card.probs)
        edges = [
            matched_roi(float(card.back_odds[i]), float(card.lay_odds[i]), cfg.commission)
            for i in range(n)
        ]
        max_edge = max(edges) if edges else 0.0
        pos_count = sum(1 for e in edges if e > 0.0)
        track_onehot = [1.0 if i == card.track else 0.0 for i in range(len(TRACK_PROFILES))]
        total_liq = float(np.sum(card.liquidity)) / b0 if n else 0.0
        vec = [
            min(bankroll / b0, 2.0),
            self.race_idx / self.total_races,
            max(0.0, self.total_races - self.race_idx) / self.total_races,
            *track_onehot,
            n / MAX_HORSES,
            float(np.clip(max_edge * 5.0, -1.5, 1.5)),
            pos_count / MAX_HORSES,
            min(total_liq, 3.0),
        ]
        for i in range(MAX_HORSES):
            if i < n:
                L = float(card.lay_odds[i])
                B = float(card.back_odds[i])
                Q = float(card.liquidity[i])
                max_sb = self._max_matched_back_stake(bankroll, B, L, Q)
                vec.extend(
                    [
                        1.0,
                        min(math.log1p(L) / 4.0, 1.5),
                        min(math.log1p(B) / 4.0, 1.5),
                        float(np.clip(edges[i] * 5.0, -1.5, 1.5)),
                        float(np.clip((1.0 / B - 1.0 / L) * 5.0, -1.0, 1.0)),
                        min(max_sb / b0, 1.0),
                        min(Q / b0, 2.0),
                    ]
                )
            else:
                vec.extend([0.0] * HORSE_FEATURES)
        return np.array(vec, dtype=np.float32)

    def state(self, rewards: list[float], done: bool) -> dict:
        assert self.card is not None
        agents = []
        for seat in range(self.config.seats):
            op_mask, contract_mask = self._masks(float(self.bankroll[seat]), self.card)
            agents.append(
                {
                    "vector": self._obs(seat),
                    "opMask": op_mask,
                    "contractMask": contract_mask,
                    "stakeMask": [1] * STAKE_BUCKETS,
                }
            )
        return {"agents": agents, "rewards": rewards, "done": done}

    def _fill_lay(self, prof: TrackProfile, quoted_lay: float) -> tuple[float, bool]:
        if self.rng.random() < prof.drift_prob:
            drifted = round(quoted_lay * (1.0 + float(self.rng.uniform(0.0, prof.drift_max))), 2)
            return drifted, True
        return quoted_lay, False

    def step(self, ops: list[int], contracts: list[int], stakes: list[int]) -> dict:
        cfg = self.config
        n_seats = cfg.seats
        if len(ops) != n_seats or len(contracts) != n_seats or len(stakes) != n_seats:
            raise ValueError("need one op, contract and stake per seat")
        card = self.card
        assert card is not None
        prof = TRACK_PROFILES[card.track]
        c = cfg.commission
        remaining = card.liquidity.astype(np.float64).copy()
        positions: list[list[tuple]] = [[] for _ in range(n_seats)]
        for seat in range(n_seats):
            op = int(ops[seat])
            horse = int(contracts[seat])
            bucket = int(stakes[seat])
            if op == OP_WAIT:
                continue
            if op not in (OP_MATCHED, OP_BACK, OP_LAY):
                raise ValueError("invalid op")
            if horse < 0 or horse >= len(card.probs):
                continue
            bankroll = float(self.bankroll[seat])
            if bankroll < MIN_STAKE:
                continue
            L = float(card.lay_odds[horse])
            B = float(card.back_odds[horse])
            Q = float(remaining[horse])
            frac = STAKE_FRACS[max(0, min(bucket, STAKE_BUCKETS - 1))]
            if op == OP_MATCHED:
                ratio = equal_profit_lay_stake(1.0, B, L, c)
                if ratio <= 0 or Q <= 0:
                    continue
                max_sb = min(bankroll / (1.0 + ratio * (L - 1.0)), Q / ratio)
                s_b = frac * max_sb
                if s_b <= 0:
                    continue
                s_l = s_b * ratio
                l_fill, drifted = self._fill_lay(prof, L)
                if s_l * (l_fill - 1.0) > bankroll:
                    s_l = bankroll / (l_fill - 1.0)
                remaining[horse] = max(0.0, Q - s_l)
                positions[seat].append(("matched", horse, s_b, s_l, B, l_fill, drifted))
            elif op == OP_BACK:
                s_b = frac * bankroll
                positions[seat].append(("back", horse, s_b, 0.0, B, L, False))
            else:
                if L <= 1.0 or Q <= 0:
                    continue
                max_sl = min(Q, bankroll / (L - 1.0))
                s_l = frac * max_sl
                l_fill, drifted = self._fill_lay(prof, L)
                if l_fill <= 1.0:
                    continue
                if s_l * (l_fill - 1.0) > bankroll:
                    s_l = bankroll / (l_fill - 1.0)
                remaining[horse] = max(0.0, Q - s_l)
                positions[seat].append(("lay", horse, 0.0, s_l, B, l_fill, drifted))

        probs = card.probs / float(np.sum(card.probs))
        winner = int(self.rng.choice(len(probs), p=probs))
        rewards = []
        pnls = []
        for seat in range(n_seats):
            pnl = 0.0
            for kind, horse, s_b, s_l, B, L_fill, _ in positions[seat]:
                win = winner == horse
                if kind == "matched":
                    pnl += s_b * (B - 1.0) if win else -s_b
                    exchange = -s_l * (L_fill - 1.0) if win else s_l
                    pnl += exchange - c * max(0.0, exchange)
                elif kind == "back":
                    pnl += s_b * (B - 1.0) if win else -s_b
                else:
                    exchange = -s_l * (L_fill - 1.0) if win else s_l
                    pnl += exchange - c * max(0.0, exchange)
            bankroll = float(self.bankroll[seat])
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
            "matched": sum(1 for seat in positions for p in seat if p[0] == "matched"),
            "back": sum(1 for seat in positions for p in seat if p[0] == "back"),
            "lay": sum(1 for seat in positions for p in seat if p[0] == "lay"),
            "drifted": sum(1 for seat in positions for p in seat if p[6]),
            "winner": winner,
        }
        self.race_idx += 1
        done = self.race_idx >= self.total_races
        if not done:
            self._make_race()
        return {**self.state(rewards, done), "info": info}
