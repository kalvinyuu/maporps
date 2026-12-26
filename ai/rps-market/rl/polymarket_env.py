"""Polymarket prediction-market env for MAPPO and its simple-model teacher.

Episode = one resolved binary market's daily YES price history. `seats` traders
share one factorized actor, each with its own bankroll; a trade moves a
temporary quote that the next seat in the same step pays, so seats interact.
Action factors: op (wait / buy YES / buy NO / sell YES / sell NO) x stake bucket
(fraction of cash for buys, fraction of held shares for sells).

No lookahead: every observation uses prices up to the current snapshot only; the
outcome is touched once, at settlement on the last trading snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

import numpy as np

from market_env import MarketReward, RewardConfig

OP_WAIT = 0
OP_BUY_YES = 1
OP_BUY_NO = 2
OP_SELL_YES = 3
OP_SELL_NO = 4
OP_COUNT = 5
OP_NAMES = ["wait", "buy_yes", "buy_no", "sell_yes", "sell_no"]
STAKE_BUCKETS = 8
STAKE_FRACTIONS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
ACTION_COUNT = OP_COUNT * STAKE_BUCKETS

FEATURE_NAMES = [
    "price",
    "chg_1",
    "chg_5",
    "chg_20",
    "vol_20",
    "time_left_frac",
    "log_days_left",
    "log_volume",
    "cash_frac",
    "yes_frac",
    "no_frac",
    "drawdown",
]
OBS_DIM = len(FEATURE_NAMES)


@dataclass(frozen=True)
class PolymarketConfig:
    seats: int = 2
    batch_markets: int = 1
    half_spread: float = 0.01
    impact_coef: float = 0.01
    fee_bps: float = 0.0
    reward: RewardConfig = field(default_factory=RewardConfig)
    min_price: float = 0.002
    max_price: float = 0.998


def flat_action(op: int, stake: int) -> int:
    return int(op) * STAKE_BUCKETS + int(stake)


def factors_from_flat(flat: int) -> tuple[int, int]:
    return int(flat) // STAKE_BUCKETS, int(flat) % STAKE_BUCKETS


def stake_bucket_for(fraction: float) -> int:
    if fraction <= STAKE_FRACTIONS[0]:
        return 0
    for index, value in enumerate(STAKE_FRACTIONS):
        if fraction <= value + 1e-12:
            return index
    return STAKE_BUCKETS - 1


def _trading_prices(market: dict) -> list[tuple[int, float]]:
    return [(int(ts), float(price)) for ts, price in market["history"]]


class Seat:
    __slots__ = ("cash", "shares_yes", "shares_no", "peak", "drawdown", "trades")

    def __init__(self) -> None:
        self.cash = 1.0
        self.shares_yes = 0.0
        self.shares_no = 0.0
        self.peak = 1.0
        self.drawdown = 0.0
        self.trades = 0

    def wealth(self, yes_price: float) -> float:
        return self.cash + self.shares_yes * yes_price + self.shares_no * (1.0 - yes_price)


class PolymarketEnv:
    def __init__(
        self,
        markets: list[dict],
        config: PolymarketConfig | None = None,
        seed: int = 0,
    ) -> None:
        if not markets:
            raise ValueError("need at least one market")
        self.markets = markets
        self.config = config or PolymarketConfig()
        self.rng = random.Random(seed)
        self.reward_model = MarketReward(self.config.reward)
        self.seat_count = self.config.seats
        self.seats = [Seat() for _ in range(self.seat_count)]
        self.market: dict | None = None
        self.prices: list[tuple[int, float]] = []
        self.changes: list[float] = []
        self.index = 0
        self.queue: list[int] = []
        self.queue_pos = 0
        self.done = True
        self.trades_total = 0
        self.trade_log: list[dict] = []

    # ---- observation -----------------------------------------------------
    def _price(self, index: int) -> float:
        return self.prices[max(0, min(index, len(self.prices) - 1))][1]

    def _features(self, t: int) -> list[float]:
        p = self._price(t)
        chg_1 = p - self._price(t - 1) if t >= 1 else 0.0
        chg_5 = p - self._price(t - 5) if t >= 5 else 0.0
        chg_20 = p - self._price(t - 20) if t >= 20 else 0.0
        window = self.changes[max(0, t - 20) : t]
        vol = float(np.std(window)) if window else 0.0
        total = len(self.prices) - 1
        remaining = max(0, total - t)
        frac = remaining / max(1, total)
        log_days = math.log1p(remaining) / 5.0
        assert self.market is not None
        log_volume = math.log1p(float(self.market.get("volume", 0.0))) / 20.0
        return [p, chg_1, chg_5, chg_20, vol, frac, log_days, log_volume]

    def _agent_view(self, seat: Seat, p: float, shared: list[float]) -> dict:
        wealth = max(seat.wealth(p), 1e-9)
        yes_frac = seat.shares_yes * p / wealth
        no_frac = seat.shares_no * (1.0 - p) / wealth
        vector = np.array(
            shared
            + [seat.cash / wealth, yes_frac, no_frac, seat.drawdown],
            dtype=np.float32,
        )
        cash_ok = seat.cash > 1e-6
        op_mask = [
            1,
            1 if cash_ok and p < self.config.max_price else 0,
            1 if cash_ok and p > self.config.min_price else 0,
            1 if seat.shares_yes > 1e-9 else 0,
            1 if seat.shares_no > 1e-9 else 0,
        ]
        return {
            "vector": vector,
            "opMask": op_mask,
            "stakeMask": [1] * STAKE_BUCKETS,
            "wealth": wealth,
        }

    def _state(self, rewards: list[float], done: bool) -> dict:
        assert self.market is not None
        p = self._price(self.index)
        shared = self._features(self.index)
        agents = [self._agent_view(seat, p, shared) for seat in self.seats]
        return {
            "agents": agents,
            "rewards": rewards,
            "done": done,
            "phase": 1,
            "index": self.index,
            "rounds_left": len(self.prices) - 1 - self.index,
            "marketId": self.market.get("id"),
        }

    # ---- lifecycle -------------------------------------------------------
    def _load_market(self, market_index: int, start: int = 0) -> None:
        self.market = self.markets[market_index % len(self.markets)]
        self.prices = _trading_prices(self.market)
        if len(self.prices) < 2:
            raise ValueError(f"market {self.market.get('id')} has too few prices")
        self.changes = [0.0] + [
            self.prices[i][1] - self.prices[i - 1][1] for i in range(1, len(self.prices))
        ]
        self.index = max(0, min(start, len(self.prices) - 2))

    def reset(
        self,
        market_index: int | None = None,
        seed: int | None = None,
        random_start: bool = False,
    ) -> dict:
        if seed is not None:
            self.rng = random.Random(seed)
        if market_index is not None:
            self.queue = [market_index % len(self.markets)]
        else:
            size = min(self.config.batch_markets, len(self.markets))
            self.queue = self.rng.sample(range(len(self.markets)), k=size)
        self.queue_pos = 0
        start = self.rng.randint(0, max(0, len(_trading_prices(self.markets[self.queue[0]])) - 2)) if random_start else 0
        self._load_market(self.queue[0], start=start)
        self.seats = [Seat() for _ in range(self.seat_count)]
        self.trades_total = 0
        self.trade_log = []
        self.done = False
        return self._state([0.0] * self.seat_count, False)

    def _log_trade(self, op: int, stake_idx: int, price: float) -> None:
        self.trade_log.append(
            {
                "index": self.index,
                "days_left": len(self.prices) - 1 - self.index,
                "op": op,
                "stake": stake_idx,
                "price": price,
            }
        )

    def _apply_trade(self, seat: Seat, action: int, quote_yes: float, p: float) -> float:
        op, stake_idx = factors_from_flat(action)
        fraction = STAKE_FRACTIONS[stake_idx]
        cfg = self.config
        impact = cfg.impact_coef
        half = cfg.half_spread
        fee = cfg.fee_bps / 10_000.0
        wealth = max(seat.wealth(p), 1e-9)
        quote_yes = min(cfg.max_price, max(cfg.min_price, quote_yes))

        if op == OP_BUY_YES and seat.cash > 1e-6:
            spend = fraction * seat.cash
            notional = spend / wealth
            exec_price = min(0.999, quote_yes + half + impact * notional)
            shares = spend * (1.0 - fee) / exec_price
            seat.cash -= spend
            seat.shares_yes += shares
            quote_yes = min(0.999, quote_yes + impact * notional)
            seat.trades += 1
            self.trades_total += 1
            self._log_trade(op, stake_idx, p)
        elif op == OP_BUY_NO and seat.cash > 1e-6:
            spend = fraction * seat.cash
            notional = spend / wealth
            exec_no = min(0.999, (1.0 - quote_yes) + half + impact * notional)
            shares = spend * (1.0 - fee) / exec_no
            seat.cash -= spend
            seat.shares_no += shares
            quote_yes = max(0.001, quote_yes - impact * notional)
            seat.trades += 1
            self.trades_total += 1
            self._log_trade(op, stake_idx, p)
        elif op == OP_SELL_YES and seat.shares_yes > 1e-9:
            shares = fraction * seat.shares_yes
            notional = shares * quote_yes / wealth
            exec_price = max(0.001, quote_yes - half - impact * notional)
            proceeds = shares * exec_price * (1.0 - fee)
            seat.shares_yes -= shares
            seat.cash += proceeds
            quote_yes = max(0.001, quote_yes - impact * proceeds / wealth)
            seat.trades += 1
            self.trades_total += 1
            self._log_trade(op, stake_idx, p)
        elif op == OP_SELL_NO and seat.shares_no > 1e-9:
            shares = fraction * seat.shares_no
            no_quote = 1.0 - quote_yes
            notional = shares * no_quote / wealth
            exec_no = max(0.001, no_quote - half - impact * notional)
            proceeds = shares * exec_no * (1.0 - fee)
            seat.shares_no -= shares
            seat.cash += proceeds
            quote_yes = min(0.999, quote_yes + impact * proceeds / wealth)
            seat.trades += 1
            self.trades_total += 1
            self._log_trade(op, stake_idx, p)
        return quote_yes

    def step(self, actions: list[int]) -> dict:
        if self.done:
            return self._state([0.0] * self.seat_count, True)
        assert self.market is not None
        t = self.index
        p = self._price(t)
        cfg = self.config
        quote_yes = min(cfg.max_price, max(cfg.min_price, p))
        previous_wealth = [max(seat.wealth(p), 1e-9) for seat in self.seats]

        for seat_index, seat in enumerate(self.seats):
            action = int(actions[seat_index]) if seat_index < len(actions) else 0
            quote_yes = self._apply_trade(seat, action, quote_yes, p)

        terminal = t >= len(self.prices) - 1
        outcome = float(self.market.get("outcome", 0))
        rewards = []
        for seat, before in zip(self.seats, previous_wealth):
            if terminal:
                after = seat.cash + seat.shares_yes * outcome + seat.shares_no * (1.0 - outcome)
            else:
                next_price = self._price(t + 1)
                after = seat.cash + seat.shares_yes * next_price + seat.shares_no * (1.0 - next_price)
            after = max(after, 0.0)
            step_return = after / before - 1.0
            seat.peak = max(seat.peak, after)
            new_drawdown = after / max(seat.peak, 1e-9) - 1.0
            reward, _ruined = self.reward_model.step(
                step_return, seat.drawdown, new_drawdown, after
            )
            seat.drawdown = new_drawdown
            rewards.append(float(reward))
            if terminal:
                seat.cash = after
                seat.shares_yes = 0.0
                seat.shares_no = 0.0

        if terminal:
            self.queue_pos += 1
            if self.queue_pos < len(self.queue):
                self._load_market(self.queue[self.queue_pos])
            else:
                self.done = True
        else:
            self.index += 1
        return self._state(rewards, self.done)

    def episode_wealth(self) -> list[float]:
        if self.done:
            return [seat.cash for seat in self.seats]
        p = self._price(self.index)
        return [seat.wealth(p) for seat in self.seats]


# ---- simple model / teacher ---------------------------------------------


@dataclass(frozen=True)
class Calibration:
    """Simple logistic recalibration of price and horizon.

    P(Yes) = sigmoid(a + b*logit(price) + c*log1p(days_left)). Fitted on every
    daily snapshot in the training split, each market weighted equally.
    """

    a: float = 0.0
    b: float = 1.0
    c: float = 0.0
    n: int = 0

    def predict(self, price: float, log_days_left: float) -> float:
        p = min(0.999, max(0.001, float(price)))
        logit = math.log(p / (1.0 - p))
        z = max(-30.0, min(30.0, self.a + self.b * logit + self.c * log_days_left))
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> dict:
        return {"type": "logistic", "a": self.a, "b": self.b, "c": self.c, "n": self.n}


def _weighted_pava(
    xs: np.ndarray, ys: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted pool-adjacent-violators -> monotone increasing knots."""
    order = np.argsort(xs, kind="stable")
    xs, ys, weights = xs[order], ys[order], weights[order]
    blocks: list[list[float]] = []
    for x, y, weight in zip(xs, ys, weights):
        if weight <= 0.0:
            continue
        blocks.append([float(weight), float(weight * y), float(weight * x)])
        while len(blocks) >= 2:
            left_mean = blocks[-2][1] / blocks[-2][0]
            right_mean = blocks[-1][1] / blocks[-1][0]
            if left_mean <= right_mean:
                break
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(
                [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
            )
    kx = np.array([block[2] / block[0] for block in blocks], dtype=float)
    ky = np.array([block[1] / block[0] for block in blocks], dtype=float)
    return kx, ky


@dataclass(frozen=True)
class IsotonicCalibration:
    """Non-parametric price -> P(Yes) recalibration, horizon-bucketed.

    Weighted isotonic regression on logit(price), fitted market-equal-weighted.
    Three horizon buckets (<=7d, 8-30d, >30d) are blended with the pooled curve
    so sparsely populated buckets fall back rather than overfit.
    """

    global_x: np.ndarray = np.array([0.0])
    global_y: np.ndarray = np.array([0.5])
    horizon_x: tuple = (np.array([0.0]), np.array([0.0]), np.array([0.0]))
    horizon_y: tuple = (np.array([0.5]), np.array([0.5]), np.array([0.5]))
    blend: float = 0.5
    shrink: float = 0.0
    n: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "global_x", np.asarray(self.global_x, dtype=float))
        object.__setattr__(self, "global_y", np.asarray(self.global_y, dtype=float))
        object.__setattr__(
            self,
            "horizon_x",
            tuple(np.asarray(values, dtype=float) for values in self.horizon_x),
        )
        object.__setattr__(
            self,
            "horizon_y",
            tuple(np.asarray(values, dtype=float) for values in self.horizon_y),
        )

    def predict(self, price: float, log_days_left: float = 0.0) -> float:
        p = min(0.999, max(0.001, float(price)))
        lx = math.log(p / (1.0 - p))
        pooled = float(np.interp(lx, self.global_x, self.global_y))
        days = math.expm1(max(0.0, float(log_days_left)))
        bucket = 0 if days <= 7.0 else (1 if days <= 30.0 else 2)
        local = float(np.interp(lx, self.horizon_x[bucket], self.horizon_y[bucket]))
        value = (1.0 - self.blend) * pooled + self.blend * local
        value = (1.0 - self.shrink) * p + self.shrink * value
        return float(min(0.999, max(0.001, value)))

    def to_dict(self) -> dict:
        return {
            "type": "isotonic",
            "global": [self.global_x.tolist(), self.global_y.tolist()],
            "horizons": [
                [xs.tolist(), ys.tolist()]
                for xs, ys in zip(self.horizon_x, self.horizon_y)
            ],
            "blend": self.blend,
            "shrink": self.shrink,
            "n": self.n,
        }


def _horizon_bucket(days_left: float) -> int:
    return 0 if days_left <= 7.0 else (1 if days_left <= 30.0 else 2)


def fit_isotonic_calibration(
    markets: list[dict], blend: float = 0.5, shrink: float = 0.0
) -> IsotonicCalibration:
    """Fit market-equal-weighted isotonic curves on the training split."""
    rows_x: list[float] = []
    rows_y: list[float] = []
    rows_w: list[float] = []
    rows_b: list[int] = []
    for market in markets:
        history = market.get("history") or []
        if len(history) < 2:
            continue
        weight = 1.0 / len(history)
        outcome = float(market["outcome"])
        total = len(history) - 1
        for index, (_ts, raw_price) in enumerate(history):
            price = min(0.999, max(0.001, float(raw_price)))
            days_left = total - index
            rows_x.append(math.log(price / (1.0 - price)))
            rows_y.append(outcome)
            rows_w.append(weight)
            rows_b.append(_horizon_bucket(days_left))
    if not rows_x:
        return IsotonicCalibration()
    xs = np.array(rows_x, dtype=float)
    ys = np.array(rows_y, dtype=float)
    ws = np.array(rows_w, dtype=float)
    buckets = np.array(rows_b, dtype=int)
    global_x, global_y = _weighted_pava(xs, ys, ws)
    curve_x, curve_y = [], []
    for bucket in range(3):
        mask = buckets == bucket
        if float(ws[mask].sum()) >= 3.0 and len(np.unique(xs[mask])) >= 2:
            bx, by = _weighted_pava(xs[mask], ys[mask], ws[mask])
        else:
            bx, by = global_x, global_y
        curve_x.append(bx)
        curve_y.append(by)
    return IsotonicCalibration(
        global_x=global_x,
        global_y=global_y,
        horizon_x=tuple(curve_x),
        horizon_y=tuple(curve_y),
        blend=blend,
        shrink=shrink,
        n=int(len(xs)),
    )


def fit_calibration(markets: list[dict], iterations: int = 40) -> Calibration:
    """Fit the calibration on the training split's snapshots (market-weighted)."""
    rows: list[list[float]] = []
    labels: list[float] = []
    weights: list[float] = []
    for market in markets:
        history = market.get("history") or []
        if len(history) < 2:
            continue
        weight = 1.0 / len(history)
        outcome = float(market["outcome"])
        total = len(history) - 1
        for index, (_ts, raw_price) in enumerate(history):
            price = min(0.999, max(0.001, float(raw_price)))
            days_left = total - index
            rows.append([1.0, math.log(price / (1.0 - price)), math.log1p(days_left)])
            labels.append(outcome)
            weights.append(weight)
    if not rows:
        return Calibration()
    x = np.array(rows, dtype=float)
    y = np.array(labels, dtype=float)
    w = np.array(weights, dtype=float)
    w /= w.sum()
    theta = np.array([0.0, 1.0, 0.0])
    for _ in range(iterations):
        z = np.clip(x @ theta, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        grad = x.T @ (w * (q - y))
        hessian = (x * ((w * q * (1.0 - q))[:, None])).T @ x
        theta -= np.linalg.solve(hessian + 1e-4 * np.eye(3), grad)
    return Calibration(
        a=float(theta[0]), b=float(theta[1]), c=float(theta[2]), n=int(len(rows))
    )


def teacher_factors(
    obs: np.ndarray,
    calibration: Calibration,
    edge: float = 0.04,
    half_spread: float = 0.0,
    exit_edge: float = 0.0,
    max_stake: float = 0.3,
    kelly_fraction: float = 0.5,
) -> tuple[int, int]:
    """Simple teacher: enter when net-of-spread calibrated edge clears `edge`.

    One entry per market, half-Kelly capped at `max_stake` of wealth; exits
    when the edge against the held side flips past `exit_edge`.
    """
    price = float(obs[0])
    log_days_left = float(obs[6]) * 5.0
    cash_frac = float(obs[8])
    yes_frac = float(obs[9])
    no_frac = float(obs[10])
    fair = calibration.predict(price, log_days_left)
    ask_yes = price + half_spread
    bid_yes = price - half_spread
    no_price = 1.0 - price
    ask_no = no_price + half_spread
    edge_yes = fair - ask_yes
    edge_no = (1.0 - fair) - ask_no
    # Exit stale inventory before opening anything new. Only one entry per
    # market: never average down into a losing position.
    if yes_frac > 1e-6:
        return (OP_SELL_YES, STAKE_BUCKETS - 1) if fair - bid_yes < -exit_edge else (OP_WAIT, 0)
    if no_frac > 1e-6:
        return (OP_SELL_NO, STAKE_BUCKETS - 1) if (1.0 - fair) - (no_price - half_spread) < -exit_edge else (OP_WAIT, 0)
    if edge_yes > edge and cash_frac > 1e-6 and price < 0.998:
        kelly = kelly_fraction * edge_yes / max(1.0 - ask_yes, 1e-6)
        stake_wealth = min(max_stake, max(0.0, kelly))
        stake = stake_bucket_for(min(1.0, stake_wealth / max(cash_frac, 1e-6)))
        return OP_BUY_YES, stake
    if edge_no > edge and cash_frac > 1e-6 and price > 0.002:
        kelly = kelly_fraction * edge_no / max(1.0 - ask_no, 1e-6)
        stake_wealth = min(max_stake, max(0.0, kelly))
        stake = stake_bucket_for(min(1.0, stake_wealth / max(cash_frac, 1e-6)))
        return OP_BUY_NO, stake
    return OP_WAIT, 0


def teacher_action(
    obs: np.ndarray,
    calibration: Calibration,
    edge: float = 0.04,
    half_spread: float = 0.0,
    exit_edge: float = 0.0,
    max_stake: float = 0.3,
    kelly_fraction: float = 0.5,
) -> int:
    op, stake = teacher_factors(
        obs,
        calibration,
        edge,
        half_spread,
        exit_edge,
        max_stake,
        kelly_fraction,
    )
    return flat_action(op, stake)
