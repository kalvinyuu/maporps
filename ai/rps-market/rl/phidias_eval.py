"""Phidias Premium 150K futures swing evaluation research.

Simulates the Phidias Premium 150K evaluation rules on daily CME micro-futures
data (10y Yahoo continuous front-month) with VSTOXX (V2TX) as a regime signal:
  start $150,000, profit target +$9,000, EOD trailing drawdown -$4,500, no daily
  loss limit, max 170 micros, overnight/weekend holds, commissions + 1-tick
  slippage per side.

Strategies: SMA200 trend (long/flat or long/short), RSI(2) dip buying in an
uptrend, VSTOXX-filtered variants and an ensemble. Signals use closes through
day t and execute at the next open. Rolling monthly evaluation attempts are
scored separately on dev (2018-2022) and OOS (2023-2026) windows.

Usage:
  python3 rps-market/rl/phidias_eval.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, "data", "market", "futures_daily")
DEFAULT_OUT = os.path.join(ROOT, "data", "market", "futures_daily", "phidias_report.json")

START_EQUITY = 150_000.0
PROFIT_TARGET = 9_000.0
TRAIL_DRAWDOWN = 4_500.0
MAX_MICROS = 170
HORIZON_DAYS = 252
FUNDED_FLOOR_STOP = 150_100.0
PAYOUT_CAP_150K = 2_750.0
DEV_END = "2022-12-31"
EVAL_START = "2018-07-01"

INSTRUMENTS = {
    "ES": {"file": "ES_F.csv", "mult": 5.0, "tick_value": 1.25, "group": "index"},
    "NQ": {"file": "NQ_F.csv", "mult": 2.0, "tick_value": 0.50, "group": "index"},
    "YM": {"file": "YM_F.csv", "mult": 0.5, "tick_value": 0.50, "group": "index"},
    "RTY": {"file": "RTY_F.csv", "mult": 5.0, "tick_value": 0.50, "group": "index"},
    "GC": {"file": "GC_F.csv", "mult": 10.0, "tick_value": 1.00, "group": "metal"},
    "SI": {"file": "SI_F.csv", "mult": 1000.0, "tick_value": 5.00, "group": "metal"},
    "HG": {"file": "HG_F.csv", "mult": 2500.0, "tick_value": 1.25, "group": "metal"},
    "PL": {"file": "PL_F.csv", "mult": 50.0, "tick_value": 5.00, "group": "metal"},
    "CL": {"file": "CL_F.csv", "mult": 100.0, "tick_value": 1.00, "group": "energy"},
    "NG": {"file": "NG_F.csv", "mult": 1000.0, "tick_value": 1.00, "group": "energy"},
    "ZC": {"file": "ZC_F.csv", "mult": 50.0, "tick_value": 12.50, "group": "grain"},
    "ZS": {"file": "ZS_F.csv", "mult": 50.0, "tick_value": 12.50, "group": "grain"},
    "ZW": {"file": "ZW_F.csv", "mult": 50.0, "tick_value": 12.50, "group": "grain"},
    "6E": {"file": "6E_F.csv", "mult": 12500.0, "tick_value": 1.25, "group": "fx"},
}
INDEX = ("ES", "NQ", "YM", "RTY")
COMMODITIES = ("GC", "SI", "HG", "PL", "CL", "NG", "ZC", "ZS", "ZW")
FX = ("6E",)
ALL_SYMBOLS = INDEX + COMMODITIES + FX


@dataclass(frozen=True)
class CostModel:
    commission_per_micro_side: float = 0.50
    slippage_ticks_per_side: float = 1.0


@dataclass(frozen=True)
class Strategy:
    name: str
    components: tuple[tuple[str, float], ...]
    target_vol: float = 0.20
    risk_scale_mode: str = "none"
    universe: tuple[str, ...] | None = None
    hold_weekends: bool = True
    sizing: str = "vol"
    contracts_per_signal: int = 1
    max_total_contracts: int = 4
    dd_throttle: float = 0.0


def read_futures(data_dir: str) -> dict[str, pd.DataFrame]:
    frames = {}
    for symbol, meta in INSTRUMENTS.items():
        path = os.path.join(data_dir, meta["file"])
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        frame = frame[["open", "high", "low", "close"]].astype(float)
        frames[symbol] = frame
    dates = None
    for frame in frames.values():
        dates = frame.index if dates is None else dates.intersection(frame.index)
    assert dates is not None
    return {symbol: frame.loc[dates] for symbol, frame in frames.items()}


def read_vol_series(data_dir: str) -> tuple[pd.Series, pd.Series]:
    v2tx = pd.read_csv(os.path.join(data_dir, "V2TX.csv"), parse_dates=["date"]).set_index("date")
    v2tx = v2tx["close"].astype(float).sort_index()
    vix = pd.read_csv(os.path.join(data_dir, "VIX.csv"), parse_dates=["date"]).set_index("date")
    vix = vix["close"].astype(float).sort_index()
    return v2tx, vix


def compute_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(100.0)


def build_mr_signal(
    close: pd.Series,
    rsi: pd.Series,
    sma200: pd.Series,
    filter_ok: np.ndarray | None = None,
    max_hold: int = 5,
) -> np.ndarray:
    """Long-only dip buying above SMA200; exit on RSI>60, 5 days, or trend loss."""
    close_values = close.to_numpy(dtype=float)
    rsi_values = rsi.to_numpy(dtype=float)
    sma_values = sma200.to_numpy(dtype=float)
    signal = np.zeros(len(close_values))
    in_pos = False
    hold = 0
    for index in range(len(close_values)):
        if not in_pos:
            allowed = True if filter_ok is None else bool(filter_ok[index])
            if (
                index >= 1
                and allowed
                and rsi_values[index] < 10.0
                and np.isfinite(sma_values[index])
                and close_values[index] > sma_values[index]
            ):
                in_pos = True
                hold = 0
        else:
            hold += 1
            if (
                rsi_values[index] > 60.0
                or hold >= max_hold
                or not np.isfinite(sma_values[index])
                or close_values[index] <= sma_values[index]
            ):
                in_pos = False
        signal[index] = 1.0 if in_pos else 0.0
    return signal


def build_breakout_signal(
    close: pd.Series, high: pd.Series, low: pd.Series, entry_window: int = 100, exit_window: int = 50
) -> np.ndarray:
    """Long/flat Donchian breakout: enter above prior 100d high, exit below prior 50d low."""
    upper = high.rolling(entry_window).max().shift(1).to_numpy(dtype=float)
    lower = low.rolling(exit_window).min().shift(1).to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    signal = np.zeros(len(close_values))
    in_pos = False
    for index in range(len(close_values)):
        if not in_pos:
            if np.isfinite(upper[index]) and close_values[index] > upper[index]:
                in_pos = True
        else:
            if np.isfinite(lower[index]) and close_values[index] < lower[index]:
                in_pos = False
        signal[index] = 1.0 if in_pos else 0.0
    return signal


def build_arrays(data_dir: str) -> dict:
    frames = read_futures(data_dir)
    dates = frames["ES"].index
    v2tx_full, vix_full = read_vol_series(data_dir)
    v2tx_pct_full = v2tx_full.rolling(252, min_periods=60).apply(
        lambda window: float((window[:-1] < window[-1]).mean()), raw=True
    )
    v2tx = v2tx_full.reindex(dates).ffill()
    vix = vix_full.reindex(dates).ffill()
    v2tx_pct = v2tx_pct_full.reindex(dates).ffill()
    v2tx_falling = (v2tx < v2tx.shift(1)).astype(float)
    high_vol = (v2tx_pct >= 0.70).to_numpy(dtype=float)
    falling_ok = ((v2tx_pct >= 0.50) & (v2tx_falling > 0.0)).to_numpy(dtype=float)

    arrays: dict = {
        "dates": np.array([day.strftime("%Y-%m-%d") for day in dates]),
        "open": {},
        "close": {},
        "vol": {},
        "signals": {
            "trend_lf": {},
            "trend_ls": {},
            "trend_bo": {},
            "trend_mom": {},
            "mr_none": {},
            "mr_high": {},
            "mr_falling": {},
        },
        "strength": {
            "trend_lf": {},
            "trend_ls": {},
            "trend_bo": {},
            "trend_mom": {},
            "mr_none": {},
            "mr_high": {},
            "mr_falling": {},
        },
        "v2tx_pct": v2tx_pct.to_numpy(dtype=float),
        "v2tx": v2tx.to_numpy(dtype=float),
        "vix": vix.to_numpy(dtype=float),
    }
    for symbol, frame in frames.items():
        close = frame["close"]
        arrays["open"][symbol] = frame["open"].to_numpy(dtype=float)
        arrays["close"][symbol] = close.to_numpy(dtype=float)
        returns = close.pct_change()
        vol = returns.rolling(20).std() * math.sqrt(252.0)
        arrays["vol"][symbol] = vol.clip(lower=0.06, upper=1.5).to_numpy(dtype=float)
        sma200 = close.rolling(200).mean()
        rsi = compute_rsi(close, 2)
        trend_lf = ((close > sma200) & sma200.notna()).to_numpy(dtype=float)
        trend_ls = np.where(
            sma200.isna().to_numpy(), 0.0, np.where(close.to_numpy() > sma200.to_numpy(), 1.0, -1.0)
        )
        arrays["signals"]["trend_lf"][symbol] = trend_lf
        arrays["signals"]["trend_ls"][symbol] = trend_ls
        mom252 = close.pct_change(252)
        trend_mom = (
            ((mom252 > 0.0) & (close > sma200) & sma200.notna())
            .astype(float)
            .to_numpy()
        )
        arrays["signals"]["trend_mom"][symbol] = trend_mom
        arrays["signals"]["trend_bo"][symbol] = build_breakout_signal(
            close, frame["high"], frame["low"]
        )
        arrays["signals"]["mr_none"][symbol] = build_mr_signal(close, rsi, sma200)
        arrays["signals"]["mr_high"][symbol] = build_mr_signal(
            close, rsi, sma200, filter_ok=high_vol > 0.0
        )
        arrays["signals"]["mr_falling"][symbol] = build_mr_signal(
            close, rsi, sma200, filter_ok=falling_ok > 0.0
        )
        arrays["strength"]["trend_lf"][symbol] = np.nan_to_num(
            (close / sma200 - 1.0).to_numpy(dtype=float)
        )
        arrays["strength"]["trend_ls"][symbol] = arrays["strength"]["trend_lf"][symbol]
        arrays["strength"]["trend_bo"][symbol] = np.nan_to_num(
            close.pct_change(63).to_numpy(dtype=float)
        )
        arrays["strength"]["trend_mom"][symbol] = np.nan_to_num(
            mom252.to_numpy(dtype=float)
        )
        mr_strength = np.clip(50.0 - rsi.to_numpy(dtype=float), 0.0, 50.0)
        arrays["strength"]["mr_none"][symbol] = mr_strength
        arrays["strength"]["mr_high"][symbol] = mr_strength
        arrays["strength"]["mr_falling"][symbol] = mr_strength
    gap = np.zeros(len(dates), dtype=bool)
    date_values = dates.to_numpy()
    for index in range(1, len(date_values)):
        gap[index] = (date_values[index] - date_values[index - 1]).astype("timedelta64[D]") > np.timedelta64(3, "D")
    arrays["weekend_gap_before"] = gap
    return arrays


def round_contracts(value: float) -> int:
    if not np.isfinite(value):
        return 0
    return int(math.floor(value + 0.5)) if value >= 0 else int(math.ceil(value - 0.5))


def size_targets(
    arrays: dict,
    strategy: Strategy,
    day: int,
    equity: float,
    max_micros: int = MAX_MICROS,
    risk_scale: float = 1.0,
) -> dict[str, int]:
    """Target micro contracts for execution at the next open, using data at `day`."""
    symbols = strategy.universe or tuple(INSTRUMENTS)
    gap = arrays.get("weekend_gap_before")
    if (
        not strategy.hold_weekends
        and gap is not None
        and day + 2 < len(gap)
        and bool(gap[day + 2])
    ):
        return {symbol: 0 for symbol in INSTRUMENTS}
    raw = {symbol: 0.0 for symbol in INSTRUMENTS}
    if strategy.sizing == "fixed_cap":
        candidates = []
        for signal_key, _share in strategy.components:
            signal_map = arrays["signals"][signal_key]
            strength_map = arrays.get("strength", {}).get(signal_key, {})
            for symbol in symbols:
                signal = signal_map[symbol][day]
                if not np.isfinite(signal) or signal == 0.0:
                    continue
                strength = 1.0
                if symbol in strength_map:
                    value = float(strength_map[symbol][day])
                    if np.isfinite(value):
                        strength = abs(value) + 1e-6
                candidates.append((strength, symbol, float(signal)))
        candidates.sort(reverse=True)
        slots = max(1, int(round(strategy.max_total_contracts * risk_scale)))
        chosen: dict[str, int] = {}
        for _strength, symbol, signal in candidates:
            if symbol in chosen:
                continue
            chosen[symbol] = round_contracts(signal)
            if len(chosen) >= slots:
                break
        for symbol, value in chosen.items():
            raw[symbol] = float(value)
    elif strategy.sizing == "fixed":
        for signal_key, _share in strategy.components:
            signal_map = arrays["signals"][signal_key]
            for symbol in symbols:
                signal = signal_map[symbol][day]
                if np.isfinite(signal) and signal != 0.0:
                    raw[symbol] += signal * strategy.contracts_per_signal
        for symbol in symbols:
            raw[symbol] = max(
                -float(strategy.contracts_per_signal),
                min(float(strategy.contracts_per_signal), raw[symbol]),
            )
        if risk_scale < 1.0:
            for symbol in symbols:
                raw[symbol] = round_contracts(raw[symbol] * risk_scale)
    else:
        scale = risk_scale
        if strategy.risk_scale_mode == "vstoxx_high":
            percentile = arrays["v2tx_pct"][day]
            if np.isfinite(percentile) and percentile >= 0.80:
                scale *= 0.5
        for signal_key, share in strategy.components:
            signal_map = arrays["signals"][signal_key]
            active = [
                symbol
                for symbol in symbols
                if signal_map[symbol][day] != 0.0 and np.isfinite(signal_map[symbol][day])
            ]
            if not active:
                continue
            budget = share * strategy.target_vol * equity * scale / math.sqrt(len(active))
            for symbol in active:
                price = arrays["close"][symbol][day]
                vol = arrays["vol"][symbol][day]
                if price <= 0.0 or not np.isfinite(vol) or vol <= 0.0:
                    continue
                raw[symbol] += (
                    signal_map[symbol][day]
                    * budget
                    / (price * INSTRUMENTS[symbol]["mult"] * vol)
                )
    contracts = {symbol: round_contracts(raw[symbol]) for symbol in INSTRUMENTS}
    total = sum(abs(value) for value in contracts.values())
    if total > max_micros:
        scale = max_micros / total
        contracts = {
            symbol: round_contracts(value * scale) for symbol, value in contracts.items()
        }
        while sum(abs(value) for value in contracts.values()) > max_micros:
            symbol = max(contracts, key=lambda key: abs(contracts[key]))
            contracts[symbol] -= 1 if contracts[symbol] > 0 else -1
    return contracts


def strategy_risk_scale(strategy: Strategy, equity: float, peak: float) -> float:
    if strategy.dd_throttle > 0.0 and peak > 0.0:
        drawdown = max(0.0, peak - equity)
        if drawdown > 0.0:
            return max(0.25, 1.0 - drawdown / strategy.dd_throttle)
    return 1.0


def simulate(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    costs: CostModel = CostModel(),
    rules: bool = True,
    start_equity: float = START_EQUITY,
    horizon_days: int | None = None,
) -> dict:
    """Run the strategy from start_idx (signal day) onward.

    With rules=True stops on +9000 target or EOD trailing -4500 breach.
    With rules=False returns the continuous equity path to end_idx.
    """
    equity = start_equity
    peak = start_equity
    positions = {symbol: 0 for symbol in INSTRUMENTS}
    daily_net: list[float] = []
    equity_curve: list[float] = []
    status = "timeout"
    max_daily_profit = 0.0
    max_drawdown = 0.0
    min_equity = start_equity
    weekend_pnl = 0.0
    gap = arrays.get("weekend_gap_before")
    if gap is None:
        gap = np.zeros(len(arrays["open"]["ES"]), dtype=bool)
    days = 0
    stop_idx = end_idx if horizon_days is None else min(end_idx, start_idx + 1 + horizon_days)
    for day in range(start_idx + 1, stop_idx):
        targets = size_targets(
            arrays,
            strategy,
            day - 1,
            equity,
            risk_scale=strategy_risk_scale(strategy, equity, peak),
        )
        pnl = 0.0
        cost = 0.0
        for symbol, meta in INSTRUMENTS.items():
            old = positions[symbol]
            new = targets[symbol]
            open_price = arrays["open"][symbol][day]
            close_price = arrays["close"][symbol][day]
            prev_close = arrays["close"][symbol][day - 1]
            mult = meta["mult"]
            gap_pnl = old * (open_price - prev_close) * mult
            pnl += gap_pnl
            if bool(gap[day]):
                weekend_pnl += gap_pnl
            pnl += new * (close_price - open_price) * mult
            delta = abs(new - old)
            if delta:
                cost += delta * (
                    costs.commission_per_micro_side
                    + costs.slippage_ticks_per_side * meta["tick_value"]
                )
            positions[symbol] = new
        net = pnl - cost
        equity += net
        days += 1
        daily_net.append(net)
        equity_curve.append(equity)
        max_daily_profit = max(max_daily_profit, net)
        min_equity = min(min_equity, equity)
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
        if rules:
            if equity >= start_equity + PROFIT_TARGET:
                status = "pass"
                break
            if equity < peak - TRAIL_DRAWDOWN:
                status = "fail"
                break
    total_profit = equity - start_equity
    consistency = (
        max_daily_profit / total_profit if total_profit > 0 and max_daily_profit > 0 else 0.0
    )
    return {
        "status": status,
        "days": days,
        "final_equity": float(equity),
        "max_drawdown": float(max_drawdown),
        "min_equity": float(min_equity),
        "max_daily_profit": float(max_daily_profit),
        "consistency_ratio": float(consistency),
        "weekend_pnl": float(weekend_pnl),
        "daily_net": np.array(daily_net, dtype=float),
        "equity_curve": np.array(equity_curve, dtype=float),
    }


def continuous_stats(
    arrays: dict, strategy: Strategy, start_idx: int, end_idx: int
) -> dict:
    result = simulate(arrays, strategy, start_idx, end_idx, rules=False)
    curve = np.concatenate([[START_EQUITY], result["equity_curve"]])
    daily = result["daily_net"]
    returns = daily / np.maximum(curve[:-1], 1e-9)
    if len(returns) < 2:
        return {}
    years = len(returns) / 252.0
    total = curve[-1] / curve[0] - 1.0
    cagr = (curve[-1] / curve[0]) ** (1.0 / max(years, 1e-9)) - 1.0
    vol = float(returns.std(ddof=1) * math.sqrt(252.0))
    sharpe = float(returns.mean() / returns.std(ddof=1) * math.sqrt(252.0)) if returns.std(ddof=1) > 0 else 0.0
    peak = np.maximum.accumulate(curve)
    drawdowns = (peak - curve) / np.maximum(peak, 1e-9)
    max_dd = float(np.max(peak - curve))
    total_pnl = float(daily.sum())
    return {
        "days": len(returns),
        "cagr": float(cagr),
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_pct": float(np.max(drawdowns)),
        "final_equity": float(curve[-1]),
        "total_return": float(total),
        "weekend_pnl_share": float(result["weekend_pnl"] / total_pnl)
        if abs(total_pnl) > 1e-9
        else 0.0,
    }


def funded_floor(peak: float) -> float:
    """Funded EOD trailing floor: trails peak - 4500, then locks at 150,100."""
    return min(peak - TRAIL_DRAWDOWN, FUNDED_FLOOR_STOP)


def cycle_eligible(cycle_profit: float, best_day: float, target_amount: float) -> bool:
    """Funded payout eligibility for one cycle: target hit and best day <= 30%."""
    return cycle_profit >= target_amount and best_day <= 0.30 * cycle_profit


def simulate_funded_attempt(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    target_frac: float = 0.0075,
    cycle_days: int = 5,
    horizon_days: int = HORIZON_DAYS,
    costs: CostModel = CostModel(),
) -> dict:
    """Simulate a funded 150K account for one rolling window.

    Checks EOD funded floor (locks at 150,100) every day, and at each cycle
    boundary (5 trading days) checks whether cycle profit clears
    target_frac * 150K and whether the best day is <=30% of cycle profit.
    Eligible cycles are counted as payouts (gross capped at the 150K cycle cap).
    """
    equity = START_EQUITY
    peak = START_EQUITY
    positions = {symbol: 0 for symbol in INSTRUMENTS}
    daily_net: list[float] = []
    cycle_start_equity = START_EQUITY
    cycle_best_day = 0.0
    payouts: list[dict] = []
    status = "survived"
    bust_day = None
    consistency_fail_cycles = 0
    positive_cycles = 0
    total_cycles = 0
    target_amount = target_frac * START_EQUITY
    stop_idx = min(end_idx, start_idx + 1 + horizon_days)
    for day in range(start_idx + 1, stop_idx):
        targets = size_targets(
            arrays,
            strategy,
            day - 1,
            equity,
            risk_scale=strategy_risk_scale(strategy, equity, peak),
        )
        pnl = 0.0
        cost = 0.0
        for symbol, meta in INSTRUMENTS.items():
            old = positions[symbol]
            new = targets[symbol]
            open_price = arrays["open"][symbol][day]
            close_price = arrays["close"][symbol][day]
            prev_close = arrays["close"][symbol][day - 1]
            mult = meta["mult"]
            pnl += old * (open_price - prev_close) * mult
            pnl += new * (close_price - open_price) * mult
            delta = abs(new - old)
            if delta:
                cost += delta * (
                    costs.commission_per_micro_side
                    + costs.slippage_ticks_per_side * meta["tick_value"]
                )
            positions[symbol] = new
        net = pnl - cost
        equity += net
        daily_net.append(net)
        peak = max(peak, equity)
        if equity < funded_floor(peak):
            status = "bust"
            bust_day = len(daily_net)
            break
        cycle_best_day = max(cycle_best_day, net)
        if len(daily_net) % cycle_days == 0:
            total_cycles += 1
            cycle_profit = equity - cycle_start_equity
            if cycle_profit > 0:
                positive_cycles += 1
            if cycle_eligible(cycle_profit, cycle_best_day, target_amount):
                payouts.append(
                    {
                        "day": len(daily_net),
                        "gross": min(cycle_profit, PAYOUT_CAP_150K),
                    }
                )
            elif cycle_profit > 0 and cycle_best_day > 0.30 * cycle_profit:
                consistency_fail_cycles += 1
            cycle_start_equity = equity
            cycle_best_day = 0.0
    return {
        "status": status,
        "days": len(daily_net),
        "bust_day": bust_day,
        "final_equity": float(equity),
        "payouts": payouts,
        "payout_count": len(payouts),
        "gross_payout": float(sum(item["gross"] for item in payouts)),
        "total_cycles": total_cycles,
        "positive_cycles": positive_cycles,
        "consistency_fail_cycles": consistency_fail_cycles,
    }


def rolling_funded(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    target_frac: float = 0.0075,
    cycle_days: int = 5,
    horizon_days: int = HORIZON_DAYS,
) -> dict:
    starts = month_starts(arrays, start_idx, end_idx)
    results = [
        simulate_funded_attempt(
            arrays, strategy, start, end_idx, target_frac, cycle_days, horizon_days
        )
        for start in starts
    ]
    busts = [r for r in results if r["status"] == "bust"]
    with_payout = [r for r in results if r["payout_count"] > 0]
    first_days = [r["payouts"][0]["day"] for r in with_payout]
    total_cycles = sum(r["total_cycles"] for r in results)
    eligible_cycles = sum(r["payout_count"] for r in results)
    positive_cycles = sum(r["positive_cycles"] for r in results)
    consistency_fails = sum(r["consistency_fail_cycles"] for r in results)
    return {
        "attempts": len(results),
        "busts": len(busts),
        "bust_rate": len(busts) / max(1, len(results)),
        "attempts_with_payout": len(with_payout),
        "median_payouts_per_attempt": float(np.median([r["payout_count"] for r in results])),
        "mean_payouts_per_attempt": float(np.mean([r["payout_count"] for r in results])),
        "median_days_to_first_payout": float(np.median(first_days)) if first_days else None,
        "cycle_hit_rate": eligible_cycles / max(1, total_cycles),
        "positive_cycle_consistency_fail_rate": consistency_fails / max(1, positive_cycles),
        "mean_gross_payout_per_attempt": float(
            np.mean([r["gross_payout"] for r in results])
        ),
        "total_cycles": total_cycles,
    }


def simulate_funded_monthly(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    monthly_target_frac: float = 0.0075,
    horizon_days: int = HORIZON_DAYS,
    payout_interval: int = 5,
    month_days: int = 21,
    min_payout: float = 500.0,
    costs: CostModel = CostModel(),
) -> dict:
    """Funded 150K with a monthly profit goal and 5-day payout checks.

    Consistency (best day <=30% of profit) is evaluated on profit accumulated
    since the last payout (or within the month for the monthly goal).
    """
    equity = START_EQUITY
    peak = START_EQUITY
    positions = {symbol: 0 for symbol in INSTRUMENTS}
    month_profit = 0.0
    month_best = 0.0
    since_profit = 0.0
    since_best = 0.0
    payouts: list[float] = []
    good_months = 0
    total_months = 0
    status = "survived"
    bust_day = None
    monthly_target = monthly_target_frac * START_EQUITY
    stop_idx = min(end_idx, start_idx + 1 + horizon_days)
    days = 0
    for day in range(start_idx + 1, stop_idx):
        targets = size_targets(
            arrays,
            strategy,
            day - 1,
            equity,
            risk_scale=strategy_risk_scale(strategy, equity, peak),
        )
        pnl = 0.0
        cost = 0.0
        for symbol, meta in INSTRUMENTS.items():
            old = positions[symbol]
            new = targets[symbol]
            open_price = arrays["open"][symbol][day]
            close_price = arrays["close"][symbol][day]
            prev_close = arrays["close"][symbol][day - 1]
            mult = meta["mult"]
            pnl += old * (open_price - prev_close) * mult
            pnl += new * (close_price - open_price) * mult
            delta = abs(new - old)
            if delta:
                cost += delta * (
                    costs.commission_per_micro_side
                    + costs.slippage_ticks_per_side * meta["tick_value"]
                )
            positions[symbol] = new
        net = pnl - cost
        equity += net
        days += 1
        peak = max(peak, equity)
        if equity < funded_floor(peak):
            status = "bust"
            bust_day = days
            break
        month_profit += net
        month_best = max(month_best, net)
        since_profit += net
        since_best = max(since_best, net)
        if days % month_days == 0:
            total_months += 1
            if month_profit >= monthly_target and month_best <= 0.30 * month_profit:
                good_months += 1
            month_profit = 0.0
            month_best = 0.0
        if days % payout_interval == 0:
            if since_profit >= min_payout and since_best <= 0.30 * since_profit:
                payouts.append(min(since_profit, PAYOUT_CAP_150K))
                since_profit = 0.0
                since_best = 0.0
    return {
        "status": status,
        "days": days,
        "bust_day": bust_day,
        "final_equity": float(equity),
        "payout_count": len(payouts),
        "total_payout": float(sum(payouts)),
        "good_months": good_months,
        "total_months": total_months,
    }


def rolling_funded_monthly(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    monthly_target_frac: float = 0.0075,
    horizon_days: int = HORIZON_DAYS,
) -> dict:
    starts = month_starts(arrays, start_idx, end_idx)
    results = [
        simulate_funded_monthly(
            arrays, strategy, start, end_idx, monthly_target_frac, horizon_days
        )
        for start in starts
    ]
    busts = [r for r in results if r["status"] == "bust"]
    with_payout = [r for r in results if r["payout_count"] > 0]
    first_days = []
    for result in results:
        if result["payout_count"] > 0:
            first_days.append(result["bust_day"] if result["bust_day"] else result["days"])
    good_months = sum(r["good_months"] for r in results)
    total_months = sum(r["total_months"] for r in results)
    return {
        "attempts": len(results),
        "busts": len(busts),
        "bust_rate": len(busts) / max(1, len(results)),
        "attempts_with_payout": len(with_payout),
        "payout_rate": len(with_payout) / max(1, len(results)),
        "median_payouts_per_attempt": float(np.median([r["payout_count"] for r in results])),
        "mean_payouts_per_attempt": float(np.mean([r["payout_count"] for r in results])),
        "mean_payout_per_attempt": float(np.mean([r["total_payout"] for r in results])),
        "good_month_rate": good_months / max(1, total_months),
        "mean_good_months_per_attempt": float(
            np.mean([r["good_months"] for r in results])
        ),
    }


def month_starts(arrays: dict, start_idx: int, end_idx: int) -> list[int]:
    dates = arrays["dates"]
    starts = []
    previous_month = None
    for index in range(start_idx, end_idx):
        month = str(dates[index])[:7]
        if month != previous_month:
            starts.append(index)
            previous_month = month
    return starts


def rolling_eval(
    arrays: dict,
    strategy: Strategy,
    start_idx: int,
    end_idx: int,
    horizon_days: int = HORIZON_DAYS,
) -> dict:
    starts = month_starts(arrays, start_idx, end_idx)
    results = [
        simulate(arrays, strategy, start, end_idx, rules=True, horizon_days=horizon_days)
        for start in starts
    ]
    passes = [r for r in results if r["status"] == "pass"]
    fails = [r for r in results if r["status"] == "fail"]
    timeouts = [r for r in results if r["status"] == "timeout"]
    pass_days = [r["days"] for r in passes]
    return {
        "attempts": len(results),
        "passes": len(passes),
        "fails": len(fails),
        "timeouts": len(timeouts),
        "pass_rate": len(passes) / max(1, len(results)),
        "fail_rate": len(fails) / max(1, len(results)),
        "median_pass_days": float(np.median(pass_days)) if pass_days else None,
        "mean_pass_days": float(np.mean(pass_days)) if pass_days else None,
        "median_max_dd": float(np.median([r["max_drawdown"] for r in results])),
        "consistency_violation_rate": float(
            np.mean([1.0 if r["consistency_ratio"] > 0.30 else 0.0 for r in passes])
        )
        if passes
        else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--target-vol", type=float, default=0.20)
    parser.add_argument("--five-day-stress", action="store_true")
    args = parser.parse_args()

    arrays = build_arrays(args.data)
    dates = arrays["dates"]
    eval_start_idx = int(np.searchsorted(dates, EVAL_START))
    dev_end_idx = int(np.searchsorted(dates, DEV_END, side="right"))
    total_n = len(dates)
    print(
        f"bars={total_n} {dates[0]} -> {dates[-1]} eval_start={dates[eval_start_idx]} "
        f"dev_end={dates[dev_end_idx - 1]} oos_start={dates[dev_end_idx]}",
        flush=True,
    )

    def strategy_set(target_vol: float) -> list[Strategy]:
        return [
            Strategy(
                "comm_trend_lf_c4",
                (("trend_lf", 1.0),),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=4,
            ),
            Strategy(
                "comm_trend_mom_c4",
                (("trend_mom", 1.0),),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=4,
            ),
            Strategy(
                "comm_trend_bo_c4",
                (("trend_bo", 1.0),),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=4,
            ),
            Strategy(
                "comm_mr_c2",
                (("mr_none", 1.0),),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=2,
            ),
            Strategy(
                "comm_ens_c4",
                (("trend_lf", 0.5), ("mr_none", 0.5)),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=4,
            ),
            Strategy(
                "comm_ens_c4_dd",
                (("trend_lf", 0.5), ("mr_none", 0.5)),
                universe=COMMODITIES,
                sizing="fixed_cap",
                max_total_contracts=4,
                dd_throttle=2500.0,
            ),
            Strategy(
                "all_ens_c4_dd",
                (("trend_lf", 0.5), ("mr_none", 0.5)),
                sizing="fixed_cap",
                max_total_contracts=4,
                dd_throttle=2500.0,
            ),
            Strategy(
                "comm_ens_c1",
                (("trend_lf", 0.5), ("mr_none", 0.5)),
                universe=COMMODITIES,
                sizing="fixed",
                contracts_per_signal=1,
            ),
        ]

    report: dict = {
        "rules": {
            "start_equity": START_EQUITY,
            "profit_target": PROFIT_TARGET,
            "trail_drawdown": TRAIL_DRAWDOWN,
            "max_micros": MAX_MICROS,
            "horizon_days": HORIZON_DAYS,
        },
        "data": {
            "bars": total_n,
            "first": str(dates[0]),
            "last": str(dates[-1]),
            "eval_start": str(dates[eval_start_idx]),
            "dev_end": str(dates[dev_end_idx - 1]),
            "oos_start": str(dates[dev_end_idx]),
        },
        "strategies": {},
    }

    print(
        f"\n== Strategies at target_vol={args.target_vol:.0%} (dev/OOS continuous + rolling eval) ==",
        flush=True,
    )
    for strategy in strategy_set(args.target_vol):
        dev_stats = continuous_stats(arrays, strategy, eval_start_idx, dev_end_idx)
        oos_stats = continuous_stats(arrays, strategy, dev_end_idx, total_n)
        dev_eval = rolling_eval(arrays, strategy, eval_start_idx, dev_end_idx)
        oos_eval = rolling_eval(arrays, strategy, dev_end_idx, total_n)
        report["strategies"][strategy.name] = {
            "dev": dev_stats,
            "oos": oos_stats,
            "dev_eval": dev_eval,
            "oos_eval": oos_eval,
        }
        print(
            f"{strategy.name:20s} dev Sharpe={dev_stats.get('sharpe', 0):+.2f} "
            f"CAGR={dev_stats.get('cagr', 0):+.1%} DD%={dev_stats.get('max_dd_pct', 0):.0%} "
            f"pass={dev_eval['passes']}/{dev_eval['attempts']} "
            f"| OOS Sharpe={oos_stats.get('sharpe', 0):+.2f} "
            f"CAGR={oos_stats.get('cagr', 0):+.1%} DD%={oos_stats.get('max_dd_pct', 0):.0%} "
            f"pass={oos_eval['passes']}/{oos_eval['attempts']} "
            f"fail={oos_eval['fails']} timeout={oos_eval['timeouts']} "
            f"medDays={oos_eval['median_pass_days']} "
            f"consist30={oos_eval['consistency_violation_rate']} "
            f"wkShare={oos_stats.get('weekend_pnl_share', 0):+.0%}",
            flush=True,
        )

    print("\n== Fixed-cap sensitivity (comm_ens_c4_dd, max total contracts) ==", flush=True)
    sensitivity = {}
    for cap in [2, 4, 6]:
        strategy = Strategy(
            "comm_ens",
            (("trend_lf", 0.5), ("mr_none", 0.5)),
            universe=COMMODITIES,
            sizing="fixed_cap",
            max_total_contracts=cap,
            dd_throttle=2500.0,
        )
        dev_eval = rolling_eval(arrays, strategy, eval_start_idx, dev_end_idx)
        oos_eval = rolling_eval(arrays, strategy, dev_end_idx, total_n)
        oos_stats = continuous_stats(arrays, strategy, dev_end_idx, total_n)
        sensitivity[f"cap{cap}"] = {
            "dev_eval": dev_eval,
            "oos_eval": oos_eval,
            "oos": oos_stats,
        }
        print(
            f"cap={cap} dev pass={dev_eval['passes']}/{dev_eval['attempts']} "
            f"fail={dev_eval['fails']} | OOS pass={oos_eval['passes']}/{oos_eval['attempts']} "
            f"fail={oos_eval['fails']} timeout={oos_eval['timeouts']} "
            f"medDays={oos_eval['median_pass_days']} Sharpe={oos_stats.get('sharpe', 0):+.2f}",
            flush=True,
        )
    report["sensitivity"] = sensitivity

    funded_strategies = [
        Strategy(
            "comm_trend_lf",
            (("trend_lf", 1.0),),
            universe=COMMODITIES,
            sizing="fixed_cap",
            max_total_contracts=4,
        ),
        Strategy(
            "comm_mr",
            (("mr_none", 1.0),),
            universe=COMMODITIES,
            sizing="fixed_cap",
            max_total_contracts=2,
        ),
        Strategy(
            "comm_ens_dd",
            (("trend_lf", 0.5), ("mr_none", 0.5)),
            universe=COMMODITIES,
            sizing="fixed_cap",
            max_total_contracts=4,
            dd_throttle=2500.0,
        ),
        Strategy(
            "all_ens_dd",
            (("trend_lf", 0.5), ("mr_none", 0.5)),
            sizing="fixed_cap",
            max_total_contracts=4,
            dd_throttle=2500.0,
        ),
    ]
    if args.five_day_stress:
        print("\n== Funded 150K phase (5-day payout cycles, 30% consistency) ==", flush=True)
        funded_report = {}
        for strategy in funded_strategies:
            for cap in [2, 4, 6]:
                variant = Strategy(
                    strategy.name,
                    strategy.components,
                    sizing="fixed_cap",
                    max_total_contracts=cap,
                    dd_throttle=strategy.dd_throttle,
                    universe=strategy.universe,
                    hold_weekends=strategy.hold_weekends,
                )
                for target_frac in [0.0075, 0.01]:
                    dev_eval = rolling_funded(
                        arrays, variant, eval_start_idx, dev_end_idx, target_frac
                    )
                    oos_eval = rolling_funded(
                        arrays, variant, dev_end_idx, total_n, target_frac
                    )
                    key = f"{strategy.name}_cap{cap}_target{target_frac:.4f}"
                    funded_report[key] = {"dev": dev_eval, "oos": oos_eval}
                    print(
                        f"{key:44s} target=${target_frac * START_EQUITY:,.0f}/cycle "
                        f"| dev bust={dev_eval['bust_rate']:.0%} hit={dev_eval['cycle_hit_rate']:.0%} "
                        f"| OOS bust={oos_eval['bust_rate']:.0%} "
                        f"hit={oos_eval['cycle_hit_rate']:.0%}",
                        flush=True,
                    )
        report["funded"] = funded_report

    print("\n== Funded 150K monthly goal (0.75%/1% per 21d; 5-day payout checks) ==", flush=True)
    funded_monthly = {}
    for strategy in funded_strategies:
        for cap in [2, 4]:
            variant = Strategy(
                strategy.name,
                strategy.components,
                sizing="fixed_cap",
                max_total_contracts=cap,
                dd_throttle=strategy.dd_throttle,
                universe=strategy.universe,
                hold_weekends=strategy.hold_weekends,
            )
            for target_frac in [0.0075, 0.01]:
                dev_eval = rolling_funded_monthly(
                    arrays, variant, eval_start_idx, dev_end_idx, target_frac
                )
                oos_eval = rolling_funded_monthly(
                    arrays, variant, dev_end_idx, total_n, target_frac
                )
                key = f"{strategy.name}_cap{cap}_monthly{target_frac:.4f}"
                funded_monthly[key] = {"dev": dev_eval, "oos": oos_eval}
                print(
                    f"{key:46s} goal=${target_frac * START_EQUITY:,.0f}/mo "
                    f"| dev bust={dev_eval['bust_rate']:.0%} goodMo={dev_eval['good_month_rate']:.0%} "
                    f"payoutAtt={dev_eval['payout_rate']:.0%} "
                    f"| OOS bust={oos_eval['bust_rate']:.0%} "
                    f"goodMo={oos_eval['good_month_rate']:.0%} "
                    f"payoutAtt={oos_eval['payout_rate']:.0%} "
                    f"meanPayout=${oos_eval['mean_payout_per_attempt']:,.0f} "
                    f"goodMo/att={oos_eval['mean_good_months_per_attempt']:.1f}",
                    flush=True,
                )
    report["funded_monthly"] = funded_monthly

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nsaved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
