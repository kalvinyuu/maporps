"""Backtest rule-based market strategies on free daily data.

Data sources: Binance public klines API (crypto), Yahoo Finance chart API, or
local CSV files (--source local --data-dir ...). Signals at close t are applied
to the next day's return, and turnover pays ``--cost-bps`` per side.

Usage:
  python3 rl/backtest_market.py
  python3 rl/backtest_market.py --source local --data-dir data/market/commodities
  python3 rl/backtest_market.py --source yahoo
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from market_data import fetch_fred_series, load_local_universe
from market_teacher import compute_teacher_features
from systematic_strategy import (
    breakout_positions,
    portfolio_backtest,
    risk_parity_trend_positions,
    walk_forward_returns,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "market"
FRED_DAILY = {
    "WTI": "DCOILWTICO",
    "BRENT": "DCOILBRENTEU",
    "NATGAS": "DHHNGSP",
}
FRED_MONTHLY = {
    "COPPER": "PCOPPUSDM",
    "ALUMINUM": "PALUMUSDM",
    "NICKEL": "PNICKUSDM",
    "ZINC": "PZINCUSDM",
    "LEAD": "PLEADUSDM",
    "TIN": "PTINUSDM",
    "CORN": "PMAIZMTUSDM",
    "WHEAT": "PWHEAMTUSDM",
    "SOYBEANS": "PSOYBUSDM",
    "COTTON": "PCOTTINDUSDM",
    "SUGAR": "PSUGAISAUSDM",
    "COFFEE_ARABICA": "PCOFFOTMUSDM",
    "COFFEE_ROBUSTA": "PCOFFROBUSDM",
    "COCOA": "PCOCOUSDM",
}
FRED_MONTHLY_SYMBOLS = ",".join(FRED_MONTHLY)
FRED_DAILY_SYMBOLS = ",".join(FRED_DAILY)
FRED_INDICES = {
    "SP500": "SP500",
    "DJIA": "DJIA",
    "NASDAQCOM": "NASDAQCOM",
}
FRED_INDICES_SYMBOLS = ",".join(FRED_INDICES)
BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
YAHOO_CHART = "https://query2.finance.yahoo.com/v8/finance/chart"
YAHOO_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
DAY_MS = 86_400_000
CRYPTO_SYMBOLS = "BTCUSDT,ETHUSDT,BNBUSDT,XRPUSDT,ADAUSDT,LTCUSDT"
COMMODITY_SYMBOLS = (
    "GC=F,SI=F,CL=F,BZ=F,NG=F,HG=F,ZC=F,ZS=F,ZW=F,KC=F,SB=F,CT=F"
)


def fetch_klines(
    symbol: str,
    interval: str,
    fetch_start: str,
    end: str | None,
    refresh: bool,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"{symbol}_{interval}.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache, parse_dates=["date"])
        return df

    start_ms = int(
        datetime.fromisoformat(fetch_start)
        .replace(tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )
    end_ms = (
        int(
            datetime.fromisoformat(end)
            .replace(tzinfo=timezone.utc)
            .timestamp()
            * 1000
        )
        if end
        else int(time.time() * 1000)
    )
    rows: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        url = (
            f"{BINANCE_KLINES}?symbol={symbol}&interval={interval}"
            f"&startTime={cursor}&endTime={end_ms}&limit=1000"
        )
        proc = subprocess.run(
            ["curl", "-sS", "--fail", "--max-time", "30", url],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Binance fetch failed for {symbol}: {proc.stderr}")
        raw = json.loads(proc.stdout)
        if not isinstance(raw, list):
            raise RuntimeError(f"Binance error for {symbol}: {raw}")
        if not raw:
            break
        for row in raw:
            rows.append(
                [
                    datetime.fromtimestamp(row[0] / 1000, tz=timezone.utc).date(),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                ]
            )
        cursor = int(raw[-1][0]) + 1
        if len(raw) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        raise RuntimeError(f"No Binance data returned for {symbol}")
    df = pd.DataFrame(
        rows, columns=["date", "open", "high", "low", "close", "volume"]
    ).drop_duplicates("date")
    df["date"] = pd.to_datetime(df["date"])
    df.to_csv(cache, index=False)
    return df


def fetch_yahoo_klines(
    symbol: str,
    interval: str,
    fetch_start: str,
    end: str | None,
    refresh: bool,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"{symbol}_{interval}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["date"])

    start_ts = int(
        datetime.fromisoformat(fetch_start)
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    end_ts = (
        int(
            datetime.fromisoformat(end)
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        if end
        else int(time.time())
    )
    url = (
        f"{YAHOO_CHART}/{quote(symbol, safe='=^')}"
        f"?period1={start_ts}&period2={end_ts}&interval={interval}&events=history"
    )
    proc = subprocess.run(
        ["curl", "-sS", "--fail", "--max-time", "30", "-A", YAHOO_UA, url],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Yahoo fetch failed for {symbol}: {proc.stderr}")
    payload = json.loads(proc.stdout)
    chart = payload.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise RuntimeError(f"Yahoo error for {symbol}: {chart.get('error')}")
    result = chart["result"][0]
    timestamps = result.get("timestamp") or []
    quote_rows = result.get("indicators", {}).get("quote", [{}])[0]
    adjclose = (
        result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose")
        or quote_rows.get("close")
        or []
    )
    rows: list[list] = []
    for index, timestamp in enumerate(timestamps):
        close = adjclose[index] if index < len(adjclose) else None
        if close is None:
            continue
        rows.append(
            [
                datetime.fromtimestamp(timestamp, tz=timezone.utc).date(),
                quote_rows.get("open", [None])[index],
                quote_rows.get("high", [None])[index],
                quote_rows.get("low", [None])[index],
                close,
                quote_rows.get("volume", [None])[index],
            ]
        )
    if not rows:
        raise RuntimeError(f"No Yahoo data returned for {symbol}")
    df = pd.DataFrame(
        rows, columns=["date", "open", "high", "low", "close", "volume"]
    ).drop_duplicates("date")
    df["date"] = pd.to_datetime(df["date"])
    df.to_csv(cache, index=False)
    time.sleep(0.2)
    return df


def _clip_positions(series: pd.Series, max_leverage: float) -> pd.Series:
    return series.clip(-max_leverage, max_leverage).fillna(0.0)


def compute_positions(
    close: pd.Series,
    target_vol: float = 0.4,
    max_leverage: float = 1.0,
    trend_fast: int = 20,
    trend_slow: int = 100,
    mr_window: int = 20,
    vol_window: int = 20,
    periods_per_year: float = 365.0,
    efficiency_window: int = 20,
) -> dict[str, pd.Series]:
    """Positions formed at close t from data available through close t."""
    features = compute_teacher_features(
        close,
        target_vol=target_vol,
        max_leverage=max_leverage,
        trend_fast=trend_fast,
        trend_slow=trend_slow,
        mr_window=mr_window,
        vol_window=vol_window,
        efficiency_window=efficiency_window,
        periods_per_year=periods_per_year,
    )
    trend = features["trend_pos"]
    mean_reversion = features["mr_pos"]
    return {
        "buy_hold": pd.Series(1.0, index=close.index),
        "vol_target": features["vol_scale"],
        "trend": trend,
        "mean_reversion": mean_reversion,
        "combo": _clip_positions(0.5 * (trend + mean_reversion), max_leverage),
        "teacher": features["teacher"],
    }


def run_strategy(
    close: pd.Series,
    position: pd.Series,
    cost_bps: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (net daily returns, held positions, daily turnover)."""
    daily_ret = close.pct_change().fillna(0.0)
    # Position formed at close t-1 is held through day t.
    held = position.shift(1).fillna(0.0)
    previous_held = position.shift(2).fillna(0.0)
    turnover = (held - previous_held).abs()
    net = held * daily_ret - turnover * (cost_bps / 10_000.0)
    return net, held, turnover


def summarize(
    returns: pd.Series,
    held: pd.Series | None = None,
    turnover: pd.Series | None = None,
    periods_per_year: float = 365.0,
) -> dict[str, float]:
    r = returns.dropna()
    if r.empty:
        return {}
    equity = (1.0 + r).cumprod()
    years = len(r) / periods_per_year
    total = float(equity.iloc[-1] - 1.0)
    final = float(equity.iloc[-1])
    cagr = final ** (1.0 / years) - 1.0 if final > 0 and years > 0 else -1.0
    vol = float(r.std() * math.sqrt(periods_per_year))
    sharpe = (
        float(r.mean() / r.std() * math.sqrt(periods_per_year))
        if r.std() > 0
        else 0.0
    )
    downside = r.clip(upper=0.0)
    downside_dev = (
        math.sqrt(float((downside**2).mean())) * math.sqrt(periods_per_year)
    )
    sortino = (
        float(r.mean() * periods_per_year / downside_dev)
        if downside_dev > 0
        else 0.0
    )
    drawdown = equity / equity.cummax() - 1.0
    max_dd = float(drawdown.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    quantile5 = float(r.quantile(0.05))
    cvar5 = float(r[r <= quantile5].mean()) if len(r) else 0.0
    result = {
        "total_return": total,
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": float((r > 0).mean()),
        "profit_factor": gains / losses if losses > 0 else float("inf"),
        "cvar5_daily": cvar5,
    }
    if held is not None:
        result["avg_exposure"] = float(held.abs().mean())
    if turnover is not None and years > 0:
        result["turnover_per_year"] = float(turnover.sum() / years)
    return result


def print_summary(
    label: str,
    summary: dict[str, float],
    returns: pd.Series,
) -> None:
    print(f"\n{label} ({returns.index.min().date()} to {returns.index.max().date()})")
    print(
        f"  CAGR={summary['cagr'] * 100:6.2f}%  vol={summary['vol'] * 100:5.2f}%  "
        f"Sharpe={summary['sharpe']:5.2f}  Sortino={summary['sortino']:5.2f}  "
        f"maxDD={summary['max_drawdown'] * 100:6.2f}%  Calmar={summary['calmar']:5.2f}"
    )
    print(
        f"  total={summary['total_return'] * 100:8.2f}%  win={summary['win_rate'] * 100:5.1f}%  "
        f"PF={summary['profit_factor']:4.2f}  CVaR5(d)={summary['cvar5_daily'] * 100:5.2f}%  "
        f"exposure={summary.get('avg_exposure', 0):4.2f}  turnover/y={summary.get('turnover_per_year', 0):5.1f}"
    )
    yearly = returns.groupby(returns.index.year).apply(
        lambda x: (1.0 + x).prod() - 1.0
    )
    print(
        "  yearly: "
        + "  ".join(f"{year}={value * 100:+.1f}%" for year, value in yearly.items())
    )


def run(args: argparse.Namespace) -> None:
    systematic = args.strategy == "systematic"
    walk_forward = args.strategy == "walk-forward"
    breakout = args.strategy == "breakout"
    portfolio_strategy = systematic or walk_forward or breakout
    if args.target_vol is None:
        target_vol = (
            0.4
            if args.source == "binance"
            else (0.20 if breakout else (0.10 if portfolio_strategy else 0.2))
        )
    else:
        target_vol = args.target_vol
    if args.periods_per_year is None:
        if args.source == "binance":
            periods_per_year = 365.0
        elif args.source == "fred-monthly":
            periods_per_year = 12.0
        else:
            periods_per_year = 252.0
    else:
        periods_per_year = args.periods_per_year
    monthly = args.source == "fred-monthly"
    trend_fast = args.trend_fast or (3 if monthly else 20)
    trend_slow = args.trend_slow or (12 if monthly else 100)
    mr_window = args.mr_window or (6 if monthly else 20)
    if args.vol_window:
        vol_window = args.vol_window
    elif monthly:
        vol_window = 12 if portfolio_strategy else 6
    else:
        vol_window = 60 if portfolio_strategy else 20
    efficiency_window = args.efficiency_window or (6 if monthly else 20)
    cov_window = args.cov_window or (36 if monthly else 252)
    default_lookbacks = (
        "24"
        if breakout and monthly
        else ("252" if breakout else ("3,6,12" if monthly else "63,126,252"))
    )
    lookbacks = tuple(
        int(part.strip())
        for part in (args.lookbacks or default_lookbacks).split(",")
        if part.strip()
    )

    strategies: dict[str, dict[str, dict[str, pd.Series]]] = {}
    if args.source == "local":
        universe = load_local_universe(args.data_dir, args.symbols)
        symbols = list(universe)
        local_frames = universe
        fetch = None
    else:
        configured_symbols = args.symbols
        if not configured_symbols:
            if args.source == "fred":
                configured_symbols = FRED_DAILY_SYMBOLS
            elif args.source == "fred-monthly":
                configured_symbols = FRED_MONTHLY_SYMBOLS
            elif args.source == "fred-index":
                configured_symbols = FRED_INDICES_SYMBOLS
            elif args.source == "yahoo":
                configured_symbols = COMMODITY_SYMBOLS
            else:
                configured_symbols = CRYPTO_SYMBOLS
        symbols = [s.strip().upper() for s in configured_symbols.split(",") if s.strip()]
        fetch = fetch_yahoo_klines if args.source == "yahoo" else fetch_klines
        local_frames = {}

    closes: dict[str, pd.Series] = {}
    for symbol in symbols:
        if args.source == "fred":
            df = fetch_fred_series(
                FRED_DAILY[symbol],
                DATA_DIR / "fred",
                name=symbol,
                refresh=args.refresh,
            )
        elif args.source == "fred-monthly":
            df = fetch_fred_series(
                FRED_MONTHLY[symbol],
                DATA_DIR / "fred-monthly",
                name=symbol,
                refresh=args.refresh,
            )
        elif args.source == "fred-index":
            df = fetch_fred_series(
                FRED_INDICES[symbol],
                DATA_DIR / "fred-index",
                name=symbol,
                refresh=args.refresh,
            )
        elif fetch is not None:
            df = fetch(
                symbol, args.interval, args.fetch_start, args.end, args.refresh
            )
        else:
            df = local_frames[symbol]
        df = df.sort_values("date").set_index("date")
        closes[symbol] = df["close"].astype(float).dropna()

    if portfolio_strategy:
        close_df = pd.DataFrame(closes).sort_index().dropna()
        if breakout:
            positions = breakout_positions(
                close_df,
                lookbacks=lookbacks,
                target_vol=target_vol,
                vol_window=vol_window,
                cov_window=cov_window,
                max_gross=args.max_gross,
                periods_per_year=periods_per_year,
            )
            net, held, turnover = portfolio_backtest(
                close_df, positions, args.cost_bps
            )
            mask = pd.Series(True, index=net.index)
            if args.eval_start:
                mask &= net.index >= pd.Timestamp(args.eval_start)
            if args.eval_end:
                mask &= net.index <= pd.Timestamp(args.eval_end)
            net = net.loc[mask]
            held = held.loc[mask]
            turnover = turnover.loc[mask]
            summary = summarize(
                net,
                held.abs().sum(axis=1),
                turnover,
                periods_per_year=periods_per_year,
            )
            print(
                f"{args.source} breakout | symbols={','.join(symbols)} | "
                f"lookbacks={lookbacks} | cost={args.cost_bps:g}bps/side | "
                f"target_vol={target_vol:g} | max_gross={args.max_gross:g} | "
                f"ppy={periods_per_year:g}"
            )
            print_summary("long/flat breakout", summary, net)
            out = DATA_DIR / "breakout_summary.csv"
            pd.DataFrame(
                [{"strategy": "breakout", **summary}]
            ).to_csv(out, index=False)
            print(f"\nSaved summary to {out}")
            return
        if walk_forward:
            default_candidates = (
                "3,6,12;3,12;6,12;6,9,12;12"
                if monthly
                else "63,126,252;63,252;126,252;126,189,252;252"
            )
            candidate_spec = args.candidate_lookbacks or default_candidates
            candidates = [
                tuple(int(part.strip()) for part in block.split(",") if part.strip())
                for block in candidate_spec.split(";")
                if block.strip()
            ]
            min_train = args.wf_train or (60 if monthly else 756)
            step = args.wf_step or (12 if monthly else 252)
            net, picks = walk_forward_returns(
                close_df,
                candidates,
                target_vol=target_vol,
                vol_window=vol_window,
                cov_window=cov_window,
                max_gross=args.max_gross,
                periods_per_year=periods_per_year,
                cost_bps=args.cost_bps,
                min_train_periods=min_train,
                step_periods=step,
                long_only=args.long_only,
            )
            mask = pd.Series(True, index=net.index)
            if args.eval_start:
                mask &= net.index >= pd.Timestamp(args.eval_start)
            if args.eval_end:
                mask &= net.index <= pd.Timestamp(args.eval_end)
            net = net.loc[mask]
            summary = summarize(net, periods_per_year=periods_per_year)
            from collections import Counter

            counts = Counter(pick["lookbacks"] for pick in picks)
            print(
                f"{args.source} walk-forward risk-parity trend | "
                f"symbols={','.join(symbols)} | candidates={candidate_spec} | "
                f"cost={args.cost_bps:g}bps/side | target_vol={target_vol:g} | "
                f"max_gross={args.max_gross:g} | train={min_train} step={step}"
            )
            print(f"selections={len(picks)} picks={dict(counts)}")
            print_summary("walk-forward risk-parity trend", summary, net)
            out = DATA_DIR / "walk_forward_summary.csv"
            pd.DataFrame(
                [{"strategy": "walk_forward_risk_parity_trend", **summary}]
            ).to_csv(out, index=False)
            pd.DataFrame(
                [
                    {
                        "date": pick["date"].date(),
                        "lookbacks": ",".join(map(str, pick["lookbacks"])),
                        "train_sharpe": pick["train_sharpe"],
                    }
                    for pick in picks
                ]
            ).to_csv(DATA_DIR / "walk_forward_picks.csv", index=False)
            print(f"\nSaved summary to {out}")
            return
        positions = risk_parity_trend_positions(
            close_df,
            lookbacks=lookbacks,
            target_vol=target_vol,
            vol_window=vol_window,
            cov_window=cov_window,
            max_gross=args.max_gross,
            periods_per_year=periods_per_year,
            long_only=args.long_only,
        )
        net, held, turnover = portfolio_backtest(
            close_df, positions, args.cost_bps
        )
        mask = pd.Series(True, index=net.index)
        if args.eval_start:
            mask &= net.index >= pd.Timestamp(args.eval_start)
        if args.eval_end:
            mask &= net.index <= pd.Timestamp(args.eval_end)
        net = net.loc[mask]
        held = held.loc[mask]
        turnover = turnover.loc[mask]
        gross = held.abs().sum(axis=1)
        summary = summarize(net, gross, turnover, periods_per_year)
        print(
            f"{args.source} systematic risk-parity trend | "
            f"symbols={','.join(symbols)} | lookbacks={lookbacks} | "
            f"cost={args.cost_bps:g}bps/side | target_vol={target_vol:g} | "
            f"max_gross={args.max_gross:g} | ppy={periods_per_year:g}"
        )
        print_summary("systematic risk-parity trend", summary, net)
        out = DATA_DIR / "systematic_summary.csv"
        pd.DataFrame(
            [
                {
                    "strategy": "systematic_risk_parity_trend",
                    **summary,
                }
            ]
        ).to_csv(out, index=False)
        print(f"\nSaved summary to {out}")
        return

    for symbol, close in closes.items():
        positions = compute_positions(
            close,
            target_vol=target_vol,
            max_leverage=args.max_leverage,
            trend_fast=trend_fast,
            trend_slow=trend_slow,
            mr_window=mr_window,
            vol_window=vol_window,
            periods_per_year=periods_per_year,
            efficiency_window=efficiency_window,
        )
        for name, position in positions.items():
            net, held, turnover = run_strategy(close, position, args.cost_bps)
            slot = strategies.setdefault(
                name, {"returns": {}, "held": {}, "turnover": {}}
            )
            slot["returns"][symbol] = net
            slot["held"][symbol] = held
            slot["turnover"][symbol] = turnover

    print(
        f"{args.source} {args.interval} backtest | symbols={','.join(symbols)} | "
        f"cost={args.cost_bps:g}bps/side | target_vol={target_vol:g} | "
        f"max_leverage={args.max_leverage:g} | ppy={periods_per_year:g}"
    )

    portfolio_rows: list[dict] = []
    for name in (
        "buy_hold",
        "vol_target",
        "trend",
        "mean_reversion",
        "combo",
        "teacher",
    ):
        slot = strategies[name]
        ret_df = pd.DataFrame(slot["returns"]).sort_index()
        held_df = pd.DataFrame(slot["held"]).reindex(ret_df.index).fillna(0.0)
        turnover_df = (
            pd.DataFrame(slot["turnover"]).reindex(ret_df.index).fillna(0.0)
        )
        if args.eval_start:
            mask = ret_df.index >= pd.Timestamp(args.eval_start)
            ret_df = ret_df.loc[mask]
            held_df = held_df.loc[mask]
            turnover_df = turnover_df.loc[mask]
        if args.eval_end:
            mask = ret_df.index <= pd.Timestamp(args.eval_end)
            ret_df = ret_df.loc[mask]
            held_df = held_df.loc[mask]
            turnover_df = turnover_df.loc[mask]
        # Require all assets present each day, so the portfolio is comparable.
        ret_df = ret_df.dropna()
        held_df = held_df.loc[ret_df.index]
        turnover_df = turnover_df.loc[ret_df.index]
        portfolio_ret = ret_df.mean(axis=1)
        portfolio_held = held_df.mean(axis=1)
        portfolio_turnover = turnover_df.mean(axis=1)
        summary = summarize(
            portfolio_ret, portfolio_held, portfolio_turnover, periods_per_year
        )
        print_summary(f"{name} portfolio", summary, portfolio_ret)
        portfolio_rows.append({"strategy": name, **summary})

        # Per-asset summary for the same interval.
        for symbol in symbols:
            if symbol not in ret_df:
                continue
            asset_ret = ret_df[symbol]
            asset_summary = summarize(
                asset_ret,
                held_df[symbol],
                turnover_df[symbol],
                periods_per_year,
            )
            print(
                f"    {symbol:8s} CAGR={asset_summary['cagr'] * 100:7.2f}% "
                f"Sharpe={asset_summary['sharpe']:5.2f} "
                f"maxDD={asset_summary['max_drawdown'] * 100:7.2f}% "
                f"total={asset_summary['total_return'] * 100:8.2f}%"
            )

    out = DATA_DIR / "backtest_summary.csv"
    pd.DataFrame(portfolio_rows).to_csv(out, index=False)
    print(f"\nSaved portfolio summary to {out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=(
            "binance",
            "yahoo",
            "local",
            "fred",
            "fred-monthly",
            "fred-index",
        ),
        default="binance",
    )
    parser.add_argument(
        "--strategy",
        choices=("rules", "systematic", "walk-forward", "breakout"),
        default="rules",
    )
    parser.add_argument(
        "--candidate-lookbacks",
        default=None,
        help="semicolon-separated lookback sets, e.g. '3,6,12;3,12;12'",
    )
    parser.add_argument("--wf-train", type=int, default=None)
    parser.add_argument("--wf-step", type=int, default=None)
    parser.add_argument(
        "--lookbacks",
        default=None,
        help="comma-separated lookbacks for systematic trend ensemble "
        "(defaults: 3,6,12 monthly; 63,126,252 daily)",
    )
    parser.add_argument("--cov-window", type=int, default=None)
    parser.add_argument("--max-gross", type=float, default=2.0)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument(
        "--data-dir",
        default=str(DATA_DIR / "commodities"),
        help="directory of local <ticker>.csv files for --source local",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="comma-separated symbols; defaults to all local CSVs or source defaults",
    )
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--fetch-start", default="2000-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--eval-start", default="2019-01-01")
    parser.add_argument("--eval-end", default=None)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--target-vol", type=float, default=None)
    parser.add_argument("--max-leverage", type=float, default=1.0)
    parser.add_argument("--trend-fast", type=int, default=None)
    parser.add_argument("--trend-slow", type=int, default=None)
    parser.add_argument("--mr-window", type=int, default=None)
    parser.add_argument("--vol-window", type=int, default=None)
    parser.add_argument("--efficiency-window", type=int, default=None)
    parser.add_argument("--periods-per-year", type=float, default=None)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
