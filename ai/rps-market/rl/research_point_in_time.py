"""Measure survivorship bias: current S&P 500 vs point-in-time historical members.

Uses fja05680/sp500 historical components and monthly histories fetched into
data/market/stocks_pit. Coverage is incomplete for removed/delisted tickers;
we report coverage and a stress case that writes missing held returns to -100%.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_stock_robustness import momentum_weights

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/market/panel"
PIT_CACHE = ROOT / "data/market/stocks_pit"
COST_BPS = 25.0
START, END = "2018-08", "2026-12"


def load_components() -> tuple[pd.DatetimeIndex, list[set[str]], set[str]]:
    frame = pd.read_csv(PANEL / "sp500_historical_components.csv", parse_dates=["date"])
    frame["date"] = frame["date"].dt.normalize()
    frame = frame[frame["date"] >= "2017-01-01"]
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    dates = pd.DatetimeIndex(frame["date"])
    sets = [
        {part.strip().upper() for part in str(value).split(",") if part.strip()}
        for value in frame["tickers"]
    ]
    return dates, sets, sets[-1]


def load_pit_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    closes, opens = {}, {}
    for path in sorted(PIT_CACHE.glob("*_monthly.csv")):
        symbol = path.name.replace("_monthly.csv", "").upper()
        try:
            frame = load_ohlc_csv(path).set_index("date")
        except Exception:
            continue
        if len(frame) < 13:
            continue
        frame.index = frame.index.to_period("M")
        frame = frame[~frame.index.duplicated(keep="last")]
        closes[symbol] = frame["adj_close"]
        ratio = frame["adj_close"] / frame["close"].replace(0.0, np.nan)
        opens[symbol] = frame["open"] * ratio
    adj = pd.DataFrame(closes).sort_index()
    adj_open = pd.DataFrame(opens).reindex(adj.index)
    intervals_path = PANEL / "sp500_ticker_intervals.csv"
    if intervals_path.exists():
        intervals = pd.read_csv(
            intervals_path, parse_dates=["start_date", "end_date"]
        )
        for ticker, group in intervals.groupby("ticker"):
            symbol = str(ticker).upper()
            if symbol not in adj.columns or group["end_date"].isna().any():
                continue
            end_period = group["end_date"].max().to_period("M")
            # Ticker reuse after index removal: drop all prices after removal.
            adj.loc[adj.index > end_period, symbol] = np.nan
            adj_open.loc[adj_open.index > end_period, symbol] = np.nan
    return adj, adj_open


def membership_matrix(
    dates: pd.DatetimeIndex,
    sets: list[set[str]],
    index: pd.PeriodIndex,
    columns: pd.Index,
) -> pd.DataFrame:
    row_dates = dates.to_numpy(dtype="datetime64[ns]")
    mask = pd.DataFrame(False, index=index, columns=columns)
    columns_set = set(columns)
    for date in index:
        end_ts = date.to_timestamp(how="end").normalize().to_datetime64()
        row = int(np.searchsorted(row_dates, end_ts, side="right")) - 1
        if row < 0:
            continue
        members = sets[row] & columns_set
        if members:
            mask.loc[date, list(members)] = True
    return mask


def run_backtest(
    adj_open: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    fill_missing: float = 0.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    forward = adj_open.shift(-2) / adj_open.shift(-1) - 1.0
    valid = forward.notna().any(axis=1)
    filled = forward.fillna(fill_missing)
    gross = (weights * filled).sum(axis=1, min_count=1)
    turnover = weights.diff().fillna(weights).abs().sum(axis=1)
    net = (gross - turnover * COST_BPS / 10_000.0).where(valid)
    missing_exposure = (weights * forward.isna().astype(float)).sum(axis=1)
    return net, weights, turnover, missing_exposure


def summarize_run(
    net: pd.Series,
    weights: pd.DataFrame,
    turnover: pd.Series,
) -> tuple[dict, pd.Series]:
    start_period, end_period = pd.Period(START, "M"), pd.Period(END, "M")
    mask = (
        (net.index >= start_period)
        & (net.index <= end_period)
        & net.notna()
    )
    net = net.loc[mask]
    summary = summarize(
        net,
        weights.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return summary, net


def print_row(name: str, summary: dict) -> None:
    print(
        f"{name:38s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}%"
    )


def main() -> None:
    dates, sets, current = load_components()
    adj, adj_open = load_pit_panel()
    print(
        f"PIT panel fetched: {adj.shape[1]} tickers, "
        f"{adj.index.min()}..{adj.index.max()}"
    )
    mask_all = membership_matrix(dates, sets, adj.index, adj.columns)
    eval_mask = (adj.index >= pd.Period(START, "M")) & (
        adj.index <= pd.Period(END, "M")
    )
    row_dates = dates.to_numpy(dtype="datetime64[ns]")
    fetched = set(adj.columns)
    member_slots = 0
    covered_slots = 0
    for period in adj.index[eval_mask]:
        end_ts = period.to_timestamp(how="end").normalize().to_datetime64()
        row = int(np.searchsorted(row_dates, end_ts, side="right")) - 1
        if row < 0:
            continue
        members = sets[row]
        member_slots += len(members)
        present = sorted(members & fetched)
        if present:
            covered_slots += int(adj.loc[period, present].notna().sum())
    print(
        f"member-month coverage: {covered_slots}/{member_slots} "
        f"({covered_slots / member_slots * 100:.1f}%)"
    )

    survivor_cols = [c for c in adj.columns if c in current]
    print(f"survivor current S&P500 columns: {len(survivor_cols)}")
    results: dict[str, dict] = {}
    print(f"\nEvaluation {START}..{END}, 25 bps next-open:")
    for top_n in (20, 30):
        survivor_weights = momentum_weights(
            adj[survivor_cols], top_n=top_n
        )
        s_net, s_held, s_turn, _ = run_backtest(
            adj_open[survivor_cols], survivor_weights
        )
        s_summary, _ = summarize_run(s_net, s_held, s_turn)
        print_row(f"survivor current S&P500 top{top_n}", s_summary)
        results[f"survivor_top{top_n}"] = s_summary

        pit_weights = momentum_weights(
            adj, top_n=top_n, membership=mask_all
        )
        p_net, p_held, p_turn, p_missing = run_backtest(adj_open, pit_weights)
        p_summary, p_net = summarize_run(p_net, p_held, p_turn)
        print_row(f"point-in-time top{top_n} (missing=0)", p_summary)
        results[f"pit_top{top_n}_missing_zero"] = p_summary

        stress_net, s_held2, s_turn2, _ = run_backtest(
            adj_open, pit_weights, fill_missing=-1.0
        )
        stress_summary, _ = summarize_run(stress_net, s_held2, s_turn2)
        print_row(f"point-in-time top{top_n} (missing=-100%)", stress_summary)
        results[f"pit_top{top_n}_missing_minus100"] = stress_summary

        missing_mask = p_missing.reindex(p_net.index).fillna(0.0)
        held_missing_months = int((missing_mask > 1e-9).sum())
        print(
            f"  missing held-return exposure total={float(missing_mask.sum()):.3f} "
            f"months={held_missing_months}/{len(p_net)} "
            f"max={float(missing_mask.max()):.3f}"
        )

    report = json.loads((PANEL / "pit_fetch_report.json").read_text())
    payload = {
        "start": START,
        "end": END,
        "fetched_tickers": int(adj.shape[1]),
        "historical_unique_tickers": report["unique_tickers"],
        "removed_tickers_fetched_ok": report["removed_fetched_ok"],
        "removed_tickers_total": report["removed_tickers"],
        "member_month_coverage_pct": round(covered_slots / member_slots * 100.0, 2),
        "results": {
            name: {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in summary.items()
            }
            for name, summary in results.items()
        },
    }
    (PANEL / "point_in_time_results.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
