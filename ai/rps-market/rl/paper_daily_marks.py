"""Daily NAV marks, benchmark comparison and ledger cost reconciliation.

Monthly ledgers store fills; this script marks them daily using StockAnalysis
adjusted daily bars (cached), compares each book with SPY from its fill open,
and verifies fill arithmetic (equity, realized return, turnover, cost).

Run daily (or after a monthly fill):
  python3 rl/paper_daily_marks.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from backtest_market import DATA_DIR
from market_data import fetch_stockanalysis_history
from stage0_tradable import COMMODITY_ETFS

PAPER_DIR = DATA_DIR / "paper"
MARKS_CSV = PAPER_DIR / "daily_marks.csv"
SUMMARY_JSON = PAPER_DIR / "daily_marks.json"
BENCHMARK = "SPY"


def load_active_ledgers() -> dict[str, tuple[Path, dict]]:
    ledgers: dict[str, tuple[Path, dict]] = {}
    for path in sorted(PAPER_DIR.glob("*.json")):
        if path.name in {"daily_marks.json", "reconciliation.json"}:
            continue
        if path.name.startswith("ledger_trend_"):
            continue
        data = json.loads(path.read_text())
        if not {"strategy", "equity", "fills", "positions"}.issubset(data):
            continue
        ledgers[path.stem] = (path, data)
    return ledgers


def reconcile_ledger(ledger: dict) -> list[str]:
    errors: list[str] = []
    equity = 1.0
    previous_positions: dict[str, float] = {}
    for index, fill in enumerate(ledger.get("fills", [])):
        targets = fill.get("targets", {})
        expected_turnover = sum(
            abs(float(targets.get(s, 0.0)) - float(previous_positions.get(s, 0.0)))
            for s in set(targets) | set(previous_positions)
        )
        turnover = float(fill.get("turnover", 0.0))
        if abs(turnover - expected_turnover) > 1e-5:
            errors.append(
                f"fill {index}: turnover {turnover:.8f} != {expected_turnover:.8f}"
            )
        cost_bps = float(fill.get("cost_bps", 0.0))
        expected_equity = (
            equity
            * (1.0 + float(fill.get("realized_return", 0.0)))
            * (1.0 - turnover * cost_bps / 10_000.0)
        )
        recorded = float(fill.get("equity_after_cost", equity))
        if abs(recorded - expected_equity) > 1e-7:
            errors.append(
                f"fill {index}: equity {recorded:.8f} != {expected_equity:.8f}"
            )
        equity = recorded
        previous_positions = {k: float(v) for k, v in targets.items() if abs(float(v)) > 1e-12}
    if ledger.get("fills"):
        last = ledger["fills"][-1]
        if abs(float(ledger.get("equity", 1.0)) - float(last.get("equity_after_cost", 0.0))) > 1e-7:
            errors.append("ledger equity does not match last fill equity_after_cost")
        if ledger.get("positions", {}) != last.get("targets", {}):
            errors.append("ledger positions do not match last fill targets")
    return errors


def mark_daily(
    ledger: dict,
    frames: dict[str, pd.DataFrame],
    benchmark: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    columns = ["date", "nav", "benchmark_nav", "positions"]
    if not ledger.get("last_fill_open"):
        return pd.DataFrame(columns=columns)
    entry_start = pd.Timestamp(ledger["last_fill_open"])
    benchmark = benchmark.sort_index()
    bench_dates = benchmark.index[benchmark.index >= entry_start]
    if len(bench_dates) == 0:
        return pd.DataFrame(columns=columns)
    entry_date = bench_dates[0]
    positions = {
        symbol: float(weight)
        for symbol, weight in ledger.get("positions", {}).items()
        if abs(float(weight)) > 1e-12
    }
    if positions:
        missing = [s for s in positions if s not in frames or frames[s].empty]
        if missing:
            raise RuntimeError(f"Missing daily history for positions: {missing}")
        close = pd.DataFrame(
            {s: frames[s]["adj_close"] for s in positions}
        ).sort_index()
        open_ = pd.DataFrame({s: frames[s]["open"] for s in positions}).sort_index()
        dates = close.index[(close.index >= entry_date) & (close.index <= as_of)]
        entry_opens = {}
        for symbol in positions:
            series = open_[symbol].loc[open_[symbol].index >= entry_start]
            if series.empty or not pd.notna(series.iloc[0]):
                raise RuntimeError(f"No daily fill open for {symbol}")
            entry_opens[symbol] = float(series.iloc[0])
        weighted = pd.Series(0.0, index=dates)
        for symbol, weight in positions.items():
            weighted += weight * (close.loc[dates, symbol] / entry_opens[symbol] - 1.0)
        nav = float(ledger.get("equity", 1.0)) * (1.0 + weighted)
    else:
        dates = bench_dates[bench_dates <= as_of]
        nav = pd.Series(float(ledger.get("equity", 1.0)), index=dates)
    if len(dates) == 0:
        return pd.DataFrame(columns=columns)
    bench_entry_opens = benchmark["open"].loc[
        benchmark.index >= entry_start
    ]
    bench_entry_open = float(bench_entry_opens.iloc[0])
    benchmark_nav = benchmark["adj_close"].loc[dates] / bench_entry_open
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "nav": nav.round(8).to_numpy(),
            "benchmark_nav": benchmark_nav.round(8).to_numpy(),
            "positions": len(positions),
        }
    )


def load_daily_history(
    symbol: str, cache_dir: Path, kind: str
) -> pd.DataFrame:
    try:
        return fetch_stockanalysis_history(
            symbol,
            period="Daily",
            range_="5Y",
            cache_dir=cache_dir,
            refresh=True,
            kind=kind,
        )
    except Exception:
        return fetch_stockanalysis_history(
            symbol,
            period="Daily",
            range_="5Y",
            cache_dir=cache_dir,
            refresh=False,
            kind=kind,
        )


def run(args: argparse.Namespace) -> None:
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    ledgers = load_active_ledgers()
    benchmark = load_daily_history(
        BENCHMARK, DATA_DIR / "etf", "e"
    ).set_index("date")
    new_frames = []
    summary: dict[str, dict] = {}
    all_errors: dict[str, list[str]] = {}
    for name, (_, ledger) in ledgers.items():
        errors = reconcile_ledger(ledger)
        if errors:
            all_errors[name] = errors
        strategy = ledger.get("strategy")
        blend_strategy = isinstance(strategy, str) and (
            strategy.startswith("pit_") and strategy.endswith("_blend")
        )
        if strategy == "breakout":
            cache_dir_base, kind_base = DATA_DIR / "etf", "e"
        else:
            cache_dir_base, kind_base = DATA_DIR / "stocks", "s"
        frames: dict[str, pd.DataFrame] = {}
        for symbol in ledger.get("positions", {}):
            if blend_strategy:
                cache_dir, kind = (
                    (DATA_DIR / "etf", "e")
                    if symbol in COMMODITY_ETFS
                    else (DATA_DIR / "stocks", "s")
                )
            else:
                cache_dir, kind = cache_dir_base, kind_base
            frame = load_daily_history(symbol, cache_dir, kind)
            frames[symbol] = frame.assign(
                date=pd.to_datetime(frame["date"])
            ).set_index("date")
        marks = mark_daily(ledger, frames, benchmark, as_of)
        if not marks.empty:
            marks.insert(1, "ledger", name)
            marks.insert(2, "strategy", strategy)
            new_frames.append(marks)
            latest = marks.iloc[-1]
            start_nav = float(marks["nav"].iloc[0])
            # Use ledger equity before mark, so return is from fill open.
            return_since_start = float(latest["nav"]) / float(ledger.get("equity", 1.0)) - 1.0
            bench_return = float(latest["benchmark_nav"]) - 1.0
            summary[name] = {
                "as_of": str(latest["date"]),
                "strategy": strategy,
                "nav": float(latest["nav"]),
                "return_since_start": round(return_since_start, 8),
                "benchmark": BENCHMARK,
                "benchmark_return_since_start": round(bench_return, 8),
                "excess_return": round(return_since_start - bench_return, 8),
                "positions": int(latest["positions"]),
                "first_mark_nav": start_nav,
                "cost_charged_bps": round(
                    sum(
                        float(fill.get("turnover", 0.0))
                        * float(fill.get("cost_bps", 0.0))
                        for fill in ledger.get("fills", [])
                    ),
                    4,
                ),
            }
        else:
            summary[name] = {
                "as_of": None,
                "strategy": strategy,
                "nav": float(ledger.get("equity", 1.0)),
                "return_since_start": 0.0,
                "positions": len(ledger.get("positions", {})),
                "note": "no fill yet",
            }
        summary[name]["reconciliation_errors"] = errors
        print(
            f"{name:42s} nav={summary[name]['nav']:.4f} "
            f"pos={summary[name]['positions']:2d} "
            f"recon={'OK' if not errors else 'FAIL'}"
            + (
                f" ret={summary[name]['return_since_start'] * 100:+.2f}% "
                f"SPY={summary[name]['benchmark_return_since_start'] * 100:+.2f}% "
                f"excess={summary[name]['excess_return'] * 100:+.2f}%"
                if summary[name].get("as_of")
                else ""
            )
        )
        if errors:
            for error in errors:
                print(f"  ! {error}")
    if new_frames:
        marks = pd.concat(new_frames, ignore_index=True)
        if MARKS_CSV.exists():
            existing = pd.read_csv(MARKS_CSV)
            existing = existing[~existing["ledger"].isin(marks["ledger"].unique())]
            marks = pd.concat([existing, marks], ignore_index=True)
        marks = marks.sort_values(["ledger", "date"])
        marks.to_csv(MARKS_CSV, index=False)
    SUMMARY_JSON.write_text(json.dumps({
        "updated": str(as_of.date()),
        "ledgers": summary,
    }, indent=2))
    if all_errors:
        raise SystemExit(1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
