"""Stress-test US300 stock momentum: weighting, regime, sectors, cadence, costs.

All tests use the existing no-lookahead next-open engine and monthly data:
US 300 long-history S&P 500 names, 2018-08..2026-12, 25 bps/side unless noted.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_wider_market import load_monthly_panel
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0


def load_universe():
    tickers = json.loads(
        (ROOT / "data/market/panel/us300_tickers.json").read_text()
    )
    cache = ROOT / "data/market/stocks"
    adj, adjusted_open, _ = load_monthly_panel(
        {t: cache / f"{t}_monthly.csv" for t in tickers}
    )
    sectors_csv = pd.read_csv(ROOT / "data/market/panel/sp500.csv")
    sector_map = dict(
        zip(
            sectors_csv["Symbol"].astype(str).str.upper(),
            sectors_csv["GICS Sector"].astype(str),
        )
    )
    return adj, adjusted_open, sector_map


def momentum_weights(
    adj: pd.DataFrame,
    top_n: int,
    *,
    inverse_vol: bool = False,
    sector_map: dict[str, str] | None = None,
    max_per_sector: int | None = None,
    regime: pd.Series | None = None,
    quarterly: bool = False,
    lookback: int = 12,
    membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    momentum = adj / adj.shift(lookback) - 1.0
    returns = adj.pct_change(fill_method=None)
    vol = returns.rolling(12).std()
    weights = pd.DataFrame(0.0, index=adj.index, columns=adj.columns)
    last_weights = pd.Series(0.0, index=adj.columns)
    for index, date in enumerate(adj.index):
        if quarterly and index > 0 and index % 3 != 0:
            weights.loc[date] = last_weights
            continue
        if regime is not None and not bool(regime.get(date, False)):
            last_weights = pd.Series(0.0, index=adj.columns)
            weights.loc[date] = last_weights
            continue
        scores = momentum.loc[date].dropna().sort_values(ascending=False)
        if membership is not None:
            eligible = (
                membership.loc[date]
                .reindex(scores.index)
                .fillna(False)
                .astype(bool)
            )
            scores = scores[eligible]
        chosen: list[str] = []
        sector_counts: dict[str, int] = {}
        for symbol in scores.index:
            if max_per_sector is not None and sector_map is not None:
                sector = sector_map.get(symbol, "Unknown")
                if sector_counts.get(sector, 0) >= max_per_sector:
                    continue
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            chosen.append(symbol)
            if len(chosen) >= top_n or len(chosen) >= len(scores):
                break
        chosen_series = pd.Series(0.0, index=adj.columns)
        if chosen:
            if inverse_vol:
                chosen_vol = vol.loc[date, chosen].replace(0.0, np.nan)
                inverse = (1.0 / chosen_vol).fillna(0.0)
                if inverse.sum() > 0:
                    chosen_series.loc[chosen] = inverse / inverse.sum()
                else:
                    chosen_series.loc[chosen] = 1.0 / len(chosen)
            else:
                chosen_series.loc[chosen] = 1.0 / len(chosen)
        last_weights = chosen_series
        weights.loc[date] = last_weights
    return weights


def evaluate(
    adj: pd.DataFrame,
    adjusted_open: pd.DataFrame,
    weights: pd.DataFrame,
    start: str,
    end: str,
    cost_bps: float = COST_BPS,
) -> tuple[dict, pd.Series]:
    net, held, turnover = portfolio_backtest_next_open(
        adjusted_open, weights, cost_bps
    )
    start_period, end_period = pd.Period(start, "M"), pd.Period(end, "M")
    mask = (
        (net.index >= start_period)
        & (net.index <= end_period)
        & net.notna()
    )
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return summary, net


def bootstrap_ci(
    net: pd.Series, *, n_boot: int = 1000, block: int = 3, seed: int = 7
) -> dict[str, tuple[float, float]]:
    values = net.dropna().to_numpy()
    n = len(values)
    if n < 6:
        return {}
    rng = np.random.default_rng(seed)
    cagrs, sharpes = [], []
    for _ in range(n_boot):
        if block <= 1:
            sample = rng.choice(values, size=n, replace=True)
        else:
            pieces = []
            while len(pieces) < n:
                start = int(rng.integers(0, n))
                pieces.extend(values[(start + np.arange(block)) % n])
            sample = np.asarray(pieces[:n])
        growth = float(np.prod(1.0 + sample))
        cagrs.append(growth ** (12.0 / n) - 1.0 if growth > 0 else -1.0)
        std = float(sample.std())
        sharpes.append(float(sample.mean() / std * np.sqrt(12.0)) if std > 0 else 0.0)
    return {
        "cagr": tuple(np.quantile(cagrs, [0.05, 0.95])),  # type: ignore[return-value]
        "sharpe": tuple(np.quantile(sharpes, [0.05, 0.95])),  # type: ignore[return-value]
    }


def print_row(
    name: str,
    summary: dict,
    *,
    net: pd.Series | None = None,
    show_ci: bool = False,
) -> None:
    line = (
        f"{name:34s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
        f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
        f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
    )
    if show_ci and net is not None:
        ci = bootstrap_ci(net)
        if ci:
            line += (
                f"  CAGR90=[{ci['cagr'][0] * 100:5.1f},{ci['cagr'][1] * 100:5.1f}]"
                f" Sh90=[{ci['sharpe'][0]:4.2f},{ci['sharpe'][1]:4.2f}]"
            )
    print(line)


def main() -> None:
    adj, adjusted_open, sector_map = load_universe()
    start, end = "2018-08", str(adj.index[-1])
    print(f"US300 robustness {adj.shape[1]} names {adj.index.min()}..{adj.index.max()}")

    spy = load_ohlc_csv(ROOT / "data/market/etf/SPY_monthly.csv").set_index("date")
    spy.index = spy.index.to_period("M")
    spy = spy[~spy.index.duplicated(keep="last")]["adj_close"]
    spy = spy.reindex(adj.index).ffill()
    regime = (spy / spy.shift(12) - 1.0) > 0.0
    print(
        f"SPY 12m regime active {float(regime.mean()) * 100:.1f}% of months "
        f"({int(regime.sum())}/{len(regime)})"
    )

    configs: list[tuple[str, dict]] = []
    for n in (12, 20, 30):
        configs.append((f"top{n} EW", {"top_n": n}))
    for n in (20, 30):
        configs.append((f"top{n} inverse-vol", {"top_n": n, "inverse_vol": True}))
    for n in (20, 30):
        configs.append(
            (f"top{n} regime filter", {"top_n": n, "regime": regime})
        )
        configs.append(
            (f"top{n} sector cap3", {"top_n": n, "sector_map": sector_map, "max_per_sector": 3})
        )
    configs.append(("top20 quarterly", {"top_n": 20, "quarterly": True}))
    configs.append(("top30 quarterly", {"top_n": 30, "quarterly": True}))

    nets: dict[str, pd.Series] = {}
    print("\nMain grid (25 bps/side):")
    for name, kwargs in configs:
        weights = momentum_weights(adj, **kwargs)
        summary, net = evaluate(adj, adjusted_open, weights, start, end)
        nets[name] = net
        show = name in {
            "top12 EW", "top20 EW", "top30 EW",
            "top20 inverse-vol", "top20 regime filter",
            "top20 sector cap3", "top20 quarterly",
        }
        print_row(name, summary, net=net, show_ci=show)

    print("\nCost sensitivity:")
    for name in ("top12 EW", "top20 EW", "top30 EW", "top20 inverse-vol", "top20 regime filter"):
        kwargs = dict(configs)[name]
        weights = momentum_weights(adj, **kwargs)
        parts = []
        for cost in (25.0, 50.0, 100.0):
            summary, _ = evaluate(adj, adjusted_open, weights, start, end, cost)
            parts.append(f"{int(cost)}bps CAGR={summary['cagr'] * 100:.2f}%/Sh={summary['sharpe']:.2f}")
        print(f"  {name:26s} " + " | ".join(parts))

    print("\n2024-2026 slice:")
    for name, kwargs in configs:
        weights = momentum_weights(adj, **kwargs)
        summary, _ = evaluate(
            adj, adjusted_open, weights, "2024-01", end
        )
        print_row(name, summary)

    out = ROOT / "data/market/panel/stock_robustness.json"
    out.write_text(
        json.dumps(
            {
                name: {
                    "cagr": round(summary["cagr"], 6),
                    "vol": round(summary["vol"], 6),
                    "sharpe": round(summary["sharpe"], 6),
                    "max_drawdown": round(summary["max_drawdown"], 6),
                    "cvar5": round(summary["cvar5_daily"], 6),
                }
                for name, kwargs in configs
                for summary, _ in [
                    evaluate(
                        adj,
                        adjusted_open,
                        momentum_weights(adj, **kwargs),
                        start,
                        end,
                    )
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
