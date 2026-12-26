"""Static / meta stock-commodity blends on point-in-time S&P 500 stocks.

Recomputes the old static 50/50, inverse-vol, commodity-only, stock-top12-only
and meta-allocator benchmarks with a PIT stock sleeve instead of the
survivor-biased expanded-50 stock sleeve.

Clean PIT stock history is limited by the 10Y free data cache + 12m warmup:
2018-01..2026-10 (~8.8y), not a literal 10y. Results report full clean window
and 2024-2026 test window.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_point_in_time import (
    load_components,
    load_pit_panel,
    membership_matrix,
    run_backtest,
)
from research_stock_robustness import momentum_weights
from systematic_strategy import breakout_positions, portfolio_backtest
from train_meta_allocator import (
    build_sleeves as build_old_sleeves,
    fit_policy,
    policy_weights,
    sleeve_returns,
    state_features,
    static_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def to_period(series: pd.Series) -> pd.Series:
    out = series.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = out.index.to_period("M")
    return out.dropna()


def commodity_sleeve() -> pd.Series:
    from market_data import load_local_universe

    universe = load_local_universe("data/market/fred-monthly")
    fred = pd.DataFrame(
        {k: v.set_index("date")["close"] for k, v in universe.items()}
    ).sort_index().dropna()
    positions = breakout_positions(
        fred,
        lookbacks=(24,),
        target_vol=0.20,
        vol_window=12,
        cov_window=36,
        max_gross=2.0,
        periods_per_year=12.0,
    )
    net, _, _ = portfolio_backtest(fred, positions, 10.0)
    return to_period(net)


def pit_stock_sleeve() -> pd.Series:
    dates, sets, _ = load_components()
    adj, opn = load_pit_panel()
    members = membership_matrix(dates, sets, adj.index, adj.columns)
    weights = momentum_weights(adj, top_n=12, membership=members)
    net, _, _, _ = run_backtest(opn, weights, fill_missing=0.0)
    return to_period(net)


def metrics(series: pd.Series, start: pd.Period, end: pd.Period) -> dict:
    s = series.loc[(series.index >= start) & (series.index <= end)].dropna()
    summary = summarize(s, periods_per_year=12.0)
    summary["months"] = len(s)
    summary["years"] = len(s) / 12.0
    summary["avg_annual_return"] = (
        float((1.0 + s).groupby(s.index.year).prod().sub(1.0).mean())
        if len(s)
        else 0.0
    )
    return summary


def run_static_weights(sleeves: pd.DataFrame, weights: pd.DataFrame, cost_bps=10.0) -> pd.Series:
    return sleeve_returns(weights, sleeves, cost_bps)


def main() -> None:
    commodity = commodity_sleeve()
    stock = pit_stock_sleeve()
    common = commodity.index.intersection(stock.index)
    start_clean = pd.Period("2018-01", "M")
    common = common[common >= start_clean]
    sleeves = pd.DataFrame(
        {"commodity": commodity.loc[common], "stock": stock.loc[common]}
    )
    print(
        f"clean PIT sleeve overlap={len(common)} months "
        f"{common.min()}..{common.max()} ({len(common)/12:.2f}y)"
    )
    start = common.min()
    end = common.max()
    test_start = pd.Period("2024-01", "M")

    weights_5050 = pd.DataFrame(
        {"stock": 0.5, "commodity": 0.5, "cash": 0.0}, index=sleeves.index
    )
    w_inv = static_weights(sleeves, "inverse-vol")
    returns = {
        "static 50/50 PIT stock+commodity": run_static_weights(sleeves, weights_5050),
        "static inverse-vol PIT": run_static_weights(sleeves, w_inv),
        "commodity breakout only": sleeves["commodity"],
        "stock top12 PIT only": sleeves["stock"],
    }

    # PIT meta allocator (with/without cash), same protocol as old trainer.
    features = state_features(sleeves)
    feature_dates = features.dropna().index
    feature_dates = feature_dates[feature_dates >= pd.Period("2018-09", "M")]
    features = features.loc[feature_dates]
    r = sleeves.loc[feature_dates]
    train_mask = (feature_dates >= pd.Period("2018-09", "M")) & (
        feature_dates <= pd.Period("2021-12", "M")
    )
    val_mask = (feature_dates >= pd.Period("2022-01", "M")) & (
        feature_dates <= pd.Period("2023-12", "M")
    )
    for no_cash, label in ((False, "meta PIT with cash"), (True, "meta PIT no cash")):
        columns = ["stock", "commodity"] if no_cash else ["stock", "commodity", "cash"]
        best = None
        for l2 in (0.01, 0.1, 1.0):
            model, mean, std, val_sharpe, best_epoch = fit_policy(
                features,
                sleeves,
                train_mask,
                val_mask,
                l2=l2,
                epochs=200,
                lr=0.02,
                cost_bps=10.0,
                seed=0,
                n_assets=len(columns),
            )
            print(
                f"{label} l2={l2:g} valSharpe={val_sharpe:.3f} "
                f"epoch={best_epoch}"
            )
            if best is None or val_sharpe > best[0]:
                best = (val_sharpe, l2, model, mean, std)
        _, l2, model, mean, std = best
        weights = policy_weights(model, features, mean, std, columns)
        returns[label] = sleeve_returns(weights, sleeves, 10.0)

    results: dict[str, dict] = {}
    print("\nFULL CLEAN PIT WINDOW", start, "..", end, f"({len(common)} months)")
    for label, series in returns.items():
        s = metrics(series, start, end)
        results[label] = {"full": s}
        print(
            f"{label:34s} CAGR={s['cagr']*100:6.2f}% vol={s['vol']*100:5.2f}% "
            f"Sharpe={s['sharpe']:5.2f} DD={s['max_drawdown']*100:6.1f}% "
            f"avgYr={s['avg_annual_return']*100:5.2f}% months={s['months']}"
        )
    print("\n2024-2026 TEST")
    for label, series in returns.items():
        s = metrics(series, test_start, end)
        results[label]["test_2024_2026"] = s
        print(
            f"{label:34s} CAGR={s['cagr']*100:6.2f}% vol={s['vol']*100:5.2f}% "
            f"Sharpe={s['sharpe']:5.2f} DD={s['max_drawdown']*100:6.1f}%"
        )

    # Original survivor-50 test benchmark, recomputed for direct comparison.
    old_sleeves = build_old_sleeves()
    old_5050 = pd.DataFrame(
        {"stock": 0.5, "commodity": 0.5, "cash": 0.0}, index=old_sleeves.index
    )
    old_net = sleeve_returns(old_5050, old_sleeves, 10.0)
    old_start, old_end = pd.Period("2024-01", "M"), old_sleeves.index.max()
    old_test = summarize(old_net.loc[(old_net.index >= old_start) & (old_net.index <= old_end)], periods_per_year=12.0)
    results["old survivor expanded50 static 50/50 test"] = old_test
    print("\nOLD SURVIVOR STATIC 50/50 2024-26")
    print(
        f"old survivor 50/50                 CAGR={old_test['cagr']*100:6.2f}% "
        f"vol={old_test['vol']*100:5.2f}% Sharpe={old_test['sharpe']:5.2f} "
        f"DD={old_test['max_drawdown']*100:6.1f}%"
    )
    out = ROOT / "data/market/panel/meta_allocator_pit_results.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
