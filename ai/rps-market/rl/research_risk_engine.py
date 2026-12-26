"""Apply the risk engine guardrails to the MAPPO allocator and teacher weights.

Walk-forward monthly: raw weights at t use history through t-1; the risk engine
checks liquidity/concentration, 10% crypto cap, drawdown/circuit breaker,
ex-ante vol target, historical CVaR cap and max gross before applying t returns.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from mappo_allocator_env import SLEEVES, AllocatorFeatures
from research_multi_asset_trend import (
    evaluate_series,
    inverse_vol_weights,
    sleeve_returns,
)
from risk_engine import RiskDecision, RiskLimits, apply_risk_limits, explain_trade

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0


def liquidity_capacities(sleeves: pd.DataFrame) -> dict[str, float]:
    commodity_adv = 0.0
    for path in sorted((ROOT / "data/market/etf").glob("*_monthly.csv")):
        symbol = path.name.replace("_monthly.csv", "")
        if symbol not in {
            "DBC", "GSG", "GLD", "SLV", "USO", "BNO", "UNG", "DBA",
            "CORN", "WEAT", "CANE", "PPLT", "PALL", "DBB", "DBO", "DBE", "DBP",
        }:
            continue
        frame = load_ohlc_csv(path)
        tail = frame.tail(3)
        monthly_dollar = float((tail["close"] * tail["volume"]).median())
        commodity_adv += monthly_dollar / 21.0
    stock_adv = 0.0
    tickers = json.loads(
        (ROOT / "data/market/panel/us300_tickers.json").read_text()
    )
    for ticker in tickers:
        path = ROOT / "data/market/stocks" / f"{ticker}_monthly.csv"
        if not path.exists():
            continue
        frame = load_ohlc_csv(path)
        tail = frame.tail(3)
        stock_adv += float((tail["close"] * tail["volume"]).median()) / 21.0
    crypto_adv = 0.0
    for symbol in ("BTCUSDT", "ETHUSDT"):
        frame = pd.read_csv(ROOT / f"data/market/{symbol}_1d.csv").tail(30)
        crypto_adv += float((frame["close"] * frame["volume"]).mean())
    return {
        "commodity": max(commodity_adv, 1.0),
        "stocks": max(stock_adv, 1.0),
        "crypto": max(crypto_adv, 1.0),
    }


def build_teacher(sleeves: pd.DataFrame) -> pd.DataFrame:
    teacher = inverse_vol_weights(sleeves, target_vol=0.15, max_gross=1.0)
    alt = inverse_vol_weights(
        sleeves[["stocks", "crypto"]], target_vol=0.15, max_gross=1.0
    )
    for date in sleeves.index:
        if teacher.loc[date].isna().any():
            if date in alt.index and alt.loc[date].notna().all():
                teacher.loc[date, "commodity"] = 0.0
                teacher.loc[date, ["stocks", "crypto"]] = alt.loc[date]
    teacher = teacher.dropna()
    # Teacher is evaluated raw (uncapped) here; risk engine adds the 10% cap.
    return teacher


def sleeve_context(history: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    context: dict[str, dict[str, float | None]] = {}
    for sleeve in SLEEVES:
        series = history[sleeve].to_numpy(dtype=float)
        if len(series) == 0:
            context[sleeve] = {}
            continue
        last12 = series[-12:]
        prev12 = series[-13:-1] if len(series) >= 13 else last12
        ret12 = float(np.prod(1.0 + last12) - 1.0)
        vol12 = float(np.std(last12, ddof=1) * np.sqrt(12.0)) if len(last12) > 1 else 0.0
        prev_vol = float(np.std(prev12, ddof=1) * np.sqrt(12.0)) if len(prev12) > 1 else vol12
        eq = np.cumprod(1.0 + last12)
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
        dd12 = float(eq[-1] / peak[-1] - 1.0)
        context[sleeve] = {
            "ret_12": ret12,
            "vol_12": vol12,
            "prev_vol_12": prev_vol,
            "drawdown_12": dd12,
        }
    return context


def run_overlay(
    sleeves: pd.DataFrame,
    raw_weights: pd.DataFrame,
    *,
    limits: RiskLimits,
    liquidity: dict[str, float],
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict]:
    features = AllocatorFeatures(sleeves)
    dates = [d for d in raw_weights.index if d in sleeves.index]
    managed_net = pd.Series(index=dates, dtype=float)
    raw_net = pd.Series(index=dates, dtype=float)
    managed_turnover = pd.Series(index=dates, dtype=float)
    raw_turnover_series = pd.Series(index=dates, dtype=float)
    decisions: list[pd.Series] = []
    intervention_rows = []
    trade_log: list[dict] = []
    prev = pd.Series(0.0, index=SLEEVES)
    equity, peak = 1.0, 1.0
    raw_prev = pd.Series(0.0, index=SLEEVES)
    for date in dates:
        pos = sleeves.index.get_loc(date)
        history = sleeves.iloc[:pos]
        raw = raw_weights.loc[date, SLEEVES].astype(float)
        drawdown = equity / peak - 1.0
        decision: RiskDecision = apply_risk_limits(
            raw,
            history,
            prev,
            drawdown,
            limits,
            liquidity,
        )
        ctx = sleeve_context(history)
        regime = features.regime(pos)["regime"]
        reasons = explain_trade(prev, decision, ctx, regime)
        if reasons and not reasons[0].startswith("No allocation change"):
            trade_log.append({"date": str(date), "reasons": reasons})
        intervention_rows.append(
            {
                "date": str(date),
                "interventions": [item["guardrail"] for item in decision.interventions],
                "predicted_vol": decision.predicted_vol,
                "historical_cvar": decision.historical_cvar,
                "gross": decision.gross,
            }
        )
        final = decision.weights
        decisions.append(final.rename(date))
        # Managed portfolio return for date (weights chosen at t earn sleeve t return).
        sleeve_ret = sleeves.loc[date, SLEEVES]
        turnover = float((final - prev).abs().sum())
        managed_turnover.loc[date] = turnover
        managed_net.loc[date] = float((final * sleeve_ret).sum()) - turnover * COST_BPS / 10_000.0
        raw_turnover = float((raw - raw_prev).abs().sum())
        raw_turnover_series.loc[date] = raw_turnover
        raw_net.loc[date] = float((raw * sleeve_ret).sum()) - raw_turnover * COST_BPS / 10_000.0
        equity *= 1.0 + float(managed_net.loc[date])
        peak = max(peak, equity)
        prev = final
        raw_prev = raw
    managed_weights = pd.DataFrame(decisions)
    intervention_counts: dict[str, int] = {}
    for row in intervention_rows:
        for name in row["interventions"]:
            intervention_counts[name] = intervention_counts.get(name, 0) + 1
    latest = {
        "date": str(dates[-1]),
        "raw_weights": {
            s: float(raw_weights.loc[dates[-1], s]) for s in SLEEVES
        },
        "final_weights": {
            s: float(managed_weights.loc[dates[-1], s]) for s in SLEEVES
        },
        "gross": round(float(managed_weights.loc[dates[-1]].sum()), 4),
        "reasons": reasons,
        "interventions": intervention_rows[-1]["interventions"],
        "recent_reasons": trade_log[-5:],
    }
    info = {
        "intervention_counts": intervention_counts,
        "latest": latest,
        "recent_reasons": trade_log[-5:],
        "latest_risk_row": intervention_rows[-1],
        "weights": managed_weights,
        "raw_weights": raw_weights,
    }
    return managed_net, raw_net, managed_turnover, raw_turnover_series, info


def main() -> None:
    sleeves_all, _ = sleeve_returns("pit")
    sleeves = sleeves_all[SLEEVES]
    liquidity = liquidity_capacities(sleeves)
    limits = RiskLimits(crypto_cap=0.10, target_vol=0.15, max_drawdown_budget=0.20, cvar_limit=0.08)

    raw_path = ROOT / "data/market/panel/mappo_allocator_weights.csv"
    raw_mappo = pd.read_csv(raw_path)
    raw_mappo["date"] = pd.PeriodIndex(raw_mappo["date"], freq="M")
    raw_mappo = raw_mappo.set_index("date")[SLEEVES].astype(float)
    teacher = build_teacher(sleeves)

    results = {}
    for label, raw in (("mappo", raw_mappo), ("teacher", teacher)):
        managed_net, raw_net, managed_turn, raw_turn, info = run_overlay(
            sleeves, raw, limits=limits, liquidity=liquidity
        )
        first = str(raw.index.min())
        last = str(raw.index.max())
        for period_name, start, end in (
            ("full", first, last),
            ("test", "2024-01", last),
        ):
            raw_summary, _ = evaluate_series(
                raw_net, start=start, end=end, turnover=raw_turn
            )
            man_summary, _ = evaluate_series(
                managed_net, start=start, end=end, turnover=managed_turn
            )
            results[f"{label}_{period_name}"] = {
                "raw": raw_summary,
                "managed": man_summary,
                "interventions": info["intervention_counts"],
            }
            print(f"\n{label} {period_name} ({start}..{end}):")
            for tag, summary in (("raw", raw_summary), ("risk-managed", man_summary)):
                print(
                    f"  {tag:13s} CAGR={summary['cagr'] * 100:6.2f}% "
                    f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
                    f"maxDD={summary['max_drawdown'] * 100:6.1f}% "
                    f"CVaR5={summary['cvar5_daily'] * 100:5.2f}% "
                    f"turn={summary.get('turnover_per_year', 0.0):4.1f}/y"
                )
        if label == "mappo":
            latest = info["latest"]
            print("\nLatest risk decision (mappo):")
            print(json.dumps(latest, indent=2))
            results["mappo_latest"] = latest
            results["mappo_recent_reasons"] = info["recent_reasons"]
            results["mappo_liquidity"] = {
                s: round(v / 1e6, 1) for s, v in liquidity.items()
            }
            # Save managed/raw weight history for dashboard.
            hist = raw.copy()
            hist.columns = [f"raw_{c}" for c in hist.columns]
            for s in SLEEVES:
                hist[f"final_{s}"] = info["weights"][s]
            hist.to_csv(ROOT / "data/market/panel/risk_engine_weights.csv")

    payload = {
        "limits": {
            "target_vol": limits.target_vol,
            "max_drawdown_budget": limits.max_drawdown_budget,
            "cvar_limit": limits.cvar_limit,
            "max_sleeve_weight": limits.max_sleeve_weight,
            "crypto_cap": limits.crypto_cap,
            "max_gross": limits.max_gross,
            "max_participation": limits.max_participation,
            "capital_usd": limits.capital_usd,
        },
        "liquidity_capacity_usd": {s: round(v, 0) for s, v in liquidity.items()},
        "results": results,
    }
    out = ROOT / "data/market/panel/risk_engine_results.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
