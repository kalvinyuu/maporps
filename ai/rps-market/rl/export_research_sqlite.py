"""Export a researchable SQLite database for the commodity breakout model.

Primary model: 24-month breakout, inverse-vol / risk-parity weights, 20% vol
target, max gross 2.0, monthly decisions, 25 bps/side, long/flat only.

Panels:
- etf: 17 commodity ETFs, StockAnalysis adjusted monthly OHLC, next-open fills
  (10Y dataset; 36m covariance warmup -> active from 2020-01).
- futures: 20 continuous CME futures, 20Y Yahoo daily resampled monthly,
  next-open fills (10Y active window is 2016-11..2026-10 after warmup).
- fred_spot: 17 FRED/IMF series, monthly close-to-close research proxy
  (1997-2026; 10Y window 2016-12..2026-11).

Run:
  python3 rl/export_research_sqlite.py
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import FRED_MONTHLY, summarize
from research_breakout_upgrade import (
    FUTURES,
    build_positions,
    load_futures_monthly,
)
from stage0_tradable import COMMODITY_ETFS, load_etf_universe
from systematic_strategy import breakout_signal
from train_market_ppo import ENERGY_SERIES, load_commodities

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "reports/commodity_breakout_10y.sqlite"
COST_BPS = 25.0
LOOKBACK = 24
TARGET_VOL = 0.20


def _month_date(period: pd.Period) -> str:
    return period.to_timestamp(how="start").strftime("%Y-%m-%d")


def _period_range(start: str, end: str) -> tuple[pd.Period, pd.Period]:
    return pd.Period(start, "M"), pd.Period(end, "M")


def portfolio_components(
    close: pd.DataFrame,
    open_: pd.DataFrame | None,
    positions: pd.DataFrame,
    fill_mode: str,
    cost_bps: float = COST_BPS,
) -> dict:
    """Return gross/net returns, turnover, cost, effective weights, asset returns."""
    if fill_mode == "next_open":
        if open_ is None:
            raise ValueError("next_open requires open prices")
        asset_returns = open_.shift(-2) / open_.shift(-1) - 1.0
        effective_weight = positions
        gross = (effective_weight * asset_returns).sum(axis=1, min_count=1)
        turnover = positions.diff().fillna(positions).abs().sum(axis=1)
        valid = asset_returns.notna().any(axis=1)
        net = (gross - turnover * cost_bps / 10_000.0).where(valid)
    elif fill_mode == "close":
        returns = close.pct_change(fill_method=None).fillna(0.0)
        held = positions.shift(1).fillna(0.0)
        previous = positions.shift(2).fillna(0.0)
        turnover = (held - previous).abs().sum(axis=1)
        gross = (held * returns).sum(axis=1)
        effective_weight = held
        asset_returns = returns
        net = gross - turnover * cost_bps / 10_000.0
        valid = pd.Series(True, index=close.index)
    else:
        raise ValueError(fill_mode)
    return {
        "gross": gross,
        "net": net,
        "turnover": turnover,
        "asset_returns": asset_returns,
        "effective_weight": effective_weight,
        "valid": valid,
        "cost": turnover * cost_bps / 10_000.0,
    }


def drawdown_episodes(equity: pd.Series) -> list[dict]:
    episodes: list[dict] = []
    peak_equity = float(equity.iloc[0])
    peak_date = equity.index[0]
    in_dd = False
    current: dict | None = None
    for date, value in equity.items():
        value = float(value)
        if value >= peak_equity - 1e-12:
            if in_dd and current is not None:
                current["recovery_date"] = _month_date(date)
                current["recovered"] = 1
                current["months_to_recovery"] = (
                    (date.year - pd.Period(current["peak_date"][:7], "M").year) * 12
                    + (date.month - pd.Period(current["peak_date"][:7], "M").month)
                ) - current["months_to_trough"]
                episodes.append(current)
                in_dd = False
                current = None
            peak_equity = value
            peak_date = date
        else:
            if not in_dd:
                in_dd = True
                current = {
                    "peak_date": _month_date(peak_date),
                    "trough_date": _month_date(date),
                    "recovery_date": None,
                    "peak_equity": peak_equity,
                    "trough_equity": value,
                    "max_drawdown": value / peak_equity - 1.0,
                    "months_to_trough": 0,
                    "months_to_recovery": None,
                    "recovered": 0,
                }
            elif current is not None and value < current["trough_equity"]:
                p = pd.Period(current["peak_date"][:7], "M")
                current["trough_date"] = _month_date(date)
                current["trough_equity"] = value
                current["max_drawdown"] = value / current["peak_equity"] - 1.0
                current["months_to_trough"] = (
                    (date.year - p.year) * 12 + (date.month - p.month)
                )
    if in_dd and current is not None:
        episodes.append(current)
    return episodes


def _summary_row(
    label: str,
    net: pd.Series,
    gross: pd.Series,
    exposure: pd.Series,
    turnover: pd.Series,
    cost: pd.Series,
    start: pd.Period,
    end: pd.Period,
) -> dict | None:
    net_s = net.loc[start:end].dropna()
    if len(net_s) == 0:
        return None
    turnover_s = turnover.reindex(net_s.index)
    exposure_s = exposure.reindex(net_s.index)
    summary = summarize(net_s, exposure_s, turnover_s, periods_per_year=12.0)
    years = len(net_s) / 12.0
    gross_s = gross.reindex(net_s.index).fillna(0.0)
    gross_cagr = (
        float(np.prod(1.0 + gross_s.to_numpy())) ** (1.0 / years) - 1.0
        if years > 0
        else 0.0
    )
    return {
        "window": label,
        "start_date": _month_date(net_s.index[0]),
        "end_date": _month_date(net_s.index[-1]),
        "months": len(net_s),
        "gross_cagr": gross_cagr,
        "cagr": summary["cagr"],
        "vol": summary["vol"],
        "sharpe": summary["sharpe"],
        "sortino": summary["sortino"],
        "max_drawdown": summary["max_drawdown"],
        "calmar": summary["calmar"],
        "win_rate": summary["win_rate"],
        "profit_factor": summary["profit_factor"],
        "cvar5": summary["cvar5_daily"],
        "avg_exposure": summary["avg_exposure"],
        "turnover_per_year": summary["turnover_per_year"],
        "total_cost": float(cost.reindex(net_s.index).sum()),
        "final_equity": float((1.0 + net_s).prod()),
        "gross_total_return": float((1.0 + gross_s).prod() - 1.0),
    }


def flatten_variants() -> list[tuple]:
    path = ROOT / "data/market/panel/breakout_upgrade_results.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    rows = []
    for variant, panels in data.items():
        for panel, windows in panels.items():
            if not isinstance(windows, dict):
                continue
            for window, summary in windows.items():
                if not isinstance(summary, dict) or "cagr" not in summary:
                    continue
                rows.append(
                    (
                        variant,
                        panel,
                        window,
                        summary.get("cagr"),
                        summary.get("vol"),
                        summary.get("sharpe"),
                        summary.get("max_drawdown"),
                        summary.get("cvar5_daily"),
                        summary.get("turnover_per_year"),
                    )
                )
    return rows


def main() -> None:
    # Load panels.
    etf_close, etf_open = load_etf_universe(COMMODITY_ETFS)
    etf_close.index = etf_close.index.to_period("M")
    etf_open.index = etf_open.index.to_period("M")
    fut_close, fut_open = load_futures_monthly("futures_daily_20y")
    fred_close = load_commodities()
    fred_close.index = fred_close.index.to_period("M")

    panel_specs = [
        {
            "id": "etf",
            "label": "Commodity ETF breakout (17 ETFs, next-open)",
            "source": "StockAnalysis.com free adjusted monthly OHLC (10Y cache)",
            "fill_mode": "next_open",
            "close": etf_close,
            "open": etf_open,
            "notes": (
                "10Y dataset 2016-12..2026-12; 36m covariance warmup means the "
                "book is cash until 2020-01. Next-open fills, 25 bps/side. "
                "Current ETF basket only: closed/merged commodity ETFs absent."
            ),
        },
        {
            "id": "futures",
            "label": "Commodity futures breakout (20 continuous CME futures, next-open)",
            "source": "Yahoo Finance continuous futures 20Y daily -> monthly OHLC",
            "fill_mode": "next_open",
            "close": fut_close,
            "open": fut_open,
            "notes": (
                "20Y data; 36m covariance warmup before active period. "
                "Trailing 10Y active window has no warmup drag. "
                "Continuous futures have roll gaps; no contract multipliers, "
                "exchange commissions, or margin/financing modeled."
            ),
        },
        {
            "id": "fred_spot",
            "label": "FRED/IMF commodity breakout (17 series, close-to-close)",
            "source": "FRED monthly / daily->monthly commodity prices",
            "fill_mode": "close",
            "close": fred_close,
            "open": None,
            "notes": (
                "Close-to-close research proxy, no next-open fills. "
                "Full history 1997-2026; trailing 10Y 2016-12..2026-11. "
                "Not directly tradable; useful for long-history stability."
            ),
        },
    ]

    # Map source symbols for display metadata.
    fred_symbols = {**FRED_MONTHLY, **ENERGY_SERIES}

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        DROP TABLE IF EXISTS monthly_asset_weights;
        DROP TABLE IF EXISTS monthly_portfolio;
        DROP TABLE IF EXISTS trades;
        DROP TABLE IF EXISTS performance;
        DROP TABLE IF EXISTS yearly_returns;
        DROP TABLE IF EXISTS drawdown_episodes;
        DROP TABLE IF EXISTS asset_summary;
        DROP TABLE IF EXISTS cost_sensitivity;
        DROP TABLE IF EXISTS variant_results;
        DROP TABLE IF EXISTS assets;
        DROP TABLE IF EXISTS panels;
        DROP TABLE IF EXISTS parameters;
        DROP TABLE IF EXISTS meta;

        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE parameters (
            parameter TEXT PRIMARY KEY, value REAL, note TEXT
        );
        CREATE TABLE panels (
            panel_id TEXT PRIMARY KEY,
            label TEXT,
            source TEXT,
            fill_mode TEXT,
            data_start TEXT,
            data_end TEXT,
            active_start TEXT,
            active_end TEXT,
            months INTEGER,
            n_assets INTEGER,
            notes TEXT
        );
        CREATE TABLE assets (
            panel_id TEXT,
            asset TEXT,
            source_symbol TEXT,
            first_date TEXT,
            last_date TEXT,
            months INTEGER,
            PRIMARY KEY (panel_id, asset)
        );
        CREATE TABLE monthly_portfolio (
            panel_id TEXT,
            date TEXT,
            gross_return REAL,
            turnover REAL,
            cost REAL,
            net_return REAL,
            equity REAL,
            peak REAL,
            drawdown REAL,
            gross_exposure REAL,
            positions_count INTEGER,
            active INTEGER,
            PRIMARY KEY (panel_id, date)
        );
        CREATE TABLE monthly_asset_weights (
            panel_id TEXT,
            date TEXT,
            asset TEXT,
            signal REAL,
            weight REAL,
            asset_return REAL,
            contribution REAL,
            price_close REAL,
            price_open REAL,
            PRIMARY KEY (panel_id, date, asset)
        );
        CREATE TABLE trades (
            trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
            panel_id TEXT,
            decision_date TEXT,
            asset TEXT,
            prev_weight REAL,
            target_weight REAL,
            delta REAL,
            cost_bps REAL,
            est_cost REAL
        );
        CREATE TABLE performance (
            panel_id TEXT,
            window TEXT,
            start_date TEXT,
            end_date TEXT,
            months INTEGER,
            gross_cagr REAL,
            cagr REAL,
            vol REAL,
            sharpe REAL,
            sortino REAL,
            max_drawdown REAL,
            calmar REAL,
            win_rate REAL,
            profit_factor REAL,
            cvar5 REAL,
            avg_exposure REAL,
            turnover_per_year REAL,
            total_cost REAL,
            final_equity REAL,
            gross_total_return REAL,
            PRIMARY KEY (panel_id, window)
        );
        CREATE TABLE yearly_returns (
            panel_id TEXT,
            year INTEGER,
            months INTEGER,
            net_return REAL,
            gross_return REAL,
            max_drawdown_in_year REAL,
            avg_exposure REAL,
            PRIMARY KEY (panel_id, year)
        );
        CREATE TABLE drawdown_episodes (
            panel_id TEXT,
            episode_id INTEGER,
            peak_date TEXT,
            trough_date TEXT,
            recovery_date TEXT,
            peak_equity REAL,
            trough_equity REAL,
            max_drawdown REAL,
            months_to_trough INTEGER,
            months_to_recovery INTEGER,
            recovered INTEGER,
            PRIMARY KEY (panel_id, episode_id)
        );
        CREATE TABLE asset_summary (
            panel_id TEXT,
            asset TEXT,
            active_months INTEGER,
            avg_weight_when_active REAL,
            max_weight REAL,
            total_contribution REAL,
            avg_monthly_contribution_when_active REAL,
            contribution_share REAL,
            first_active_date TEXT,
            last_active_date TEXT,
            PRIMARY KEY (panel_id, asset)
        );
        CREATE TABLE cost_sensitivity (
            panel_id TEXT,
            period TEXT,
            cost_bps REAL,
            cagr REAL,
            sharpe REAL,
            max_drawdown REAL,
            turnover_per_year REAL,
            final_equity REAL,
            PRIMARY KEY (panel_id, period, cost_bps)
        );
        CREATE TABLE variant_results (
            variant TEXT,
            panel TEXT,
            window TEXT,
            cagr REAL,
            vol REAL,
            sharpe REAL,
            max_drawdown REAL,
            cvar5 REAL,
            turnover_per_year REAL,
            PRIMARY KEY (variant, panel, window)
        );
        CREATE INDEX idx_weights_panel_date ON monthly_asset_weights(panel_id, date);
        CREATE INDEX idx_trades_panel_date ON trades(panel_id, decision_date);
        CREATE INDEX idx_yearly_panel_year ON yearly_returns(panel_id, year);
        """
    )

    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.executemany(
        "INSERT INTO meta(key, value) VALUES (?, ?)",
        [
            ("schema_version", "1"),
            ("generated_at", generated),
            ("model", "commodity_breakout_24m"),
            ("model_formula", "24m breakout long/flat, inverse-vol risk parity, 20% vol target, max gross 2.0, monthly"),
            ("cost_bps_per_side", str(COST_BPS)),
            ("primary_panel", "futures (trailing 10Y active) + etf (10Y dataset with warmup)"),
            (
                "disclaimer",
                "Research and paper only. Not investment advice. Futures are continuous/back-adjusted proxies with roll gaps; no contract multiplier/commission/margin modeling. ETF basket is current tickers only (residual survivorship).",
            ),
            (
                "date_semantics",
                "monthly dates are Month starts. For next_open panels, date is signal month and realized return spans open t+1 -> open t+2; monthly_asset_weights.weight is the target weight at signal t. For fred_spot close mode, weight is the held weight earning close-to-close return at date t.",
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO parameters(parameter, value, note) VALUES (?, ?, ?)",
        [
            ("lookback_months", LOOKBACK, "prior rolling high"),
            ("target_vol", TARGET_VOL, "ex-ante portfolio vol target"),
            ("vol_window", 12, "monthly realized vol window"),
            ("cov_window", 36, "monthly covariance window"),
            ("max_gross", 2.0, "max gross exposure"),
            ("cost_bps", COST_BPS, "per side, turnover cost"),
            ("rebalance", 1, "monthly"),
            ("long_only", 1, "long/flat breakout"),
        ],
    )

    for spec in panel_specs:
        panel_id = spec["id"]
        close = spec["close"]
        open_ = spec["open"]
        fill_mode = spec["fill_mode"]
        positions = build_positions(close, mode="baseline", lookback=LOOKBACK)
        comp = portfolio_components(close, open_, positions, fill_mode, COST_BPS)
        net = comp["net"]
        gross = comp["gross"]
        turnover = comp["turnover"]
        cost = comp["cost"]
        effective = comp["effective_weight"]
        asset_returns = comp["asset_returns"]
        valid = comp["valid"]
        valid_dates = net.index[valid & net.notna()]

        net_valid = net.loc[valid_dates]
        gross_valid = gross.loc[valid_dates]
        turnover_valid = turnover.loc[valid_dates]
        cost_valid = cost.loc[valid_dates]
        exposure = effective.loc[valid_dates].abs().sum(axis=1)
        equity = (1.0 + net_valid).cumprod()
        peak = equity.cummax()
        drawdown = equity / peak - 1.0
        active_dates = valid_dates[exposure.to_numpy() > 1e-9]

        # Asset display names and source symbols.
        asset_names: list[str] = []
        source_symbols: dict[str, str] = {}
        if panel_id == "futures":
            for col in close.columns:
                asset = col.replace("_F", "")
                asset_names.append(asset)
                source_symbols[asset] = col.replace("_F", "=F")
        else:
            asset_names = list(close.columns)
            for col in asset_names:
                source_symbols[col] = col if panel_id == "etf" else fred_symbols.get(col, col)
        col_map = dict(zip(asset_names, close.columns))

        conn.execute(
            "INSERT INTO panels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                panel_id,
                spec["label"],
                spec["source"],
                fill_mode,
                _month_date(close.index.min()),
                _month_date(close.index.max()),
                _month_date(active_dates[0]) if len(active_dates) else None,
                _month_date(active_dates[-1]) if len(active_dates) else None,
                len(valid_dates),
                len(asset_names),
                spec["notes"],
            ),
        )

        # Assets table.
        asset_rows = []
        for asset in asset_names:
            series = close[col_map[asset]].dropna()
            asset_rows.append(
                (
                    panel_id,
                    asset,
                    source_symbols[asset],
                    _month_date(series.index.min()),
                    _month_date(series.index.max()),
                    len(series),
                )
            )
        conn.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)", asset_rows)

        # Monthly portfolio.
        portfolio_rows = []
        for date in valid_dates:
            portfolio_rows.append(
                (
                    panel_id,
                    _month_date(date),
                    float(gross_valid.loc[date]),
                    float(turnover_valid.loc[date]),
                    float(cost_valid.loc[date]),
                    float(net_valid.loc[date]),
                    float(equity.loc[date]),
                    float(peak.loc[date]),
                    float(drawdown.loc[date]),
                    float(exposure.loc[date]),
                    int((effective.loc[date].abs() > 1e-9).sum()),
                    int(exposure.loc[date] > 1e-9),
                )
            )
        conn.executemany(
            "INSERT INTO monthly_portfolio VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            portfolio_rows,
        )

        # Monthly asset weights / returns / contributions.
        signal_df = breakout_signal(close, (LOOKBACK,))
        weighted_rows = []
        for date in valid_dates:
            for asset in asset_names:
                col = col_map[asset]
                weight = float(effective.loc[date, col])
                asset_ret = asset_returns.loc[date, col]
                asset_ret = float(asset_ret) if pd.notna(asset_ret) else None
                weighted_rows.append(
                    (
                        panel_id,
                        _month_date(date),
                        asset,
                        float(signal_df.loc[date, col]) if pd.notna(signal_df.loc[date, col]) else 0.0,
                        weight,
                        asset_ret,
                        weight * asset_ret if asset_ret is not None else None,
                        float(close.loc[date, col]) if pd.notna(close.loc[date, col]) else None,
                        float(open_.loc[date, col])
                        if open_ is not None and pd.notna(open_.loc[date, col])
                        else None,
                    )
                )
        conn.executemany(
            "INSERT INTO monthly_asset_weights VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            weighted_rows,
        )

        # Trades: target weight changes at decision month.
        prev = positions.shift(1).fillna(0.0)
        trade_rows = []
        for date in positions.index:
            for asset, col in col_map.items():
                delta = float(positions.loc[date, col] - prev.loc[date, col])
                if abs(delta) > 1e-9:
                    trade_rows.append(
                        (
                            panel_id,
                            _month_date(date),
                            asset,
                            float(prev.loc[date, col]),
                            float(positions.loc[date, col]),
                            delta,
                            COST_BPS,
                            abs(delta) * COST_BPS / 10_000.0,
                        )
                    )
        conn.executemany(
            "INSERT INTO trades(panel_id, decision_date, asset, prev_weight, target_weight, delta, cost_bps, est_cost) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            trade_rows,
        )

        # Performance windows.
        first_date = valid_dates.min()
        last_date = valid_dates.max()
        windows: list[tuple[str, pd.Period, pd.Period]] = [
            ("full_dataset", first_date, last_date),
        ]
        if len(active_dates):
            windows.append(("active_all", active_dates.min(), last_date))
        trailing_start = max(first_date, last_date - 119)
        windows.append(("trailing_10y", trailing_start, last_date))
        for name, start, end in (
            ("2020_2023", "2020-01", "2023-12"),
            ("2024_2026", "2024-01", "2026-12"),
        ):
            s, e = _period_range(start, end)
            s, e = max(first_date, s), min(last_date, e)
            if s <= e:
                windows.append((name, s, e))
        seen: set[str] = set()
        for label, start, end in windows:
            key = f"{label}:{start}:{end}"
            if key in seen:
                continue
            seen.add(key)
            row = _summary_row(
                label, net, gross, exposure, turnover, cost, start, end
            )
            if row is None:
                continue
            conn.execute(
                "INSERT INTO performance VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    panel_id,
                    row["window"],
                    row["start_date"],
                    row["end_date"],
                    row["months"],
                    row["gross_cagr"],
                    row["cagr"],
                    row["vol"],
                    row["sharpe"],
                    row["sortino"],
                    row["max_drawdown"],
                    row["calmar"],
                    row["win_rate"],
                    row["profit_factor"],
                    row["cvar5"],
                    row["avg_exposure"],
                    row["turnover_per_year"],
                    row["total_cost"],
                    row["final_equity"],
                    row["gross_total_return"],
                ),
            )

        # Yearly returns.
        yearly_rows = []
        for year, net_y in net_valid.groupby(net_valid.index.year):
            gross_y = gross_valid.loc[net_y.index]
            eq_y = (1.0 + net_y).cumprod()
            dd_y = float((eq_y / eq_y.cummax() - 1.0).min())
            yearly_rows.append(
                (
                    panel_id,
                    int(year),
                    len(net_y),
                    float((1.0 + net_y).prod() - 1.0),
                    float((1.0 + gross_y).prod() - 1.0),
                    dd_y,
                    float(exposure.loc[net_y.index].mean()),
                )
            )
        conn.executemany(
            "INSERT INTO yearly_returns VALUES (?, ?, ?, ?, ?, ?, ?)", yearly_rows
        )

        # Drawdown episodes.
        episodes = drawdown_episodes(equity)
        episode_rows = []
        for episode_id, ep in enumerate(episodes, 1):
            episode_rows.append(
                (
                    panel_id,
                    episode_id,
                    ep["peak_date"],
                    ep["trough_date"],
                    ep["recovery_date"],
                    ep["peak_equity"],
                    ep["trough_equity"],
                    ep["max_drawdown"],
                    ep["months_to_trough"],
                    ep["months_to_recovery"],
                    ep["recovered"],
                )
            )
        conn.executemany(
            "INSERT INTO drawdown_episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            episode_rows,
        )

        # Asset summary.
        contrib_df = effective.loc[valid_dates] * asset_returns.loc[valid_dates]
        contrib_total = float(np.nansum(contrib_df.to_numpy()))
        asset_summary_rows = []
        for asset in asset_names:
            col = col_map[asset]
            weights_a = effective.loc[valid_dates, col]
            active_mask = weights_a.abs() > 1e-9
            contrib_a = contrib_df[col].fillna(0.0)
            total_c = float(contrib_a.sum())
            active_months = int(active_mask.sum())
            asset_summary_rows.append(
                (
                    panel_id,
                    asset,
                    active_months,
                    float(weights_a[active_mask].mean()) if active_months else 0.0,
                    float(weights_a.max()) if len(weights_a) else 0.0,
                    total_c,
                    float(contrib_a[active_mask].mean()) if active_months else 0.0,
                    total_c / contrib_total if abs(contrib_total) > 1e-12 else 0.0,
                    _month_date(valid_dates[active_mask].min())
                    if active_months
                    else None,
                    _month_date(valid_dates[active_mask].max())
                    if active_months
                    else None,
                )
            )
        conn.executemany(
            "INSERT INTO asset_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            asset_summary_rows,
        )

        # Cost sensitivity on trailing 10Y window.
        for scenario_cost in (0.0, 10.0, 25.0, 50.0, 100.0, 150.0):
            comp_c = portfolio_components(
                close, open_, positions, fill_mode, scenario_cost
            )
            net_c = comp_c["net"]
            row = _summary_row(
                "trailing_10y",
                net_c,
                comp_c["gross"],
                exposure,
                comp_c["turnover"],
                comp_c["cost"],
                trailing_start,
                last_date,
            )
            if row:
                conn.execute(
                    "INSERT INTO cost_sensitivity VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        panel_id,
                        "trailing_10y",
                        scenario_cost,
                        row["cagr"],
                        row["sharpe"],
                        row["max_drawdown"],
                        row["turnover_per_year"],
                        row["final_equity"],
                    ),
                )

    conn.executemany(
        "INSERT INTO variant_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        flatten_variants(),
    )
    conn.commit()
    conn.close()

    # Console summary + companion markdown.
    conn = sqlite3.connect(DB_PATH)
    print(f"Saved {DB_PATH} ({DB_PATH.stat().st_size / 1024:.1f} KB)")
    print("\nPanels:")
    for row in conn.execute(
        "SELECT panel_id, data_start, data_end, active_start, active_end, months, n_assets FROM panels"
    ):
        print(" ", row)
    print("\nPerformance (selected):")
    for row in conn.execute(
        """
        SELECT panel_id, window, start_date, end_date, months, ROUND(cagr*100,2),
               ROUND(sharpe,2), ROUND(max_drawdown*100,1), ROUND(turnover_per_year,1)
        FROM performance
        WHERE window IN ('trailing_10y','active_all','2024_2026')
        ORDER BY panel_id, window
        """
    ):
        print(" ", row)
    print("\nRow counts:")
    for table in (
        "monthly_portfolio",
        "monthly_asset_weights",
        "trades",
        "performance",
        "yearly_returns",
        "drawdown_episodes",
        "asset_summary",
        "cost_sensitivity",
        "variant_results",
    ):
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count}")
    conn.close()

    # Companion README-style markdown.
    md = [
        "# Commodity breakout 10-year research SQLite",
        "",
        f"Database: `reports/commodity_breakout_10y.sqlite` (generated {generated}).",
        "",
        "Model: 24m long/flat breakout, inverse-vol / risk-parity, 20% vol target, max gross 2.0, monthly, 25 bps/side.",
        "",
        "## Panels",
        "- `futures`: 20 continuous CME futures, 20Y Yahoo daily resampled monthly, next-open fills. Trailing 10Y active window `2016-11..2026-10` has no warmup drag. Roll gaps and no contract-multiplier/commission/margin modeling.",
        "- `etf`: 17 commodity ETFs, 10Y StockAnalysis adjusted monthly OHLC, next-open fills. 10Y dataset `2016-12..2026-12`; 36m covariance warmup means book is cash through 2019; active from `2020-01`.",
        "- `fred_spot`: 17 FRED/IMF series, monthly close-to-close research proxy, 1997-2026. Trailing 10Y `2016-12..2026-11`.",
        "",
        "## Research tables",
        "- `monthly_portfolio`: realized gross/net return, cost, turnover, equity, peak, drawdown, exposure, positions.",
        "- `monthly_asset_weights`: per-asset signal, weight, realized asset return, contribution, prices.",
        "- `trades`: target weight changes with prev/target/delta and estimated cost.",
        "- `performance`: CAGR/Sharpe/Sortino/DD/Calmar/win/profit factor/CVaR/turnover/cost per panel & window.",
        "- `yearly_returns`: annual net/gross returns, within-year DD, exposure.",
        "- `drawdown_episodes`: peak/trough/recovery dates and depths.",
        "- `asset_summary`: contribution and weight stats per commodity.",
        "- `cost_sensitivity`: 0/10/25/50/100/150 bps on trailing 10Y.",
        "- `variant_results`: lower-turnover/hysteresis/weight variants from `research_breakout_upgrade.py`.",
        "- `panels`, `assets`, `parameters`, `meta`: provenance and definitions.",
        "",
        "## Example queries",
        "```sql",
        "-- 10Y headline metrics",
        "SELECT panel_id, window, start_date, end_date, months,",
        "       ROUND(cagr*100,2) AS cagr_pct, ROUND(vol*100,2) AS vol_pct,",
        "       ROUND(sharpe,2) AS sharpe, ROUND(max_drawdown*100,1) AS maxdd_pct,",
        "       ROUND(turnover_per_year,1) AS turnover_per_year",
        "FROM performance WHERE window IN ('trailing_10y','active_all')",
        "ORDER BY panel_id, window;",
        "",
        "-- Annual returns for the futures 10Y window",
        "SELECT year, ROUND(net_return*100,2) AS net_pct, ROUND(gross_return*100,2) AS gross_pct,",
        "       ROUND(max_drawdown_in_year*100,1) AS dd_pct",
        "FROM yearly_returns WHERE panel_id = 'futures' AND year >= 2016 ORDER BY year;",
        "",
        "-- Top commodity contributors in futures",
        "SELECT asset, active_months, ROUND(avg_weight_when_active,3) AS avg_weight,",
        "       ROUND(total_contribution,4) AS contribution,",
        "       ROUND(contribution_share*100,1) AS share_pct",
        "FROM asset_summary WHERE panel_id = 'futures'",
        "ORDER BY total_contribution DESC;",
        "",
        "-- 10 largest drawdowns (futures)",
        "SELECT peak_date, trough_date, recovery_date, ROUND(max_drawdown*100,1) AS dd_pct,",
        "       months_to_trough, months_to_recovery",
        "FROM drawdown_episodes WHERE panel_id = 'futures'",
        "ORDER BY max_drawdown LIMIT 10;",
        "",
        "-- Cost sensitivity",
        "SELECT panel_id, cost_bps, ROUND(cagr*100,2) AS cagr_pct, ROUND(sharpe,2) AS sharpe",
        "FROM cost_sensitivity WHERE period = 'trailing_10y'",
        "ORDER BY panel_id, cost_bps;",
        "",
        "-- Trades for one month",
        "SELECT decision_date, asset, prev_weight, target_weight, ROUND(delta,3) AS delta",
        "FROM trades WHERE panel_id = 'futures' AND decision_date = '2024-01-01'",
        "ORDER BY ABS(delta) DESC;",
        "```",
        "",
        "> Research and paper only. Continuous futures have roll gaps; ETF basket is current names only; figures are not investment advice.",
        "",
    ]
    (ROOT / "reports/commodity_breakout_10y.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
