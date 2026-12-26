"""Point-in-time fundamental stock picking from SEC XBRL accounts/reports.

Builds value / growth / cyclical sleeves from as-filed annual fundamentals
(EPS, revenue, net income, equity, assets, liabilities, operating cash flow,
capex) merged by filing date, then tests static sleeves and trend/mean-reversion
switching among them. Monthly next-open fills, 25 bps/side.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import print_summary, summarize
from market_data import load_ohlc_csv
from sec_fundamentals import _annual_entries, annual_fundamentals, company_facts
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
SEC_DIR = ROOT / "data" / "market" / "sec" / "companyfacts"
STOCK_DIR = ROOT / "data" / "market" / "stocks"
ETF_DIR = ROOT / "data" / "market" / "etf"
COST_BPS = 25.0
START = "2018-08-01"
END = "2026-12-31"

MANUAL_SECTOR = {
    "AEM": "Materials", "CCJ": "Energy", "FNV": "Materials", "GOLD": "Materials",
    "KGC": "Materials", "MOS": "Materials", "NEM": "Materials", "PAAS": "Materials",
    "RGLD": "Materials", "SCCO": "Materials", "WPM": "Materials",
}
CYCLICAL = {"Energy", "Materials", "Industrials", "Financials", "Consumer Discretionary"}

CONCEPTS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
        "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "ocf": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForCapitalImprovements",
    ),
}
INSTANT_CONCEPTS = {
    "assets": ("Assets",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "liabilities": ("Liabilities",),
}


def flow_series(ticker: str, concepts: tuple[str, ...]) -> pd.DataFrame:
    facts = company_facts(ticker)
    records = []
    for priority, concept in enumerate(concepts):
        for entry in _annual_entries(facts, (concept,)):
            entry = dict(entry)
            entry["priority"] = priority
            records.append(entry)
    if not records:
        return pd.DataFrame(columns=["end", "val", "filed"])
    df = pd.DataFrame(records).sort_values(["end", "priority", "filed"])
    df = df.groupby("end", as_index=False).first()
    return df[["end", "val", "filed"]]


def instant_series(ticker: str, concepts: tuple[str, ...]) -> pd.DataFrame:
    facts = company_facts(ticker)
    gaap = facts.get("facts", {}).get("us-gaap", {})
    records = []
    for priority, concept in enumerate(concepts):
        item = gaap.get(concept)
        if not item:
            continue
        for unit, entries in item.get("units", {}).items():
            if not unit.startswith("USD"):
                continue
            for entry in entries:
                form = str(entry.get("form", ""))
                if not form.startswith("10-K"):
                    continue
                if "end" not in entry or "val" not in entry:
                    continue
                records.append({
                    "end": pd.Timestamp(entry["end"]),
                    "val": float(entry["val"]),
                    "filed": pd.Timestamp(entry["filed"]),
                    "priority": priority,
                })
    if not records:
        return pd.DataFrame(columns=["end", "val", "filed"])
    df = pd.DataFrame(records).sort_values(["end", "priority", "filed"])
    df = df.groupby("end", as_index=False).first()
    return df[["end", "val", "filed"]]


def build_ticker_fundamentals(ticker: str) -> pd.DataFrame | None:
    try:
        eps = annual_fundamentals(ticker)
    except Exception:
        return None
    eps["end"] = pd.to_datetime(eps["end"])
    eps["available"] = pd.to_datetime(eps["available"])
    base = eps[["end", "available", "eps", "adj_eps", "shares", "split_factor_after"]].copy()
    avail_dates = [base.set_index("end")["available"]]
    for name, concepts in CONCEPTS.items():
        s = flow_series(ticker, concepts)
        if s.empty:
            continue
        s["end"] = pd.to_datetime(s["end"])
        s["filed"] = pd.to_datetime(s["filed"])
        s = s.rename(columns={"val": name, "filed": f"{name}_filed"})
        base = base.merge(s, on="end", how="left")
        avail_dates.append(s.set_index("end")[f"{name}_filed"])
    for name, concepts in INSTANT_CONCEPTS.items():
        s = instant_series(ticker, concepts)
        if s.empty:
            continue
        s["end"] = pd.to_datetime(s["end"])
        s["filed"] = pd.to_datetime(s["filed"])
        s = s.rename(columns={"val": name, "filed": f"{name}_filed"})
        base = base.merge(s, on="end", how="left")
        avail_dates.append(s.set_index("end")[f"{name}_filed"])
    for c in (*CONCEPTS.keys(), *INSTANT_CONCEPTS.keys()):
        if c not in base.columns:
            base[c] = np.nan
    # Available when the latest used field was filed (filed -> next day for safety).
    avail = pd.concat([
        base["available"].reset_index(drop=True),
        *[s.reindex(base["end"]).reset_index(drop=True) for s in avail_dates[1:]],
    ], axis=1).max(axis=1)
    base["available"] = pd.to_datetime(avail) + pd.Timedelta(days=1)
    base = base.sort_values("end").reset_index(drop=True)

    shares_adj = base["shares"] * base["split_factor_after"]
    base["bvps"] = base["equity"] / shares_adj
    base["revenue_ps"] = base["revenue"] / shares_adj
    base["fcf_ps"] = (base["ocf"] - base["capex"]) / shares_adj
    base["ocf_ps"] = base["ocf"] / shares_adj
    base["roe"] = base["net_income"] / base["equity"]
    base["net_margin"] = base["net_income"] / base["revenue"]
    base["debt_ratio"] = base["liabilities"] / base["assets"]
    base["ocf_to_ni"] = base["ocf"] / base["net_income"]

    # Year-over-year growth on consecutive fiscal ends (use previous row).
    base["rev_growth"] = base["revenue"] / base["revenue"].shift(1) - 1.0
    prev_eps = base["adj_eps"].shift(1)
    base["eps_growth"] = np.where(
        (base["adj_eps"] > 0) & (prev_eps > 0),
        base["adj_eps"] / prev_eps - 1.0,
        np.nan,
    )
    return base.sort_values("available")


def load_monthly_prices(symbol: str, folder: Path) -> pd.DataFrame:
    path = folder / f"{symbol}_monthly.csv"
    df = load_ohlc_csv(path).set_index("date")
    df.index = pd.to_datetime(df.index)
    # Monthly cache dates are first trading days already.
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["adj_open"] = df["open"] * df["adj_close"] / df["close"]
    return df


def build_panel():
    tickers = sorted(p.stem for p in SEC_DIR.glob("*.json"))
    prices = {}
    fund = {}
    for t in tickers:
        p = load_monthly_prices(t, STOCK_DIR)
        if len(p) < 24:
            continue
        prices[t] = p
        f = build_ticker_fundamentals(t)
        if f is not None:
            fund[t] = f
    tickers = [t for t in tickers if t in prices and t in fund]
    common = sorted(set.intersection(*(set(prices[t].index) for t in tickers)))
    common = pd.DatetimeIndex(common)
    adj_close = pd.DataFrame({t: prices[t].loc[common, "adj_close"] for t in tickers}, index=common)
    adj_open = pd.DataFrame({t: prices[t].loc[common, "adj_open"] for t in tickers}, index=common)
    close = pd.DataFrame({t: prices[t].loc[common, "close"] for t in tickers}, index=common)

    # SHY defensive ETF aligned to the same monthly dates.
    shy = load_monthly_prices("SHY", ETF_DIR).reindex(common)
    shy_open = shy["adj_open"].ffill()
    adj_open["SHY"] = shy_open

    sector_csv = pd.read_csv(ROOT / "data/market/panel/sp500.csv")
    sector_map = dict(zip(
        sector_csv["Symbol"].astype(str).str.upper(),
        sector_csv["GICS Sector"].astype(str),
    ))
    sector_map.update(MANUAL_SECTOR)

    # Monthly point-in-time fundamentals panel per factor.
    factor_cols = [
        "ey", "bm", "fcf_yield", "sales_yield", "rev_growth", "eps_growth",
        "roe", "net_margin", "debt_ratio", "ocf_to_ni",
        "mom12", "trend_ok", "ret1", "has_fund",
    ]
    panels = {c: pd.DataFrame(np.nan, index=common, columns=tickers) for c in factor_cols}
    for t in tickers:
        f = fund[t].sort_values("available")
        for date in common:
            rows = f[f["available"] <= date]
            if rows.empty:
                continue
            row = rows.iloc[-1]
            px = close.loc[date, t]
            panels["has_fund"].loc[date, t] = 1.0
            if px > 0:
                if pd.notna(row.get("adj_eps")) and row["adj_eps"] > 0:
                    panels["ey"].loc[date, t] = row["adj_eps"] / px
                if pd.notna(row.get("bvps")):
                    panels["bm"].loc[date, t] = row["bvps"] / px
                if pd.notna(row.get("fcf_ps")):
                    panels["fcf_yield"].loc[date, t] = row["fcf_ps"] / px
                if pd.notna(row.get("revenue_ps")):
                    panels["sales_yield"].loc[date, t] = row["revenue_ps"] / px
            for c in ("rev_growth", "eps_growth", "roe", "net_margin", "debt_ratio", "ocf_to_ni"):
                if pd.notna(row.get(c)):
                    panels[c].loc[date, t] = row[c]
        adj = adj_close[t]
        panels["mom12"].loc[:, t] = adj / adj.shift(12) - 1.0
        ma12 = adj.rolling(12).mean()
        panels["trend_ok"].loc[:, t] = ((panels["mom12"][t] > 0) & (adj > ma12)).astype(float)
        panels["ret1"].loc[:, t] = adj.pct_change()
    return tickers, common, close, adj_close, adj_open, sector_map, panels


def evaluate_weights(weights, adjusted_open, start=START, end=END, cost_bps=COST_BPS):
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, cost_bps)
    mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
    net = net.loc[mask]
    s = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return s, net


def line(label, s):
    print(
        f"{label:38s} CAGR={s['cagr']*100:6.2f}% vol={s['vol']*100:5.2f}% "
        f"Sharpe={s['sharpe']:5.2f} DD={s['max_drawdown']*100:6.1f}% "
        f"CVaR={s['cvar5_daily']*100:5.2f}% turn={s.get('turnover_per_year',0):4.1f}/y",
        flush=True,
    )


def safe_rank(df: pd.DataFrame, ascending: bool = True, clip: float | None = None) -> pd.DataFrame:
    x = df.copy()
    if clip is not None:
        x = x.clip(-clip, clip)
    return x.rank(axis=1, pct=True, ascending=ascending)


def main():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    print(f"fundamental universe={len(tickers)} dates={dates.min().date()}..{dates.max().date()}")
    cyclical = [t for t in tickers if sector_map.get(t, "Unknown") in CYCLICAL]
    print(f"cyclical names={len(cyclical)} sectors={sorted(set(sector_map.get(t,'Unknown') for t in tickers))}")

    # Cross-sectional fundamental scores.
    ey = panels["ey"]
    bm = panels["bm"]
    fcf = panels["fcf_yield"]
    sales = panels["sales_yield"]
    def rank_filled(x, ascending=True, clip=None):
        return safe_rank(x, ascending=ascending, clip=clip).fillna(0.5)

    ey_r = rank_filled(ey)
    bm_r = rank_filled(bm)
    fcf_r = rank_filled(fcf)
    sales_r = rank_filled(sales)
    value_score = (ey_r + bm_r + fcf_r + sales_r) / 4.0
    rev_g_r = rank_filled(panels["rev_growth"], clip=2.0)
    eps_g_r = rank_filled(panels["eps_growth"], clip=3.0)
    roe_r = rank_filled(panels["roe"], clip=2.0)
    growth_score = (rev_g_r + eps_g_r + roe_r) / 3.0
    margin_r = rank_filled(panels["net_margin"])
    debt_r = rank_filled(panels["debt_ratio"], ascending=False)
    ocf_r = rank_filled(panels["ocf_to_ni"].clip(-2.0, 2.0))
    quality_score = (roe_r + margin_r + debt_r + ocf_r) / 4.0
    fund_score = 0.4 * value_score + 0.35 * growth_score + 0.25 * quality_score

    has_fund = panels["has_fund"].fillna(0.0) > 0.5

    def top_equal(score: pd.DataFrame, top_n: int, mask: pd.DataFrame | None = None) -> pd.DataFrame:
        cols = list(adj_open.columns)
        w = pd.DataFrame(0.0, index=dates, columns=cols)
        for date in dates:
            row = score.loc[date].copy()
            elig = has_fund.loc[date]
            if mask is not None:
                elig = elig & mask.loc[date]
            row = row[elig & row.notna()]
            if row.empty:
                continue
            chosen = row.sort_values(ascending=False).head(top_n).index
            w.loc[date, chosen] = 1.0 / len(chosen)
        return w

    def equal_subset(symbols: list[str], mask: pd.DataFrame | None = None) -> pd.DataFrame:
        cols = list(adj_open.columns)
        w = pd.DataFrame(0.0, index=dates, columns=cols)
        for date in dates:
            elig = [s for s in symbols if has_fund.loc[date, s]]
            if mask is not None:
                elig = [s for s in elig if mask.loc[date, s]]
            if elig:
                w.loc[date, elig] = 1.0 / len(elig)
        return w

    cyclic_mask = pd.DataFrame(
        {t: (sector_map.get(t) in CYCLICAL) for t in tickers},
        index=dates,
        dtype=bool,
    )
    sleeves = {
        "value_top10": top_equal(value_score, 10),
        "growth_top10": top_equal(growth_score, 10),
        "cyclical_ew": equal_subset(cyclical),
        "fund_composite_top10": top_equal(fund_score, 10),
        "universe_ew": equal_subset(tickers),
    }
    static_results = {}
    print("\n=== Fundamental stock sleeves (long-term 2018-08..2026-10, 25 bps) ===")
    for name, w in sleeves.items():
        s, net = evaluate_weights(w, adj_open)
        static_results[name] = s
        line(name, s)
    # SPY baseline
    spy_close = load_monthly_prices("SPY", ETF_DIR).reindex(dates)
    spy_w = pd.DataFrame(0.0, index=dates, columns=adj_open.columns)
    spy_w["SPY"] = 1.0  # not in adj_open; handle via separate eval below
    spy_net, _, _ = portfolio_backtest_next_open(spy_close[["adj_open"]].rename(columns={"adj_open": "SPY"}), spy_w[["SPY"]], COST_BPS)
    smask = (spy_net.index >= pd.Timestamp(START)) & (spy_net.index <= pd.Timestamp(END)) & spy_net.notna()
    spy_s = summarize(spy_net.loc[smask], periods_per_year=12.0)
    static_results["spy_buyhold"] = spy_s
    line("SPY buyhold", spy_s)

    # Build sleeve return indices for switching signals without lookahead:
    # weights decided at close t-1 earn the close-to-close return at t.
    idx = {}
    asset_ret = adj_close.pct_change().fillna(0.0)
    for name, w in sleeves.items():
        w_lag = w[tickers].shift(1).fillna(0.0)
        ret = (w_lag * asset_ret).sum(axis=1).fillna(0.0)
        idx[name] = (1.0 + ret).cumprod()
    style_names = ["value_top10", "growth_top10", "cyclical_ew"]
    idx_df = pd.DataFrame({n: idx[n] for n in style_names})
    r12 = idx_df / idx_df.shift(12) - 1.0
    ma12 = idx_df.rolling(12).mean()
    r1 = idx_df.pct_change()
    trend_ok = (r12 > 0) & (idx_df > ma12)

    switch_w = {
        "switch_static_equal": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
        "switch_trend_top1": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
        "switch_trend_top2": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
        "switch_trend_mr_pullback": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
        "switch_trend_mr_combo": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
        "switch_mr_worst1m": pd.DataFrame(0.0, index=dates, columns=adj_open.columns),
    }

    def blend(names_weights):
        out = pd.DataFrame(0.0, index=dates, columns=adj_open.columns)
        for sleeve, weight in names_weights.items():
            w = sleeves[sleeve].reindex(dates).fillna(0.0)
            for c in w.columns:
                out[c] += weight * w[c]
        return out

    for date in dates:
        # Static equal across the 3 style sleeves.
        switch_w["switch_static_equal"].loc[date] = blend({
            "value_top10": 1/3, "growth_top10": 1/3, "cyclical_ew": 1/3
        }).loc[date]
        if date not in r12.index or r12.loc[date].isna().any():
            continue
        elig = [s for s in style_names if bool(trend_ok.loc[date, s])]
        if not elig:
            switch_w["switch_trend_top1"].loc[date, "SHY"] = 1.0
            switch_w["switch_trend_top2"].loc[date, "SHY"] = 1.0
            switch_w["switch_trend_mr_pullback"].loc[date, "SHY"] = 1.0
            switch_w["switch_trend_mr_combo"].loc[date, "SHY"] = 1.0
        else:
            top1 = max(elig, key=lambda s: r12.loc[date, s])
            switch_w["switch_trend_top1"].loc[date] = blend({top1: 1.0}).loc[date]
            top2 = sorted(elig, key=lambda s: r12.loc[date, s], reverse=True)[:2]
            switch_w["switch_trend_top2"].loc[date] = blend({s: 1.0/len(top2) for s in top2}).loc[date]
            pick_mr = min(elig, key=lambda s: r1.loc[date, s])
            switch_w["switch_trend_mr_pullback"].loc[date] = blend({pick_mr: 1.0}).loc[date]
            tr = r12.loc[date, style_names].rank(pct=True)
            mr = (-r1.loc[date, style_names]).rank(pct=True)
            combo = (tr + mr).loc[elig]
            switch_w["switch_trend_mr_combo"].loc[date] = blend({combo.idxmax(): 1.0}).loc[date]
        worst = r1.loc[date, style_names].idxmin()
        switch_w["switch_mr_worst1m"].loc[date] = blend({worst: 1.0}).loc[date]

    print("\n=== Switching among fundamental sleeves (2018-08..2026-10) ===")
    switching_results = {}
    for name, w in switch_w.items():
        s, _ = evaluate_weights(w, adj_open)
        switching_results[name] = s
        line(name, s)
    print("\nSwitching recent 2024-2026:")
    for name in ("switch_static_equal", "switch_trend_top1", "switch_trend_mr_pullback"):
        s, _ = evaluate_weights(switch_w[name], adj_open, start="2024-01-01")
        switching_results[name + "_recent"] = s
        line(f"{name} recent", s)

    out = ROOT / "data/market/panel/fundamental_accounts.json"
    out.write_text(json.dumps({
        "static": {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in static_results.items()},
        "switching": {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in switching_results.items()},
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
