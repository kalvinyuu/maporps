"""Walk-forward 'train' of the reliable value/growth/quality + trend selector.

For each calendar test year, pick the weight/topN/cap configuration with the
best Sharpe on all prior data, then apply it to the next year. US uses
point-in-time SEC fundamentals; UK uses the current-account snapshot (biased).
Also writes the latest top picks for both markets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_fundamental_accounts import build_panel, safe_rank
from research_multi_market_opt import COST, TMP, stats
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import ROOT


def wf_select(annual_returns: dict[str, pd.Series], start_test_year: int):
    """annual_returns: config -> monthly net return series."""
    all_months = sorted(set().union(*(s.index for s in annual_returns.values())))
    selected = {}
    pieces = []
    for year in sorted({d.year for d in all_months if d.year >= start_test_year}):
        train_series = {}
        for name, s in annual_returns.items():
            prior = s[s.index.year < year]
            if len(prior) >= 24:
                train_series[name] = prior
        if not train_series:
            continue
        best_name = max(
            train_series,
            key=lambda n: train_series[n].mean() / (train_series[n].std() + 1e-12),
        )
        s = annual_returns[best_name]
        yr = s[(s.index.year == year)]
        if len(yr):
            pieces.append(yr)
        selected[str(year)] = best_name
    if not pieces:
        return None, selected
    return pd.concat(pieces).sort_index(), selected


# ---------------------------------------------------------------------------
# US point-in-time
# ---------------------------------------------------------------------------
def us_part():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    has_fund = panels["has_fund"].fillna(0) > 0.5

    def rf(x, asc=True, clip=None):
        return safe_rank(x, ascending=asc, clip=clip).fillna(0.5)

    value = (rf(panels["ey"]) + rf(panels["bm"]) + rf(panels["fcf_yield"]) + rf(panels["sales_yield"])) / 4
    growth = (rf(panels["rev_growth"], clip=2) + rf(panels["eps_growth"], clip=3) + rf(panels["roe"], clip=2)) / 3
    quality = (
        rf(panels["roe"], clip=2) + rf(panels["net_margin"]) +
        rf(panels["debt_ratio"], asc=False) + rf(panels["ocf_to_ni"].clip(-2, 2))
    ) / 4
    trend_ok = panels["trend_ok"].fillna(0) > 0.5
    weight_sets = {
        "base_35_35_30": (0.35, 0.35, 0.30),
        "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25),
        "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal_333": (1/3, 1/3, 1/3),
    }

    def weights_for(wts, top_n, cap, trend_only=True):
        score = wts[0] * value + wts[1] * growth + wts[2] * quality
        cols = list(adj_open.columns)
        W = pd.DataFrame(0.0, index=dates, columns=cols)
        for date in dates:
            row = score.loc[date]
            elig = has_fund.loc[date] & row.notna()
            if trend_only:
                elig = elig & trend_ok.loc[date]
            chosen, cnt = [], {}
            for t in row[elig].sort_values(ascending=False).index:
                sec = sector_map.get(t, "Unknown")
                if cap is not None and cnt.get(sec, 0) >= cap:
                    continue
                chosen.append(t)
                cnt[sec] = cnt.get(sec, 0) + 1
                if len(chosen) >= top_n:
                    break
            if chosen:
                W.loc[date, chosen] = 1.0 / len(chosen)
        return W

    series = {}
    for wname, wts in weight_sets.items():
        for top_n in (10, 12, 20):
            for cap in (2, 3):
                W = weights_for(wts, top_n, cap, True)
                net, _, _ = portfolio_backtest_next_open(adj_open, W, COST)
                series[f"US|{wname}|top{top_n}|cap{cap}"] = net.dropna()
    wf, selected = wf_select(series, 2021)
    print("\nUS walk-forward (test 2021-2026):", stats(wf) if wf is not None else None)
    print("US yearly selected configs:", selected)
    # latest point-in-time picks from the last date with enough data
    last = dates[-1]
    import pandas as _pd
    # use best full-period config for current picks
    best_full = max(series, key=lambda n: series[n].mean() / (series[n].std() + 1e-12))
    print("US best full-period config (for latest picks):", best_full)
    # replicate selection for latest date using best config
    _, wname, top_part, cap_part = best_full.split("|")
    wts = weight_sets[wname]
    top_n = int(top_part.replace("top", ""))
    cap = int(cap_part.replace("cap", ""))
    score = wts[0] * value + wts[1] * growth + wts[2] * quality
    row = score.loc[last]
    elig = has_fund.loc[last] & row.notna() & trend_ok.loc[last]
    chosen, cnt = [], {}
    for t in row[elig].sort_values(ascending=False).index:
        sec = sector_map.get(t, "Unknown")
        if cnt.get(sec, 0) >= cap:
            continue
        chosen.append(t)
        cnt[sec] = cnt.get(sec, 0) + 1
        if len(chosen) >= top_n:
            break
    us_picks = [{"ticker": t, "score": round(float(row[t]), 4), "sector": sector_map.get(t, "Unknown")} for t in chosen]
    print("US latest picks:", [p["ticker"] for p in us_picks])
    return {"wf": stats(wf), "selected_by_year": selected, "best_config": best_full, "latest_picks": us_picks}


# ---------------------------------------------------------------------------
# UK snapshot (biased)
# ---------------------------------------------------------------------------
def uk_part():
    L = pd.read_csv(ROOT / "data/market/panel/uk_large_monthly.csv", index_col=0, parse_dates=True)
    S = pd.read_csv(ROOT / "data/market/panel/uk_small_monthly.csv", index_col=0, parse_dates=True)
    L.index = pd.PeriodIndex(L.index, freq="M")
    S.index = pd.PeriodIndex(S.index, freq="M")
    P = pd.concat([L, S], axis=1)
    P = P.loc[:, ~P.columns.duplicated()]
    raw = P.pct_change(fill_method=None)
    bad = raw.abs() > 0.75
    keep = bad.sum()[lambda s: s <= 2].index
    R = raw[keep].where(~bad[keep])
    elig = pd.read_csv(TMP / "uk_elig.csv", index_col=0)
    elig["trend"] = elig.px > elig.ma200
    weight_sets = {
        "base_35_35_30": (0.35, 0.35, 0.30),
        "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25),
        "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal_333": (1/3, 1/3, 1/3),
    }

    def basket_series(wts, top_n, cap, trend_only=True):
        d = elig.copy()
        if trend_only:
            d = d[d.trend]
        d["score"] = wts[0] * d.value_score + wts[1] * d.growth_score + wts[2] * d.quality_score
        chosen, cnt = [], {}
        for t, row in d.sort_values("score", ascending=False).iterrows():
            sec = row.sector or "Unknown"
            if cap is not None and cnt.get(sec, 0) >= cap:
                continue
            chosen.append(t)
            cnt[sec] = cnt.get(sec, 0) + 1
            if len(chosen) >= top_n:
                break
        names = [n for n in chosen if n in R.columns]
        r = R[names]
        av = r.notna()
        c = av.sum(axis=1)
        ok = c >= max(1, int(len(names) * 0.5))
        w = av.div(c.replace(0, np.nan), axis=0).fillna(0).where(ok, 0)
        gross = (w * r.fillna(0)).sum(axis=1)
        turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
        return (gross - turn * COST / 1e4).where(ok), chosen, d

    series = {}
    for wname, wts in weight_sets.items():
        for top_n in (10, 12, 20):
            for cap in (2, 3, None):
                s, _, _ = basket_series(wts, top_n, cap, True)
                series[f"UK|{wname}|top{top_n}|cap{cap}"] = s.dropna()
    wf, selected = wf_select(series, 2017)
    print("\nUK walk-forward (test 2017-2026, snapshot-biased):", stats(wf) if wf is not None else None)
    print("UK yearly selected configs:", selected)
    best_full = max(series, key=lambda n: series[n].mean() / (series[n].std() + 1e-12))
    print("UK best full-period config:", best_full)
    _, wname, top_part, cap_part = best_full.split("|")
    wts = weight_sets[wname]
    top_n = int(top_part.replace("top", ""))
    cap = None if cap_part == "capNone" else int(cap_part.replace("cap", ""))
    _, chosen, d = basket_series(wts, top_n, cap, True)
    uk_picks = [{"ticker": t, "name": d.loc[t, "name"], "score": round(float(d.loc[t, "score"]), 4), "sector": d.loc[t, "sector"]} for t in chosen]
    print("UK latest picks:", [p["ticker"] for p in uk_picks])
    return {"wf": stats(wf), "selected_by_year": selected, "best_config": best_full, "latest_picks": uk_picks}


if __name__ == "__main__":
    out = {"us": us_part(), "uk": uk_part()}
    path = ROOT / "data/market/panel/trained_stock_selector.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")
