"""Freeze the tested UK/US stock selectors and emit latest target weights.

Run monthly/quarterly to refresh fundamentals/trend and rebalance targets:
    python3 rl/freeze_selector.py
Writes ai/rps-market/weights/stock_selector.json and prints the current books.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_fundamental_accounts import build_panel, safe_rank
from research_multi_market_opt import COST, TMP, stats
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import ROOT

CASH_BUFFER = 0.10


def rank_fill(x, asc=True, clip=None):
    return safe_rank(x, ascending=asc, clip=clip).fillna(0.5)


def us_book():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    has = panels["has_fund"].fillna(0) > 0.5
    value = (rank_fill(panels["ey"]) + rank_fill(panels["bm"]) +
             rank_fill(panels["fcf_yield"]) + rank_fill(panels["sales_yield"])) / 4
    growth = (rank_fill(panels["rev_growth"], clip=2) +
              rank_fill(panels["eps_growth"], clip=3) +
              rank_fill(panels["roe"], clip=2)) / 3
    quality = (rank_fill(panels["roe"], clip=2) + rank_fill(panels["net_margin"]) +
               rank_fill(panels["debt_ratio"], asc=False) +
               rank_fill(panels["ocf_to_ni"].clip(-2, 2))) / 4
    trend = panels["trend_ok"].fillna(0) > 0.5
    wts = (0.25, 0.25, 0.50)
    score = wts[0] * value + wts[1] * growth + wts[2] * quality

    # Backtest exact frozen US rule (quality top12 cap2 + 15% vol overlay), 10% cash.
    spy = load_ohlc_csv(ROOT / "data/market/etf/SPY_monthly.csv").set_index("date")
    spy.index = pd.to_datetime(spy.index)
    spy = spy[~spy.index.duplicated(keep="last")].reindex(dates).ffill()
    spy_ret = spy["adj_close"].pct_change()
    spy_vol = spy_ret.rolling(12).std().shift(1) * np.sqrt(12.0)
    cols = list(adj_open.columns)
    W = pd.DataFrame(0.0, index=dates, columns=cols)
    for d in dates:
        row = score.loc[d]
        elig = has.loc[d] & row.notna() & trend.loc[d]
        chosen, cnt = [], {}
        for t in row[elig].sort_values(ascending=False).index:
            sec = sector_map.get(t, "Unknown")
            if cnt.get(sec, 0) >= 2:
                continue
            chosen.append(t)
            cnt[sec] = cnt.get(sec, 0) + 1
            if len(chosen) >= 12:
                break
        if not chosen:
            continue
        sv = spy_vol.loc[d]
        scale = 1.0 if (pd.isna(sv) or sv <= 0) else min(1.0, 0.15 / float(sv))
        risky = 1.0 / len(chosen) * scale
        for t in chosen:
            W.loc[d, t] = risky
        W.loc[d, "SHY"] = 1.0 - scale
    net, held, turn = portfolio_backtest_next_open(adj_open, W, COST)
    net_cash = net * (1.0 - CASH_BUFFER)
    def period(a, b):
        m = (net_cash.index >= pd.Timestamp(a)) & (net_cash.index <= pd.Timestamp(b)) & net_cash.notna()
        x = net_cash.loc[m]
        s = summarize(x, held.loc[x.index].abs().sum(axis=1), turn.loc[x.index], periods_per_year=12.0)
        return dict(cagr=round(s["cagr"] * 100, 2), vol=round(s["vol"] * 100, 2),
                    sharpe=round(s["sharpe"], 2), maxDD=round(s["max_drawdown"] * 100, 1),
                    cvar5=round(s["cvar5_daily"] * 100, 2), months=len(x))
    metrics = {"full_2018_2026": period("2018-08-01", "2026-12-31"),
               "test_2023_2026": period("2023-01-01", "2026-12-31")}

    # Latest target using last available fundamentals/price date.
    last = dates[-1]
    row = score.loc[last]
    elig = has.loc[last] & row.notna() & trend.loc[last]
    picks, cnt = [], {}
    for t in row[elig].sort_values(ascending=False).index:
        sec = sector_map.get(t, "Unknown")
        if cnt.get(sec, 0) >= 2:
            continue
        picks.append(t)
        cnt[sec] = cnt.get(sec, 0) + 1
        if len(picks) >= 12:
            break
    sv = spy_vol.loc[last]
    scale = 1.0 if (pd.isna(sv) or sv <= 0) else min(1.0, 0.15 / float(sv))
    total_risky = (1.0 - CASH_BUFFER) * scale
    weights = {t: round(total_risky / len(picks), 4) for t in picks}
    weights["SHY"] = round((1.0 - CASH_BUFFER) * (1.0 - scale), 4)
    weights["CASH"] = CASH_BUFFER
    return {
        "as_of": str(pd.Timestamp(last).date()),
        "score_weights": {"value": wts[0], "growth": wts[1], "quality": wts[2]},
        "trend_filter": True, "top_n": 12, "sector_cap": 2,
        "vol_target": 0.15, "regime_filter": False, "cash_buffer": CASH_BUFFER,
        "current_vol_scale": round(scale, 3),
        "picks": [{"ticker": t, "score": round(float(row[t]), 4), "sector": sector_map.get(t, "Unknown")} for t in picks],
        "weights": weights,
        "backtest_metrics": metrics,
    }


def uk_book():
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
    elig = pd.read_csv(ROOT / "data/market/panel/uk_elig.csv", index_col=0)
    elig["trend"] = elig.px > elig.ma200
    wts = (0.25, 0.50, 0.25)
    elig["score"] = wts[0] * elig.value_score + wts[1] * elig.growth_score + wts[2] * elig.quality_score
    d = elig[elig.trend].sort_values("score", ascending=False)
    picks, cnt = [], {}
    for t, row in d.iterrows():
        sec = row.sector or "Unknown"
        if cnt.get(sec, 0) >= 3:
            continue
        picks.append(t)
        cnt[sec] = cnt.get(sec, 0) + 1
        if len(picks) >= 20:
            break

    # UK regime: ISF.L above its 12m MA -> equities, otherwise UK gilts (IGLT.L).
    idx = pd.read_csv(ROOT / "data/market/panel/uk_indices_monthly.csv", index_col=0, parse_dates=True)
    idx.index = pd.PeriodIndex(idx.index, freq="M")
    isf = idx["ISF.L"].dropna()
    isf_ma = isf.rolling(12).mean()
    regime_on = bool(isf.iloc[-1] > isf_ma.iloc[-1])
    iglt = load_ohlc_csv(ROOT / "data/market/etf/IGLT.L_monthly.csv").set_index("date")
    iglt.index = pd.PeriodIndex(iglt.index, freq="M")
    bond_ret = iglt["adj_close"].groupby(level=0).last().pct_change(fill_method=None)

    # Backtest frozen UK rule + regime + 10% cash.
    names = [n for n in picks if n in R.columns]
    r = R[names]
    av = r.notna()
    c = av.sum(axis=1)
    ok = c >= max(1, int(len(names) * 0.5))
    w = av.div(c.replace(0, np.nan), axis=0).fillna(0).where(ok, 0)
    gross = (w * r.fillna(0)).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    eq = (gross - turn * COST / 1e4).where(ok)
    trend_mkt = isf > isf_ma
    df = pd.DataFrame({"eq": eq, "bond": bond_ret, "px": isf}).dropna()
    df = df.loc["2009-01":]
    base = df["eq"]
    reg = np.where(trend_mkt.reindex(df.index).fillna(False), base, df["bond"])
    net_cash = pd.Series(reg, index=df.index) * (1.0 - CASH_BUFFER)
    def stats_range(x):
        x = x.dropna()
        cum = (1 + x).cumprod()
        yrs = len(x) / 12
        return dict(cagr=round((cum.iloc[-1] ** (1 / yrs) - 1) * 100, 2),
                    vol=round(x.std() * np.sqrt(12) * 100, 2),
                    sharpe=round(x.mean() * 12 / (x.std() * np.sqrt(12)), 2),
                    maxDD=round((cum / cum.cummax() - 1).min() * 100, 1),
                    cvar5=round(x.quantile(0.05) * 100, 2), months=len(x))
    metrics = {"full_2009_2026": stats_range(net_cash),
               "test_2019_2026": stats_range(net_cash.loc["2019-01":])}
    if regime_on:
        weights = {t: round((1.0 - CASH_BUFFER) / len(picks), 4) for t in picks}
    else:
        weights = {"IGLT.L": round(1.0 - CASH_BUFFER, 4)}
    weights["CASH"] = CASH_BUFFER
    return {
        "as_of": str(isf.index[-1]),
        "score_weights": {"value": wts[0], "growth": wts[1], "quality": wts[2]},
        "trend_filter": True, "top_n": 20, "sector_cap": 3,
        "vol_target": None, "regime_filter": "ISF.L > 12m MA else IGLT.L",
        "regime_on": regime_on, "cash_buffer": CASH_BUFFER,
        "picks": [{"ticker": t, "name": elig.loc[t, "name"], "score": round(float(elig.loc[t, "score"]), 4),
                   "sector": elig.loc[t, "sector"]} for t in picks],
        "weights": weights,
        "backtest_metrics": metrics,
    }


if __name__ == "__main__":
    us = us_book()
    uk = uk_book()
    payload = {"us": us, "uk": uk}
    path = ROOT / "weights" / "stock_selector.json"
    path.write_text(json.dumps(payload, indent=2))
    print("US:", us["as_of"], "vol_scale", us["current_vol_scale"], us["backtest_metrics"])
    print("US picks:", [p["ticker"] for p in us["picks"]])
    print("US weights:", us["weights"])
    print("\nUK:", uk["as_of"], "regime_on", uk["regime_on"], uk["backtest_metrics"])
    print("UK picks:", [p["ticker"] for p in uk["picks"]])
    print("UK weights:", uk["weights"])
    print(f"\nwrote {path}")
