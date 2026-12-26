"""Optimise the combined value/growth/quality 12-stock portfolio and test whether
the recipe transfers to the US (point-in-time SEC fundamentals, 2016-2026).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_fundamental_accounts import build_panel, safe_rank
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import ROOT

COST = 25.0
TMP = Path("/private/var/folders/_k/6zcmgtcd54s_4yzhv5156grc0000gn/T/opencode")


def stats(x):
    x = x.dropna()
    if len(x) < 12:
        return {}
    cum = (1 + x).cumprod()
    yrs = len(x) / 12
    return dict(
        cagr=round((cum.iloc[-1] ** (1 / yrs) - 1) * 100, 2),
        vol=round(x.std() * np.sqrt(12) * 100, 2),
        sharpe=round(x.mean() * 12 / (x.std() * np.sqrt(12)), 2),
        maxDD=round((cum / cum.cummax() - 1).min() * 100, 1),
        cvar5=round(x.quantile(0.05) * 100, 2),
        months=len(x),
    )


def line(label, s):
    print(
        f"{label:42s} CAGR={s.get('cagr', 0):6.2f}% vol={s.get('vol', 0):5.2f}% "
        f"Sharpe={s.get('sharpe', 0):5.2f} DD={s.get('maxDD', 0):6.1f}% "
        f"CVaR={s.get('cvar5', 0):5.2f}%"
    )


# ---------------------------------------------------------------------------
# UK: current-account snapshot (lookahead caveat), 2008-2026, dev/test split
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

    def port(names, cost=COST):
        names = [n for n in names if n in R.columns]
        r = R[names]
        av = r.notna()
        c = av.sum(axis=1)
        ok = c >= max(1, int(len(names) * 0.5))
        w = av.div(c.replace(0, np.nan), axis=0).fillna(0).where(ok, 0)
        gross = (w * r.fillna(0)).sum(axis=1)
        turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
        return (gross - turn * cost / 1e4).where(ok)

    def select(weights, top_n, cap, trend_only):
        d = elig.copy()
        if trend_only:
            d = d[d.trend]
        d["score"] = (
            weights[0] * d.value_score + weights[1] * d.growth_score + weights[2] * d.quality_score
        )
        chosen, cnt = [], {}
        for t, row in d.sort_values("score", ascending=False).iterrows():
            sec = row.sector or "Unknown"
            if cap is not None and cnt.get(sec, 0) >= cap:
                continue
            chosen.append(t)
            cnt[sec] = cnt.get(sec, 0) + 1
            if len(chosen) >= top_n:
                break
        return chosen

    weight_sets = {
        "base_35_35_30": (0.35, 0.35, 0.30),
        "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25),
        "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal_333": (1/3, 1/3, 1/3),
    }
    dev = ("2008-03", "2018-12")
    test = ("2019-01", "2026-12")
    results = []
    for wname, wts in weight_sets.items():
        for top_n in (8, 10, 12, 20):
            for cap in (None, 2, 3):
                for trend in (False, True):
                    names = select(wts, top_n, cap, trend)
                    if len(names) < min(top_n, 5):
                        continue
                    ret = port(names)
                    s_dev = stats(ret.loc[dev[0]:dev[1]])
                    s_test = stats(ret.loc[test[0]:test[1]])
                    s_full = stats(ret)
                    results.append(dict(
                        wname=wname, weights=wts, top_n=top_n, cap=cap, trend=trend,
                        names=names, dev=s_dev, test=s_test, full=s_full,
                    ))
    results.sort(key=lambda r: -r["dev"].get("sharpe", -9))
    print("\n=== UK grid optimisation (current-account snapshot, biased) ===")
    base = next(r for r in results if r["wname"] == "base_35_35_30" and r["top_n"] == 12 and r["cap"] == 2 and not r["trend"])
    print("base config:", base["names"])
    line("base dev 2008-2018", base["dev"])
    line("base test 2019-2026", base["test"])
    best = results[0]
    print("best dev:", best["wname"], best["top_n"], "cap", best["cap"], "trend", best["trend"], best["names"])
    line("best dev 2008-2018", best["dev"])
    line("best test 2019-2026", best["test"])
    line("best full", best["full"])
    print("top 5 by dev sharpe:")
    for r in results[:5]:
        print(" ", r["wname"], r["top_n"], r["cap"], r["trend"], "dev", r["dev"]["sharpe"], "test", r["test"]["sharpe"], "test CAGR", r["test"]["cagr"])
    return {"base": {k: v for k, v in base.items() if k != "weights"}, "best": {k: v for k, v in best.items() if k != "weights"}}


# ---------------------------------------------------------------------------
# US: point-in-time SEC fundamentals, dev/test split
# ---------------------------------------------------------------------------
def us_part():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    has_fund = panels["has_fund"].fillna(0) > 0.5

    def rf(x, asc=True, clip=None):
        return safe_rank(x, ascending=asc, clip=clip).fillna(0.5)

    value_score = (rf(panels["ey"]) + rf(panels["bm"]) + rf(panels["fcf_yield"]) + rf(panels["sales_yield"])) / 4
    growth_score = (rf(panels["rev_growth"], clip=2) + rf(panels["eps_growth"], clip=3) + rf(panels["roe"], clip=2)) / 3
    quality_score = (
        rf(panels["roe"], clip=2) + rf(panels["net_margin"]) +
        rf(panels["debt_ratio"], asc=False) + rf(panels["ocf_to_ni"].clip(-2, 2))
    ) / 4
    trend_ok = panels["trend_ok"].fillna(0) > 0.5

    def make_weights(wts, top_n, cap, trend_only):
        score = wts[0] * value_score + wts[1] * growth_score + wts[2] * quality_score
        cols = list(adj_open.columns)
        W = pd.DataFrame(0.0, index=dates, columns=cols)
        for date in dates:
            row = score.loc[date]
            elig = has_fund.loc[date] & row.notna()
            if trend_only:
                elig = elig & trend_ok.loc[date]
            cand = row[elig].sort_values(ascending=False).index
            chosen, cnt = [], {}
            for t in cand:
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

    def eval_w(W, start, end):
        net, held, turn = portfolio_backtest_next_open(adj_open, W, COST)
        mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
        net = net.loc[mask]
        s = summarize(net, held.loc[net.index].abs().sum(axis=1), turn.loc[net.index], periods_per_year=12.0)
        return dict(
            cagr=round(s["cagr"] * 100, 2), vol=round(s["vol"] * 100, 2),
            sharpe=round(s["sharpe"], 2), maxDD=round(s["max_drawdown"] * 100, 1),
            cvar5=round(s["cvar5_daily"] * 100, 2), months=len(net),
        )

    weight_sets = {
        "base_35_35_30": (0.35, 0.35, 0.30),
        "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25),
        "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal_333": (1/3, 1/3, 1/3),
    }
    dev = ("2018-08-01", "2022-12-31")
    test = ("2023-01-01", "2026-12-31")
    results = []
    for wname, wts in weight_sets.items():
        for top_n in (8, 10, 12, 20):
            for cap in (None, 2, 3):
                for trend in (False, True):
                    W = make_weights(wts, top_n, cap, trend)
                    s_dev = eval_w(W, *dev)
                    s_test = eval_w(W, *test)
                    s_full = eval_w(W, *("2018-08-01", "2026-12-31"))
                    results.append(dict(
                        wname=wname, weights=wts, top_n=top_n, cap=cap, trend=trend,
                        dev=s_dev, test=s_test, full=s_full,
                    ))
    results.sort(key=lambda r: -r["dev"].get("sharpe", -9))
    print("\n=== US point-in-time grid optimisation (SEC as-filed) ===")
    base = next(r for r in results if r["wname"] == "base_35_35_30" and r["top_n"] == 12 and r["cap"] == 2 and not r["trend"])
    line("base dev 2018-2022", base["dev"])
    line("base test 2023-2026", base["test"])
    best = results[0]
    print("best dev:", best["wname"], best["top_n"], "cap", best["cap"], "trend", best["trend"])
    line("best dev 2018-2022", best["dev"])
    line("best test 2023-2026", best["test"])
    line("best full", best["full"])
    print("top 5 by dev sharpe:")
    for r in results[:5]:
        print(" ", r["wname"], r["top_n"], r["cap"], r["trend"], "dev", r["dev"]["sharpe"], "test", r["test"]["sharpe"], "test CAGR", r["test"]["cagr"])
    return {"base": base, "best": best}


if __name__ == "__main__":
    uk = uk_part()
    us = us_part()
    out = ROOT / "data/market/panel/multi_market_opt.json"
    out.write_text(json.dumps({"uk": uk, "us": us}, indent=2, default=str))
    print(f"\nwrote {out}")
