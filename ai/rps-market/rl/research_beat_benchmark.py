"""Try to beat SPY with overlays on the US point-in-time fundamental selector:
market regime filter, volatility targeting, and position counts/sector caps.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from research_fundamental_accounts import build_panel, safe_rank
from research_multi_market_opt import COST, stats
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import ROOT


def main():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    if "SHY" not in adj_open.columns:
        raise SystemExit("SHY missing from adj_open")
    has = panels["has_fund"].fillna(0) > 0.5
    rf = lambda x, asc=True, clip=None: safe_rank(x, ascending=asc, clip=clip).fillna(0.5)
    value = (rf(panels["ey"]) + rf(panels["bm"]) + rf(panels["fcf_yield"]) + rf(panels["sales_yield"])) / 4
    growth = (rf(panels["rev_growth"], clip=2) + rf(panels["eps_growth"], clip=3) + rf(panels["roe"], clip=2)) / 3
    quality = (rf(panels["roe"], clip=2) + rf(panels["net_margin"]) +
               rf(panels["debt_ratio"], asc=False) + rf(panels["ocf_to_ni"].clip(-2, 2))) / 4
    trend = panels["trend_ok"].fillna(0) > 0.5
    weight_sets = {
        "base_35_35_30": (0.35, 0.35, 0.30),
        "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25),
        "quality_25_25_50": (0.25, 0.25, 0.50),
    }

    # SPY regime / vol inputs aligned to dates.
    spy = load_ohlc_csv(ROOT / "data/market/etf/SPY_monthly.csv").set_index("date")
    spy.index = pd.to_datetime(spy.index)
    spy = spy[~spy.index.duplicated(keep="last")].reindex(dates).ffill()
    spy_ret = spy["adj_close"].pct_change()
    spy_trend = (spy["adj_close"] > spy["adj_close"].rolling(12).mean()).fillna(False)
    spy_vol = spy_ret.rolling(12).std().shift(1) * np.sqrt(12.0)  # known at month start
    print("SPY dates aligned:", spy["adj_close"].notna().sum(), "/", len(dates))

    cols = list(adj_open.columns)

    def base_weights(wts, top_n, cap, trend_only=True):
        score = wts[0] * value + wts[1] * growth + wts[2] * quality
        W = pd.DataFrame(0.0, index=dates, columns=cols)
        for d in dates:
            row = score.loc[d]
            elig = has.loc[d] & row.notna()
            if trend_only:
                elig = elig & trend.loc[d]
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
                W.loc[d, chosen] = 1.0 / len(chosen)
        return W

    def apply_overlay(W, overlay, param=None):
        out = W.copy()
        for d in dates:
            if overlay == "none":
                continue
            if overlay == "regime":
                if not bool(spy_trend.loc[d]):
                    out.loc[d, :] = 0.0
                    out.loc[d, "SHY"] = 1.0
            elif overlay == "vol":
                sv = spy_vol.loc[d]
                scale = 1.0 if (pd.isna(sv) or sv <= 0) else min(1.0, param / float(sv))
                row = out.loc[d]
                risky = row.drop(labels=["SHY"], errors="ignore")
                out.loc[d, :] = 0.0
                out.loc[d, risky.index] = risky.to_numpy() * scale
                out.loc[d, "SHY"] = 1.0 - scale * risky.sum()
            elif overlay == "regime_vol":
                if not bool(spy_trend.loc[d]):
                    out.loc[d, :] = 0.0
                    out.loc[d, "SHY"] = 1.0
                else:
                    sv = spy_vol.loc[d]
                    scale = 1.0 if (pd.isna(sv) or sv <= 0) else min(1.0, param / float(sv))
                    row = out.loc[d]
                    risky = row.drop(labels=["SHY"], errors="ignore")
                    out.loc[d, :] = 0.0
                    out.loc[d, risky.index] = risky.to_numpy() * scale
                    out.loc[d, "SHY"] = 1.0 - scale * risky.sum()
        return out

    def eval_w(W, start, end):
        net, held, turn = portfolio_backtest_next_open(adj_open, W, COST)
        mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
        net = net.loc[mask]
        s = summarize(net, held.loc[net.index].abs().sum(axis=1), turn.loc[net.index], periods_per_year=12.0)
        return dict(cagr=round(s["cagr"] * 100, 2), vol=round(s["vol"] * 100, 2),
                    sharpe=round(s["sharpe"], 2), maxDD=round(s["max_drawdown"] * 100, 1),
                    cvar5=round(s["cvar5_daily"] * 100, 2), months=len(net))

    # Benchmark SPY close-to-close over same ranges.
    spy_px = spy["adj_close"]
    for a, b in [("2018-08-01", "2026-12-31"), ("2023-01-01", "2026-12-31"), ("2021-01-01", "2026-12-31")]:
        r = spy_px.pct_change().loc[a:b].dropna()
        cum = (1 + r).cumprod()
        print(f"SPY {a[:7]}..{b[:7]} CAGR={(cum.iloc[-1]**(12/len(r))-1)*100:.2f}% "
              f"Sharpe={r.mean()*12/(r.std()*np.sqrt(12)):.2f} DD={(cum/cum.cummax()-1).min()*100:.1f}%")

    overlays = [("none", None), ("regime", None), ("vol", 0.12), ("vol", 0.15), ("regime_vol", 0.12), ("regime_vol", 0.15)]
    rows = []
    series_store = {}
    for wname, wts in weight_sets.items():
        for top_n in (10, 12, 20):
            for cap in (2, 3):
                baseW = base_weights(wts, top_n, cap, True)
                for ov, param in overlays:
                    W = apply_overlay(baseW, ov, param)
                    label = f"{wname}|top{top_n}|cap{cap}|{ov}" + (f"{int(param*100)}" if param else "")
                    net_full, _, _ = portfolio_backtest_next_open(adj_open, W, COST)
                    series_store[label] = net_full
                    full = eval_w(W, "2018-08-01", "2026-12-31")
                    dev = eval_w(W, "2018-08-01", "2022-12-31")
                    test = eval_w(W, "2023-01-01", "2026-12-31")
                    rows.append(dict(label=label, full=full, dev=dev, test=test))
    rows.sort(key=lambda r: -r["full"]["sharpe"])
    print("\nTop 25 by full Sharpe:")
    for r in rows[:25]:
        print(f"{r['label']:48s} full Sh={r['full']['sharpe']:.2f} CAGR={r['full']['cagr']:5.2f} DD={r['full']['maxDD']:6.1f} | "
              f"test Sh={r['test']['sharpe']:.2f} CAGR={r['test']['cagr']:5.2f} DD={r['test']['maxDD']:6.1f}")
    print("\nBest with test Sharpe >= 1.0:")
    good = [r for r in rows if r["test"]["sharpe"] >= 1.0]
    good.sort(key=lambda r: -r["test"]["sharpe"])
    for r in good[:15]:
        print(f"{r['label']:48s} test Sh={r['test']['sharpe']:.2f} CAGR={r['test']['cagr']:5.2f} DD={r['test']['maxDD']:6.1f} | "
              f"full Sh={r['full']['sharpe']:.2f} DD={r['full']['maxDD']:6.1f}")
    (ROOT / "data/market/panel/beat_benchmark.json").write_text(json.dumps(rows, indent=2))
    pd.DataFrame(series_store).to_csv(ROOT / "data/market/panel/beat_benchmark_returns_us.csv")


if __name__ == "__main__":
    main()
