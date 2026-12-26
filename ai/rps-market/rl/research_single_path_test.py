"""Sensitivity of the single-path walk-forward: vary start year / rolling window
and show yearly path returns for the US point-in-time selector and UK snapshot.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest_market import summarize
from research_fundamental_accounts import build_panel, safe_rank
from research_multi_market_opt import COST, TMP, stats
from systematic_strategy import portfolio_backtest_next_open
from train_stock_momentum import ROOT


def stitch(series: dict[str, pd.Series], start_year: int, min_prior: int, window: int | None = None):
    pieces, picks = [], {}
    years = sorted({d.year for s in series.values() for d in s.index if d.year >= start_year})
    for year in years:
        trained = {}
        for name, s in series.items():
            prior = s[s.index.year < year]
            if window is not None:
                prior = prior[-window:]
            if len(prior) >= min_prior:
                trained[name] = prior
        if not trained:
            continue
        best = max(trained, key=lambda n: trained[n].mean() / (trained[n].std() + 1e-12))
        yr = series[best][series[best].index.year == year]
        pieces.append(yr)
        picks[str(year)] = best
    return (pd.concat(pieces).sort_index() if pieces else None), picks


def us_series():
    tickers, dates, close, adj_close, adj_open, sector_map, panels = build_panel()
    has = panels["has_fund"].fillna(0) > 0.5
    rf = lambda x, asc=True, clip=None: safe_rank(x, ascending=asc, clip=clip).fillna(0.5)
    value = (rf(panels["ey"]) + rf(panels["bm"]) + rf(panels["fcf_yield"]) + rf(panels["sales_yield"])) / 4
    growth = (rf(panels["rev_growth"], clip=2) + rf(panels["eps_growth"], clip=3) + rf(panels["roe"], clip=2)) / 3
    quality = (rf(panels["roe"], clip=2) + rf(panels["net_margin"]) +
               rf(panels["debt_ratio"], asc=False) + rf(panels["ocf_to_ni"].clip(-2, 2))) / 4
    trend = panels["trend_ok"].fillna(0) > 0.5
    weights = {
        "base_35_35_30": (0.35, 0.35, 0.30), "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25), "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal": (1/3, 1/3, 1/3),
    }
    series = {}
    for wn, w in weights.items():
        score = w[0] * value + w[1] * growth + w[2] * quality
        for top_n in (10, 12):
            for cap in (2, 3):
                W = pd.DataFrame(0.0, index=dates, columns=adj_open.columns)
                for d in dates:
                    row = score.loc[d]
                    elig = has.loc[d] & row.notna() & trend.loc[d]
                    chosen, cnt = [], {}
                    for t in row[elig].sort_values(ascending=False).index:
                        sec = sector_map.get(t, "Unknown")
                        if cnt.get(sec, 0) >= cap:
                            continue
                        chosen.append(t); cnt[sec] = cnt.get(sec, 0) + 1
                        if len(chosen) >= top_n:
                            break
                    if chosen:
                        W.loc[d, chosen] = 1.0 / len(chosen)
                net, _, _ = portfolio_backtest_next_open(adj_open, W, COST)
                series[f"{wn}|top{top_n}|cap{cap}"] = net.dropna()
    return series


def uk_series():
    L = pd.read_csv(ROOT / "data/market/panel/uk_large_monthly.csv", index_col=0, parse_dates=True)
    S = pd.read_csv(ROOT / "data/market/panel/uk_small_monthly.csv", index_col=0, parse_dates=True)
    L.index = pd.PeriodIndex(L.index, freq="M"); S.index = pd.PeriodIndex(S.index, freq="M")
    P = pd.concat([L, S], axis=1); P = P.loc[:, ~P.columns.duplicated()]
    raw = P.pct_change(fill_method=None); bad = raw.abs() > 0.75
    R = raw[bad.sum()[lambda s: s <= 2].index].where(~bad[bad.sum()[lambda s: s <= 2].index])
    elig = pd.read_csv(TMP / "uk_elig.csv", index_col=0); elig["trend"] = elig.px > elig.ma200
    weights = {
        "base_35_35_30": (0.35, 0.35, 0.30), "value_50_30_20": (0.50, 0.30, 0.20),
        "growth_25_50_25": (0.25, 0.50, 0.25), "quality_25_25_50": (0.25, 0.25, 0.50),
        "equal": (1/3, 1/3, 1/3),
    }
    series = {}
    for wn, w in weights.items():
        d = elig.copy(); d["score"] = w[0] * d.value_score + w[1] * d.growth_score + w[2] * d.quality_score
        for top_n in (10, 12, 20):
            for cap in (2, 3, None):
                chosen, cnt = [], {}
                for t, row in d.sort_values("score", ascending=False).iterrows():
                    sec = row.sector or "Unknown"
                    if cap is not None and cnt.get(sec, 0) >= cap:
                        continue
                    chosen.append(t); cnt[sec] = cnt.get(sec, 0) + 1
                    if len(chosen) >= top_n:
                        break
                names = [n for n in chosen if n in R.columns]
                r = R[names]; av = r.notna(); c = av.sum(axis=1)
                ok = c >= max(1, int(len(names) * 0.5))
                ww = av.div(c.replace(0, np.nan), axis=0).fillna(0).where(ok, 0)
                gross = (ww * r.fillna(0)).sum(axis=1)
                turn = ww.diff().abs().sum(axis=1).fillna(ww.abs().sum(axis=1))
                series[f"{wn}|top{top_n}|cap{cap}"] = (gross - turn * COST / 1e4).where(ok).dropna()
    return series


def run(label, series, start_years, min_prior, windows=(None, 36)):
    print(f"\n### {label} — {len(series)} configs")
    base_net, base_picks = stitch(series, 2021 if label == "US" else 2017, min_prior, None)
    print("single path yearly returns:")
    yearly = base_net.groupby(base_net.index.year).apply(lambda x: (1 + x).prod() - 1)
    print({int(k): f"{v*100:+.1f}%" for k, v in yearly.items()})
    print("yearly picks:", base_picks)
    rows = []
    for w in windows:
        for sy in start_years:
            net, picks = stitch(series, sy, min_prior, w)
            if net is None or len(net) < 12:
                continue
            s = stats(net)
            s["window"] = "all" if w is None else f"{w}m"
            s["start"] = sy
            s["picks"] = len(picks)
            rows.append(s)
            print(f"  window={s['window']:>4s} start={sy} months={s['months']:3d} "
                  f"CAGR={s['cagr']:6.2f}% Sharpe={s['sharpe']:5.2f} DD={s['maxDD']:6.1f}%")
    vals = [r["sharpe"] for r in rows]
    print(f"paths={len(rows)} Sharpe min/median/max = {min(vals):.2f}/{np.median(vals):.2f}/{max(vals):.2f}; "
          f"negative CAGR paths={sum(1 for r in rows if r['cagr'] < 0)}")
    return rows


if __name__ == "__main__":
    us = us_series()
    uk = uk_series()
    out = {
        "us": run("US", us, [2020, 2021, 2022, 2023], 12),
        "uk": run("UK", uk, [2014, 2017, 2020, 2023], 24),
    }
    (ROOT / "data/market/panel/single_path_test.json").write_text(json.dumps(out, indent=2))
