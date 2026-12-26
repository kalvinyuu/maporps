"""Style rotation (value/growth/cyclical with trend and mean reversion) plus
balanced stock/gov/corp portfolios with UK/US/Rest regional focus.

All ETFs use cached monthly stockanalysis history (2016-12..2026-12), next-open
fills and 25 bps/side costs. Not investment advice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import print_summary, summarize
from stage0_tradable import load_etf_universe
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
COST_BPS = 25.0
START = "2018-01-01"
END = "2026-12-31"


def eval_weights(weights, adjusted_open, start=START, end=END, cost_bps=COST_BPS):
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, cost_bps)
    mask = (
        (net.index >= pd.Timestamp(start))
        & (net.index <= pd.Timestamp(end))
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


def line(label, s):
    print(
        f"{label:38s} CAGR={s['cagr'] * 100:6.2f}% vol={s['vol'] * 100:5.2f}% "
        f"Sharpe={s['sharpe']:5.2f} DD={s['max_drawdown'] * 100:6.1f}% "
        f"CVaR={s['cvar5_daily'] * 100:5.2f}% turn={s.get('turnover_per_year', 0):4.1f}/y",
        flush=True,
    )


def constant_weights(index, columns, target):
    rows = []
    for _ in index:
        row = pd.Series(0.0, index=columns)
        for k, v in target.items():
            row[k] = v
        rows.append(row)
    return pd.DataFrame(rows, index=index)


# ---------------------------------------------------------------------------
# Part A: value / growth / cyclical rotation
# ---------------------------------------------------------------------------
def style_part():
    value, growth = "VTV", "VUG"
    cyc = ["XLE", "XLB", "XME", "XOP", "COPX", "PICK"]
    defensive = "SHY"
    symbols = [value, growth, *cyc, defensive, "SPY"]
    close, open_ = load_etf_universe(symbols)
    print(f"style panel {close.index.min().date()}..{close.index.max().date()} symbols={len(symbols)}")
    # Synthetic equal-weight style series for signals only.
    ret = close.pct_change()
    cyc_ret = ret[cyc].mean(axis=1)
    style_close = pd.DataFrame(
        {
            "value": close[value],
            "growth": close[growth],
            "cyclical": (1.0 + cyc_ret.fillna(0.0)).cumprod(),
        },
        index=close.index,
    )
    styles = ["value", "growth", "cyclical"]
    r12 = style_close / style_close.shift(12) - 1.0
    r3 = style_close / style_close.shift(3) - 1.0
    r1 = style_close.pct_change()
    ma12 = style_close.rolling(12).mean()
    trend_ok = (r12 > 0.0) & (style_close > ma12)

    all_cols = list(close.columns)
    weights = {
        name: pd.DataFrame(0.0, index=close.index, columns=all_cols)
        for name in (
            "static_equal",
            "static_value",
            "static_growth",
            "static_cyclical",
            "spy_buyhold",
            "trend_top1",
            "trend_top2",
            "trend_mr_pullback",
            "trend_mr_combo",
            "mr_worst1m",
        )
    }

    def set_row(dfw, date, style_alloc):
        row = pd.Series(0.0, index=all_cols)
        if "defensive" in style_alloc:
            row[defensive] = style_alloc["defensive"]
        for s in styles:
            w = style_alloc.get(s, 0.0)
            if w <= 0:
                continue
            if s == "value":
                row[value] += w
            elif s == "growth":
                row[growth] += w
            else:
                for c in cyc:
                    row[c] += w / len(cyc)
        dfw.loc[date] = row

    def style_return_weights(style_w, eligible):
        chosen = [s for s in styles if eligible.get(s, False)]
        if not chosen:
            return {"defensive": 1.0}
        ranked = sorted(chosen, key=lambda s: style_w[s], reverse=True)
        return ranked[0]

    for date in close.index:
        # Static portfolios.
        set_row(weights["static_equal"], date, {"value": 1/3, "growth": 1/3, "cyclical": 1/3})
        set_row(weights["static_value"], date, {"value": 1.0})
        set_row(weights["static_growth"], date, {"growth": 1.0})
        set_row(weights["static_cyclical"], date, {"cyclical": 1.0})
        weights["spy_buyhold"].loc[date, "SPY"] = 1.0
        if pd.isna(r12.loc[date]).any():
            continue
        elig = {s: bool(trend_ok.loc[date, s]) for s in styles}
        # Pure trend top1, top2.
        top = style_return_weights(dict(r12.loc[date]), elig)
        if isinstance(top, dict):
            set_row(weights["trend_top1"], date, top)
        else:
            set_row(weights["trend_top1"], date, {top: 1.0})
        chosen = [s for s in styles if elig[s]]
        chosen = sorted(chosen, key=lambda s: r12.loc[date, s], reverse=True)[:2]
        if chosen:
            set_row(weights["trend_top2"], date, {s: 1.0 / len(chosen) for s in chosen})
        else:
            set_row(weights["trend_top2"], date, {"defensive": 1.0})
        # Trend filter + mean reversion: among uptrends, buy the largest 1m pullback.
        if chosen_elig := [s for s in styles if elig[s]]:
            pick_mr = min(chosen_elig, key=lambda s: r1.loc[date, s])
            set_row(weights["trend_mr_pullback"], date, {pick_mr: 1.0})
            # Combo: rank trend + rank short-term reversal.
            trend_rank = r12.loc[date].rank(pct=True)
            mr_rank = (-r1.loc[date]).rank(pct=True)
            combo = (trend_rank + mr_rank).loc[chosen_elig]
            set_row(weights["trend_mr_combo"], date, {combo.idxmax(): 1.0})
        else:
            set_row(weights["trend_mr_pullback"], date, {"defensive": 1.0})
            set_row(weights["trend_mr_combo"], date, {"defensive": 1.0})
        # Pure 1m mean reversion: worst 1m style.
        worst = r1.loc[date].idxmin()
        set_row(weights["mr_worst1m"], date, {worst: 1.0})

    out = {}
    print("\n=== Style rotation: value / growth / cyclical (2018-01..2026-10) ===")
    for name, w in weights.items():
        s, net = eval_weights(w, open_)
        out[f"style_{name}"] = s
        line(name, s)
    print("\nStyle rotation recent 2024-2026:")
    for name in ("static_equal", "trend_top1", "trend_mr_pullback", "trend_mr_combo"):
        s, _ = eval_weights(weights[name], open_, start="2024-01-01")
        out[f"style_{name}_recent"] = s
        line(f"{name} 2024-26", s)
    return out


# ---------------------------------------------------------------------------
# Part B: balanced stocks / gov bonds / corporate bonds, UK / US / Rest
# ---------------------------------------------------------------------------
def balanced_part():
    eq_regions = {"UK": "EWU", "US": "SPY", "REST": "VXUS"}
    gov = ["SHY", "IEF", "TLT"]
    corp = ["LQD", "VCIT", "HYG"]
    symbols = [*eq_regions.values(), *gov, *corp]
    close, open_ = load_etf_universe(symbols)
    print(f"\nbalanced panel {close.index.min().date()}..{close.index.max().date()} symbols={symbols}")
    index = close.index
    region_splits = {
        "UK-first (50/30/20)": {"UK": 0.5, "US": 0.3, "REST": 0.2},
        "equal (33/33/33)": {"UK": 1/3, "US": 1/3, "REST": 1/3},
        "US-tilt (20/50/30)": {"UK": 0.2, "US": 0.5, "REST": 0.3},
        "Rest-tilt (20/30/50)": {"UK": 0.2, "US": 0.3, "REST": 0.5},
    }
    mixes = {
        "40/45/15 defensive": (0.40, 0.45, 0.15),
        "50/35/15 balanced": (0.50, 0.35, 0.15),
        "60/30/10 classic": (0.60, 0.30, 0.10),
        "60/20/20 corp-heavy": (0.60, 0.20, 0.20),
        "70/20/10 growth": (0.70, 0.20, 0.10),
        "80/15/5 aggressive": (0.80, 0.15, 0.05),
        "50/25/25 equal-bond": (0.50, 0.25, 0.25),
        "100/0/0 all-stocks": (1.0, 0.0, 0.0),
        "0/100/0 all-gov": (0.0, 1.0, 0.0),
        "0/0/100 all-corp": (0.0, 0.0, 1.0),
    }
    results = {}

    def build_weights(reg, stocks, gov_w, corp_w):
        target = {}
        for rg, symbol in eq_regions.items():
            target[symbol] = stocks * reg[rg]
        for g in gov:
            target[g] = gov_w / len(gov)
        for c in corp:
            target[c] = corp_w / len(corp)
        w = pd.DataFrame(0.0, index=index, columns=symbols)
        for col, val in target.items():
            w[col] = val
        return w

    print("\n=== Balanced mixes, UK-first regional split ===")
    for mix_name, (st, gv, cp) in mixes.items():
        w = build_weights(region_splits["UK-first (50/30/20)"], st, gv, cp)
        s, _ = eval_weights(w, open_)
        results[f"balanced_{mix_name}"] = s
        line(mix_name, s)

    print("\n=== Regional split comparison at 60/30/10 classic ===")
    st, gv, cp = mixes["60/30/10 classic"]
    for rname, reg in region_splits.items():
        w = build_weights(reg, st, gv, cp)
        s, _ = eval_weights(w, open_)
        results[f"region60_40_{rname}"] = s
        line(rname, s)

    print("\n=== Pure regional stock sleeves + US/UK/Rest buyhold ===")
    for rg, symbol in eq_regions.items():
        w = pd.DataFrame(0.0, index=index, columns=symbols)
        w[symbol] = 1.0
        s, _ = eval_weights(w, open_)
        results[f"equity_only_{rg}"] = s
        line(f"{rg} equity {symbol}", s)
    # Recent slice for UK-first classic and balanced.
    for mix_name in ("40/45/15 defensive", "60/30/10 classic", "70/20/10 growth"):
        w = build_weights(region_splits["UK-first (50/30/20)"], *mixes[mix_name])
        s, _ = eval_weights(w, open_, start="2024-01-01")
        results[f"recent_{mix_name}"] = s
        line(f"{mix_name} 2024-26", s)
    return results


def main():
    results = {}
    results.update(style_part())
    results.update(balanced_part())
    out = ROOT / "data/market/panel/global_style_balanced.json"
    out.write_text(
        json.dumps(
            {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in results.items()},
            indent=2,
        )
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
