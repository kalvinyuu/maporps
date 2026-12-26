"""Portfolio-construction variants around the fixed us300 torch ranker.

Evaluates top-N / monthly vs quarterly rebalance / inverse-vol weighting and
(if walk-forward quantile predictions exist) inverse-uncertainty weighting
from the quant GRU, on the 2022-2026 out-of-sample period.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import print_summary
from market_panel import WIDER_STOCKS
from research_smart_rebalance import EXPANDED_UNIVERSE
from research_torch_quant import evaluate
from train_stock_momentum import ROOT, build_panels, feature_matrix, load_panel_prices, valid_dates


def load_mlp_scores(symbols, dates, panels, artifact_path):
    a = json.loads(Path(artifact_path).read_text())
    mean = np.array(a["feature_mean"])
    std = np.array(a["feature_std"])
    st = {k: np.array(v) for k, v in a["state"].items()}
    scores = []
    for d in dates:
        x = feature_matrix(panels, d, symbols)
        z = (x - mean) / std
        h = np.tanh(z @ st["net.0.weight"].T + st["net.0.bias"])
        h = np.tanh(h @ st["net.2.weight"].T + st["net.2.bias"])
        scores.append((h @ st["net.4.weight"].T + st["net.4.bias"]).ravel())
    return scores


def make_weights(
    scores, dates, all_index, symbols, top_n, rebalance_months, weighting, vol12=None, preds_by_date=None
):
    out = pd.DataFrame(0.0, index=all_index, columns=symbols)
    current = np.zeros(len(symbols))
    last_rebalance_month = None
    for i, d in enumerate(dates):
        month = d.month
        rebalance = (
            last_rebalance_month is None
            or (rebalance_months == 1)
            or ((month - 1) % rebalance_months == 0 and month != last_rebalance_month)
        )
        if rebalance:
            last_rebalance_month = month
            order = np.argsort(-scores[i], kind="stable")[:top_n]
            if weighting == "equal":
                w = np.ones(len(order)) / len(order)
            elif weighting == "inv_vol":
                vol = np.maximum(np.array([vol12.loc[d, symbols[k]] for k in order], dtype=float), 0.01)
                raw = 1.0 / vol
                w = raw / raw.sum()
            elif weighting == "inv_spread" and preds_by_date and d in preds_by_date:
                pr = np.array(preds_by_date[d])
                spreads = np.maximum(pr[order, 2] - pr[order, 0], 1e-3)
                raw = 1.0 / spreads
                w = raw / raw.sum()
            else:
                w = np.ones(len(order)) / len(order)
            current = np.zeros(len(symbols))
            current[order] = w
        out.loc[d] = current
    return out


def universe_symbols(name: str) -> list[str]:
    if name == "us300":
        return json.loads((ROOT / "data" / "market" / "panel" / "us300_tickers.json").read_text())
    return WIDER_STOCKS if name == "wider" else EXPANDED_UNIVERSE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=("base", "wider", "us300"), default="us300")
    args = parser.parse_args()
    symbols = universe_symbols(args.universe)
    raw, adj, op = load_panel_prices(symbols)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    start, end = "2022-01-01", "2026-12-31"
    period_dates = [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    artifact_name = {
        "us300": "stock_momentum_policy_us300.json",
        "wider": "stock_momentum_policy_wide.json",
        "base": "stock_momentum_policy.json",
    }[args.universe]
    scores_all = load_mlp_scores(symbols, dates, panels, ROOT / "weights" / artifact_name)
    score_by_date = {d: s for d, s in zip(dates, scores_all)}
    scores_period = [score_by_date[d] for d in period_dates]
    top_n_default = 12
    print(
        f"universe={args.universe} symbols={len(symbols)} ranker={artifact_name} "
        f"period_dates={len(period_dates)}",
        flush=True,
    )

    preds_by_date = None
    npz = ROOT / "data" / "market" / "panel" / f"torch_quant_wf_preds_{args.universe}.npz"
    if npz.exists():
        z = np.load(npz)
        preds_by_date = {
            pd.Timestamp(d): p for d, p in zip(z["dates"], z["preds"])
        }

    variants = [
        ("top12 monthly equal", 12, 1, "equal"),
        ("top20 monthly equal", 20, 1, "equal"),
        ("top30 monthly equal", 30, 1, "equal"),
        ("top12 quarterly equal", 12, 3, "equal"),
        ("top20 quarterly equal", 20, 3, "equal"),
        ("top30 quarterly equal", 30, 3, "equal"),
        ("top12 monthly inv_vol", 12, 1, "inv_vol"),
        ("top20 monthly inv_vol", 20, 1, "inv_vol"),
        ("top20 quarterly inv_vol", 20, 3, "inv_vol"),
    ]
    if preds_by_date is not None:
        variants += [
            ("top12 monthly inv_quant_spread", 12, 1, "inv_spread"),
            ("top20 monthly inv_quant_spread", 20, 1, "inv_spread"),
            ("top12 quarterly inv_quant_spread", 12, 3, "inv_spread"),
        ]
    rows = []
    for name, top_n, reb, weighting in variants:
        w = make_weights(
            scores_period, period_dates, op.index, symbols, top_n, reb, weighting,
            vol12=panels["vol12"], preds_by_date=preds_by_date,
        )
        s, ret = evaluate(w, op, start, end, 25.0)
        rows.append((name, s, ret))
        print(
            f"{name:32s} Sharpe={s['sharpe']:.3f} CAGR={s['cagr']*100:5.2f}% "
            f"vol={s['vol']*100:5.2f}% DD={s['max_drawdown']*100:6.2f}% "
            f"turn={s.get('turnover_per_year', 0):4.1f}/y cvar5={s.get('cvar5_daily', 0)*100:5.2f}%",
            flush=True,
        )
    best = max(rows, key=lambda r: r[1]["sharpe"])
    print(f"\nbest by Sharpe on 2022-2026: {best[0]}")
    print_summary(best[0], best[1], best[2])
    out = ROOT / "data" / "market" / "panel" / f"rankers_portfolio_{args.universe}.json"
    out.write_text(
        json.dumps(
            {name: {k: float(v) for k, v in s.items()} for name, s, _ in rows},
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
