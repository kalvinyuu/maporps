"""Compare LightGBM / CatBoost rankers with the torch stock-momentum ranker.

Same walk-forward protocol as train_stock_momentum.py: train on 2018-2021
top-N momentum teacher labels, pick config by validation Sharpe (2022-2023),
score test once (2024+). Costs, universe and top-N match the torch trainer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_market import print_summary, summarize
from market_data import fetch_stockanalysis_history
from market_panel import WIDER_STOCKS
from research_smart_rebalance import EXPANDED_UNIVERSE
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "ret_1", "ret_3", "ret_6", "ret_12",
    "mom3_pct", "mom6_pct", "mom12_pct",
    "vol12", "vol_pct", "ma10_dist", "ma12_dist",
    "brk12", "high12_dist", "rsi14",
]
SPLITS = {
    "train": ("2018-01-01", "2021-12-31"),
    "val": ("2022-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2026-12-31"),
}


def build_panels(adj: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ret = adj.pct_change(fill_method=None)
    ret3 = adj.pct_change(3, fill_method=None)
    ret6 = adj.pct_change(6, fill_method=None)
    ret12 = adj.pct_change(12, fill_method=None)
    vol12 = ret.rolling(12).std() * np.sqrt(12.0)
    ma10 = adj.rolling(10).mean()
    ma12 = adj.rolling(12).mean()
    max12 = adj.rolling(12).max()
    delta = adj.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return {
        "ret_1": ret,
        "ret_3": ret3,
        "ret_6": ret6,
        "ret_12": ret12,
        "mom3_pct": ret3.rank(axis=1, pct=True),
        "mom6_pct": ret6.rank(axis=1, pct=True),
        "mom12_pct": ret12.rank(axis=1, pct=True),
        "vol12": vol12,
        "vol_pct": vol12.rank(axis=1, pct=True),
        "ma10_dist": adj / ma10 - 1.0,
        "ma12_dist": adj / ma12 - 1.0,
        "brk12": (adj >= adj.shift(1).rolling(12).max()).astype(float),
        "high12_dist": adj / max12 - 1.0,
        "rsi14": 100.0 - 100.0 / (1.0 + rs),
    }


def feature_matrix(panels, date, symbols):
    return np.column_stack(
        [panels[name].loc[date, symbols].to_numpy(dtype=float) for name in FEATURES]
    )


def valid_dates(panels, index):
    symbols = list(panels[FEATURES[0]].columns)
    return [
        d for d in index
        if np.isfinite(feature_matrix(panels, d, symbols)).all()
    ]


def load_panel_prices(symbols):
    adj_close, adj_open = {}, {}
    for ticker in symbols:
        frame = fetch_stockanalysis_history(
            ticker,
            period="Monthly",
            range_="10Y",
            cache_dir=ROOT / "data" / "market" / "stocks",
            kind="s",
        )
        frame = frame.set_index("date")
        frame.index = frame.index.to_period("M").to_timestamp()
        frame = frame[~frame.index.duplicated(keep="last")]
        adj_close[ticker] = frame["adj_close"]
        adj_open[ticker] = frame["open"] * frame["adj_close"] / frame["close"]
    common = sorted(set.intersection(*(set(s.index) for s in adj_close.values())))
    return (
        pd.DataFrame(adj_close).loc[common].dropna(),
        pd.DataFrame(adj_open).loc[common].dropna(),
    )


def evaluate(weights, adjusted_open, start, end, cost_bps):
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, cost_bps)
    mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
    net = net.loc[mask]
    summary = summarize(
        net,
        held.loc[net.index].abs().sum(axis=1),
        turnover.loc[net.index],
        periods_per_year=12.0,
    )
    return summary, net


def universe_symbols(name: str) -> list[str]:
    if name == "us300":
        return json.loads(
            (ROOT / "data" / "market" / "panel" / "us300_tickers.json").read_text()
        )
    return WIDER_STOCKS if name == "wider" else EXPANDED_UNIVERSE


def packed(panels, dates, symbols):
    blocks = [feature_matrix(panels, d, symbols) for d in dates]
    x = np.vstack(blocks)
    sizes = [len(symbols)] * len(dates)
    return x, sizes


def teacher_labels(panels, dates, symbols, top_n):
    y = np.zeros((len(dates), len(symbols)), dtype=int)
    ret12 = panels["ret_12"]
    for i, d in enumerate(dates):
        chosen = set(ret12.loc[d].nlargest(top_n).index)
        for j, s in enumerate(symbols):
            if s in chosen:
                y[i, j] = 1
    return y.ravel()


def forward_labels(adjusted_open, dates, symbols):
    fwd = (adjusted_open.shift(-2) / adjusted_open.shift(-1) - 1.0).loc[dates, symbols]
    ranks = fwd.rank(axis=1, pct=True).fillna(0.5)
    return ranks.to_numpy().ravel()


def weights_from_scores(scores, dates, symbols, top_n):
    rows = np.vstack(scores)
    out = pd.DataFrame(0.0, index=dates, columns=symbols)
    for i, d in enumerate(dates):
        chosen = np.argsort(-rows[i], kind="stable")[:top_n]
        out.loc[d, [symbols[k] for k in chosen]] = 1.0 / top_n
    return out


def eval_scores(scores, dates, symbols, adjusted_open, top_n, cost_bps):
    w = weights_from_scores(scores, dates, symbols, top_n)
    summary, net = evaluate(w, adjusted_open, str(dates[0].date()), str(dates[-1].date()), cost_bps)
    return summary, net


def mlp_scores(artifact_path: Path, x: np.ndarray) -> np.ndarray:
    a = json.loads(Path(artifact_path).read_text())
    mean = np.array(a["feature_mean"])
    std = np.array(a["feature_std"])
    z = (x - mean) / std
    st = {k: np.array(v) for k, v in a["state"].items()}
    h = np.tanh(z @ st["net.0.weight"].T + st["net.0.bias"])
    h = np.tanh(h @ st["net.2.weight"].T + st["net.2.bias"])
    return (h @ st["net.4.weight"].T + st["net.4.bias"]).ravel()


def split_list(x, sizes):
    out, pos = [], 0
    for n in sizes:
        out.append(x[pos : pos + n])
        pos += n
    return out


def run_lgbm(x_tr, y_tr, sizes, x_val, x_test, symbols, val_dates, test_dates, args):
    import lightgbm as lgb

    teacher = args.target == "teacher"
    if teacher:
        ds = lgb.Dataset(x_tr, label=y_tr, group=sizes, free_raw_data=False)
    else:
        ds = lgb.Dataset(x_tr, label=y_tr, free_raw_data=False)
    configs = [
        {"num_leaves": leaves, "learning_rate": lr, "min_child_samples": 20}
        for leaves in (7, 15, 31)
        for lr in (0.03, 0.05)
    ]
    results = []
    for cfg in configs:
        params = {
            "objective": "lambdarank" if teacher else "regression",
            "verbose": -1,
            "num_threads": 4,
            "seed": args.seed,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            **cfg,
        }
        if teacher:
            params["metric"] = "ndcg"
            params["ndcg_eval_at"] = [args.top_n]
        booster = lgb.train(params, ds, num_boost_round=400)
        for k in (25, 50, 100, 200, 300, 400):
            sc = split_list(booster.predict(x_val, num_iteration=k), [len(symbols)] * len(val_dates))
            summary, _ = eval_scores(sc, val_dates, symbols, args.adjusted_open, args.top_n, args.cost_bps)
            results.append((float(summary["sharpe"]), {**cfg, "iterations": k}, booster, summary))
    results.sort(key=lambda r: -r[0])
    best = results[0]
    best_val = best[3]
    best_cfg = best[1]
    sc_test = split_list(best[2].predict(x_test, num_iteration=best_cfg["iterations"]), [len(symbols)] * len(test_dates))
    test_summary, test_ret = eval_scores(sc_test, test_dates, symbols, args.adjusted_open, args.top_n, args.cost_bps)
    return {
        "family": "lightgbm",
        "best_cfg": best_cfg,
        "val": best_val,
        "test": test_summary,
        "test_ret": test_ret,
        "top_val": [{"sharpe": r[0], "cfg": r[1]} for r in results[:5]],
    }


def run_catboost(x_tr, y_tr, group_tr, x_val, x_test, symbols, val_dates, test_dates, args):
    from catboost import CatBoostRanker, CatBoostRegressor, Pool

    teacher = args.target == "teacher"
    if teacher:
        train_pool = Pool(x_tr, label=y_tr, group_id=group_tr)
        val_pool = Pool(x_val, group_id=np.repeat(np.arange(len(val_dates)), len(symbols)))
    else:
        train_pool = Pool(x_tr, label=y_tr)
        val_pool = Pool(x_val)
    model_cls = CatBoostRanker if teacher else CatBoostRegressor
    loss = "YetiRank" if teacher else "RMSE"
    configs = [
        {"depth": depth, "learning_rate": lr}
        for depth in (3, 4, 6)
        for lr in (0.03, 0.05)
    ]
    results = []
    for cfg in configs:
        model = model_cls(
            loss_function=loss,
            iterations=400,
            random_seed=args.seed,
            verbose=False,
            thread_count=4,
            **cfg,
        )
        model.fit(train_pool)
        for k in (25, 50, 100, 200, 300, 400):
            sc = split_list(
                model.predict(val_pool, ntree_start=0, ntree_end=k),
                [len(symbols)] * len(val_dates),
            )
            summary, _ = eval_scores(sc, val_dates, symbols, args.adjusted_open, args.top_n, args.cost_bps)
            results.append((float(summary["sharpe"]), {**cfg, "iterations": k}, model, summary))
    results.sort(key=lambda r: -r[0])
    best = results[0]
    best_val = best[3]
    best_cfg = best[1]
    sc_test = split_list(
        best[2].predict(x_test, ntree_start=0, ntree_end=best_cfg["iterations"]),
        [len(symbols)] * len(test_dates),
    )
    test_summary, test_ret = eval_scores(sc_test, test_dates, symbols, args.adjusted_open, args.top_n, args.cost_bps)
    return {
        "family": "catboost",
        "best_cfg": best_cfg,
        "val": best_val,
        "test": test_summary,
        "test_ret": test_ret,
        "top_val": [{"sharpe": r[0], "cfg": r[1]} for r in results[:5]],
    }


def zscore_rows(scores):
    out = []
    for s in scores:
        s = np.asarray(s, dtype=float)
        sd = s.std()
        out.append((s - s.mean()) / (sd if sd > 1e-9 else 1.0))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=("base", "wider", "us300"), default="wider")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--cost-bps", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", default="lightgbm,catboost")
    parser.add_argument("--target", choices=("teacher", "forward"), default="teacher")
    args = parser.parse_args()

    universe = universe_symbols(args.universe)
    adj, adjusted_open = load_panel_prices(universe)
    args.adjusted_open = adjusted_open
    symbols = list(adj.columns)
    panels = build_panels(adj)
    dates = valid_dates(panels, adj.index)
    split_dates = {
        k: [d for d in dates if pd.Timestamp(a) <= d <= pd.Timestamp(b)]
        for k, (a, b) in SPLITS.items()
    }
    print(
        f"universe={args.universe} symbols={len(symbols)} "
        f"dates train={len(split_dates['train'])} val={len(split_dates['val'])} test={len(split_dates['test'])}"
    )
    x_tr, sizes = packed(panels, split_dates["train"], symbols)
    if args.target == "teacher":
        y_tr = teacher_labels(panels, split_dates["train"], symbols, args.top_n)
    else:
        # Drop the last two train dates so forward-return labels stay inside train.
        train_dates = split_dates["train"][:-2]
        x_tr, sizes = packed(panels, train_dates, symbols)
        y_tr = forward_labels(adjusted_open, train_dates, symbols)
        print(f"forward target: using {len(train_dates)} train dates")
    group_tr = np.repeat(np.arange(len(split_dates["train"])), len(symbols))
    x_val, _ = packed(panels, split_dates["val"], symbols)
    x_test, _ = packed(panels, split_dates["test"], symbols)

    artifact_name = {"wider": "wide", "us300": "us300", "base": ""}.get(args.universe, args.universe)
    artifact = ROOT / "weights" / (
        "stock_momentum_policy.json" if args.universe == "base" else f"stock_momentum_policy_{artifact_name}.json"
    )
    baselines = {}
    if artifact.exists():
        for split in ("val", "test"):
            ds = split_dates[split]
            x = x_val if split == "val" else x_test
            sc = split_list(mlp_scores(artifact, x), [len(symbols)] * len(ds))
            summary, ret = eval_scores(sc, ds, symbols, adjusted_open, args.top_n, args.cost_bps)
            baselines[split] = {"scores": sc, "summary": summary, "ret": ret}
        print(
            f"torch artifact ({artifact.name}): "
            f"valSharpe={baselines['val']['summary']['sharpe']:.3f} "
            f"testSharpe={baselines['test']['summary']['sharpe']:.3f} "
            f"testCAGR={baselines['test']['summary']['cagr']*100:.2f}% "
            f"testDD={baselines['test']['summary']['max_drawdown']*100:.1f}%"
        )
        print_summary("torch artifact test", baselines["test"]["summary"], baselines["test"]["ret"])

    # Teacher baseline on val/test.
    for split in ("val", "test"):
        ds = split_dates[split]
        w = pd.DataFrame(0.0, index=adj.index, columns=symbols)
        for d in ds:
            for s in panels["ret_12"].loc[d].nlargest(args.top_n).index:
                w.loc[d, s] = 1.0 / args.top_n
        summary, _ = evaluate(w, adjusted_open, str(ds[0].date()), str(ds[-1].date()), args.cost_bps)
        print(
            f"teacher {split}: sharpe={summary['sharpe']:.3f} cagr={summary['cagr']*100:.2f}% "
            f"dd={summary['max_drawdown']*100:.1f}%"
        )

    results = {}
    if "lightgbm" in args.models:
        r = run_lgbm(x_tr, y_tr, sizes, x_val, x_test, symbols, split_dates["val"], split_dates["test"], args)
        results["lightgbm"] = r
    if "catboost" in args.models:
        r = run_catboost(x_tr, y_tr, group_tr, x_val, x_test, symbols, split_dates["val"], split_dates["test"], args)
        results["catboost"] = r

    for name, r in results.items():
        print(
            f"\n{name}: best_val={r['val']['sharpe']:.3f} cfg={r['best_cfg']}"
        )
        print("top val:", [(round(t["sharpe"], 3), t["cfg"]) for t in r["top_val"]])
        print_summary(f"{name} test", r["test"], r["test_ret"])

    out_dir = ROOT / "data" / "market" / "panel"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"gbdt_ranker_{args.universe}_{args.target}.json"
    payload = {
        k: {
            "best_cfg": v["best_cfg"],
            "val": {kk: float(vv) for kk, vv in v["val"].items() if isinstance(vv, (int, float))},
            "test": {kk: float(vv) for kk, vv in v["test"].items() if isinstance(vv, (int, float))},
            "top_val": v["top_val"],
        }
        for k, v in results.items()
    }
    if baselines:
        payload["torch_artifact"] = {
            s: {kk: float(vv) for kk, vv in baselines[s]["summary"].items() if isinstance(vv, (int, float))}
            for s in baselines
        }
    summary_path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {summary_path}")


if __name__ == "__main__":
    main()
