"""Validation battery for the Polymarket teacher / MAPPO actor.

Answers whether the edge is real before adding features:
1. Per-market returns clustered by event (cluster bootstrap CI, not overlapping
   batch draws).
2. Cost stress: half-spread x fee grid, with the teacher's edge measured net of
   the spread it faces.
3. Edge-threshold sensitivity (a real edge should be a plateau, not a spike).
4. Walk-forward: refit the isotonic calibration each quarter on data resolved
   before that quarter and score the quarter out of sample.

Usage:
  python3 rps-market/rl/validate_polymarket.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from market_env import RewardConfig  # noqa: E402
from polymarket_env import (  # noqa: E402
    OBS_DIM,
    OP_BUY_NO,
    OP_BUY_YES,
    OP_WAIT,
    PolymarketConfig,
    PolymarketEnv,
    fit_isotonic_calibration,
    flat_action,
    teacher_action,
)
from train_polymarket_mappo import (  # noqa: E402
    PolicyActor,
    deterministic_action,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, "data", "market", "polymarket", "markets.json")
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "polymarket_mappo.json")
DEFAULT_OUT = os.path.join(ROOT, "data", "market", "polymarket", "validation_report.json")

BASE_TEACHER = {
    "edge": 0.09,
    "half_spread": 0.01,
    "exit_edge": 0.02,
    "max_stake": 0.3,
    "kelly_fraction": 0.5,
}
OP_NAMES = {0: "wait", 1: "buy_yes", 2: "buy_no", 3: "sell_yes", 4: "sell_no"}


def load_actor(path: str) -> PolicyActor:
    with open(path) as handle:
        payload = json.load(handle)
    actor = PolicyActor(OBS_DIM, int(payload["hidden"]))

    def set_linear(module: torch.nn.Linear, weights: list, bias: list) -> None:
        module.weight.data.copy_(torch.tensor(weights, dtype=torch.float32))
        module.bias.data.copy_(torch.tensor(bias, dtype=torch.float32))

    set_linear(actor.fc1, payload["w1"], payload["b1"])
    set_linear(actor.fc2, payload["w2"], payload["b2"])
    set_linear(actor.op, payload["wop"], payload["bop"])
    set_linear(actor.stake, payload["ws"], payload["bs"])
    actor.eval()
    return actor


def quarter_key(ts: float) -> str:
    dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    return f"{dt.year}Q{(dt.month - 1) // 3 + 1}"


def quarter_start_ts(ts: float) -> float:
    dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    month = ((dt.month - 1) // 3) * 3 + 1
    start = datetime.datetime(dt.year, month, 1, tzinfo=datetime.timezone.utc)
    return start.timestamp()


def per_market_config(
    half_spread: float = 0.01, fee_bps: float = 0.0
) -> PolymarketConfig:
    return PolymarketConfig(
        seats=2,
        batch_markets=1,
        half_spread=half_spread,
        impact_coef=0.01,
        fee_bps=fee_bps,
        reward=RewardConfig(),
    )


def run_per_market(
    actor: PolicyActor | None,
    markets: list[dict],
    config: PolymarketConfig,
    calibration,
    teacher: dict,
    policy: str = "teacher",
    capture_trades: bool = False,
) -> list[dict]:
    """One independent episode per market; returns per-market seat-averaged logs."""
    env = PolymarketEnv(markets, config, seed=0)
    records: list[dict] = []
    for index, market in enumerate(markets):
        state = env.reset(market_index=index)
        while not state["done"]:
            actions = []
            for agent in state["agents"]:
                if policy == "teacher":
                    actions.append(teacher_action(agent["vector"], calibration, **teacher))
                elif policy == "no_trade":
                    actions.append(flat_action(OP_WAIT, 0))
                else:
                    assert actor is not None
                    actions.append(deterministic_action(actor, agent))
            state = env.step(actions)
        wealth = env.episode_wealth()
        logs = [math.log(max(value, 1e-6)) for value in wealth]
        record = {
            "market": index,
            "id": market.get("id"),
            "event": market.get("eventSlug") or market.get("id"),
            "outcome": float(market.get("outcome", 0)),
            "ret": float(np.mean(wealth) - 1.0),
            "log": float(np.mean(logs)),
            "traded": env.trades_total > 0,
            "n_trades": env.trades_total,
        }
        if capture_trades:
            record["trades"] = [dict(entry) for entry in env.trade_log]
        records.append(record)
    return records


def cluster_bootstrap(
    records: list[dict], value: str = "log", n_boot: int = 2000, seed: int = 0
) -> dict:
    """Resample event clusters, not markets, so correlated siblings count once."""
    clusters: dict[str, list[float]] = {}
    for record in records:
        clusters.setdefault(str(record["event"]), []).append(float(record[value]))
    keys = list(clusters)
    sums = np.array([sum(clusters[key]) for key in keys], dtype=float)
    counts = np.array([len(clusters[key]) for key in keys], dtype=float)
    total = float(counts.sum())
    if total <= 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "cluster_se": 0.0, "n_clusters": 0}
    point = float(sums.sum() / total)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": point,
        "ci95": [float(lo), float(hi)],
        "cluster_se": float(means.std(ddof=1)),
        "n_clusters": len(keys),
    }


def summarize_records(
    records: list[dict], n_boot: int = 2000, seed: int = 0, cluster_key: str = "log"
) -> dict:
    if not records:
        return {"n_markets": 0}
    logs = np.array([r["log"] for r in records], dtype=float)
    rets = np.array([r["ret"] for r in records], dtype=float)
    boot_log = cluster_bootstrap(records, "log", n_boot, seed)
    boot_ret = cluster_bootstrap(records, "ret", n_boot, seed + 1)
    return {
        "n_markets": len(records),
        "n_clusters": boot_log["n_clusters"],
        "traded_frac": float(np.mean([r["traded"] for r in records])),
        "win_rate": float(np.mean(rets > 0.0)),
        "mean_ret": float(rets.mean()),
        "median_ret": float(np.median(rets)),
        "mean_log": float(logs.mean()),
        "mean_log_ci95": boot_log["ci95"],
        "cluster_se_log": boot_log["cluster_se"],
        "cluster_t": (float(logs.mean()) / boot_log["cluster_se"])
        if boot_log["cluster_se"] > 0
        else 0.0,
        "mean_ret_ci95": boot_ret["ci95"],
        "naive_t_log": float(logs.mean() / (logs.std(ddof=1) / math.sqrt(len(logs))))
        if len(logs) > 1 and logs.std(ddof=1) > 0
        else 0.0,
    }


def format_stats(label: str, stats: dict) -> str:
    if not stats.get("n_markets"):
        return f"{label}: empty"
    lo, hi = stats["mean_log_ci95"]
    return (
        f"{label}: n={stats['n_markets']} clusters={stats['n_clusters']} "
        f"traded={stats['traded_frac']:.0%} win={stats['win_rate']:.1%} "
        f"mean={stats['mean_ret']:+.2%} med={stats['median_ret']:+.2%} "
        f"meanlog={stats['mean_log']:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] "
        f"cluster_t={stats['cluster_t']:.2f} naive_t={stats['naive_t_log']:.2f}"
    )


def walk_forward_splits(
    markets: list[dict], min_train: int = 120, min_test: int = 20
) -> list[dict]:
    ordered = sorted(markets, key=lambda market: market["history"][-1][0])
    quarters: dict[str, list[dict]] = {}
    for market in ordered:
        quarters.setdefault(quarter_key(market["history"][-1][0]), []).append(market)
    splits = []
    for key in sorted(quarters):
        first_ts = quarters[key][0]["history"][-1][0]
        start = quarter_start_ts(first_ts)
        train = [market for market in ordered if market["history"][-1][0] < start]
        test = quarters[key]
        if len(train) >= min_train and len(test) >= min_test:
            splits.append({"quarter": key, "train": train, "test": test})
    return splits


def breakdown(records: list[dict]) -> list[dict]:
    """Entry diagnostics: realized YES frequency vs the price paid."""
    rows: dict[tuple, dict] = {}
    op_counts: dict[str, int] = {}
    for record in records:
        outcome = record["outcome"]
        for trade in record.get("trades", []):
            op = int(trade["op"])
            op_counts[OP_NAMES[op]] = op_counts.get(OP_NAMES[op], 0) + 1
            if op not in (OP_BUY_YES, OP_BUY_NO):
                continue
            price = float(trade["price"])
            side = "yes" if op == OP_BUY_YES else "no"
            bucket = min(9, max(0, int(price * 10)))
            bucket_key = f"p[{bucket / 10:.1f},{(bucket + 1) / 10:.1f})"
            key = (side, bucket_key)
            entry = rows.setdefault(key, {"n": 0, "entry_price": 0.0, "win": 0.0})
            entry["n"] += 1
            if side == "yes":
                entry["entry_price"] += price
                entry["win"] += outcome
            else:
                entry["entry_price"] += 1.0 - price
                entry["win"] += 1.0 - outcome
    out = []
    for (side, bucket_key), entry in sorted(rows.items()):
        n = entry["n"]
        avg_cost = entry["entry_price"] / n
        win_rate = entry["win"] / n
        out.append(
            {
                "side": side,
                "bucket": bucket_key,
                "n_entries": n,
                "avg_entry_price": avg_cost,
                "realized_win_rate": win_rate,
                "raw_edge": win_rate - avg_cost,
            }
        )
    return [{"op_counts": op_counts}, *out]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--min-train", type=int, default=120)
    parser.add_argument("--min-test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(1)
    started = time.time()
    with open(args.data) as handle:
        all_markets = json.load(handle)
    all_markets.sort(key=lambda market: market["history"][-1][0])
    total = len(all_markets)
    train = all_markets[: int(total * 0.6)]
    val = all_markets[int(total * 0.6) : int(total * 0.8)]
    test = all_markets[int(total * 0.8) :]
    calibration = fit_isotonic_calibration(train, blend=0.5, shrink=0.5)
    report: dict = {
        "data": {
            "markets": total,
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "first": quarter_key(train[0]["history"][-1][0]),
            "last": quarter_key(test[-1]["history"][-1][0]),
        },
        "teacher": dict(BASE_TEACHER),
    }
    print(f"data markets={total} train={len(train)} val={len(val)} test={len(test)}", flush=True)

    base_cfg = per_market_config(0.01, 0.0)
    print("\n== 1. Per-market stats (cluster bootstrap by event) ==")
    for split_name, markets in [("val", val), ("test", test)]:
        for policy in ["teacher", "no_trade"]:
            recs = run_per_market(None, markets, base_cfg, calibration, BASE_TEACHER, policy)
            stats = summarize_records(recs, args.boot, args.seed)
            report[f"{split_name}_{policy}"] = stats
            print(format_stats(f"{split_name} {policy}", stats), flush=True)
        if os.path.exists(args.weights):
            actor = load_actor(args.weights)
            recs = run_per_market(actor, markets, base_cfg, calibration, BASE_TEACHER, "actor")
            stats = summarize_records(recs, args.boot, args.seed)
            report[f"{split_name}_actor"] = stats
            print(format_stats(f"{split_name} actor", stats), flush=True)

    print("\n== 2. Cost stress (teacher, per-market test) ==")
    cost_rows = []
    spread_grid = [0.005, 0.01, 0.015, 0.02, 0.03]
    fee_grid = [0.0, 50.0, 100.0]
    for half_spread in spread_grid:
        for fee_bps in fee_grid:
            cfg = per_market_config(half_spread, fee_bps)
            teacher = {**BASE_TEACHER, "half_spread": half_spread}
            recs = run_per_market(None, test, cfg, calibration, teacher, "teacher")
            stats = summarize_records(recs, 500, args.seed)
            row = {
                "half_spread": half_spread,
                "fee_bps": fee_bps,
                "traded_frac": stats["traded_frac"],
                "mean_ret": stats["mean_ret"],
                "mean_log": stats["mean_log"],
                "ci95": stats["mean_log_ci95"],
                "cluster_t": stats["cluster_t"],
            }
            cost_rows.append(row)
            print(
                f"  spread={half_spread:.3f} fee={fee_bps:5.0f}bps "
                f"traded={stats['traded_frac']:.0%} mean={stats['mean_ret']:+.2%} "
                f"meanlog={stats['mean_log']:+.4f} "
                f"CI95=[{stats['mean_log_ci95'][0]:+.4f},{stats['mean_log_ci95'][1]:+.4f}] "
                f"t={stats['cluster_t']:.2f}",
                flush=True,
            )
    report["cost_stress"] = cost_rows
    zero_spread = [
        row
        for row in cost_rows
        if row["fee_bps"] == 0.0 and row["mean_log"] > 0.0
    ]
    report["break_even_spread_fee0"] = (
        max(row["half_spread"] for row in zero_spread) if zero_spread else None
    )

    print("\n== 3. Edge-threshold sensitivity (base costs) ==")
    edge_rows = []
    for edge in [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11]:
        teacher = {**BASE_TEACHER, "edge": edge}
        for split_name, markets in [("val", val), ("test", test)]:
            recs = run_per_market(None, markets, base_cfg, calibration, teacher, "teacher")
            stats = summarize_records(recs, 500, args.seed)
            row = {
                "edge": edge,
                "split": split_name,
                "traded_frac": stats["traded_frac"],
                "mean_ret": stats["mean_ret"],
                "mean_log": stats["mean_log"],
                "ci95": stats["mean_log_ci95"],
            }
            edge_rows.append(row)
            print(
                f"  edge={edge:.2f} {split_name:4s} traded={stats['traded_frac']:.0%} "
                f"mean={stats['mean_ret']:+.2%} meanlog={stats['mean_log']:+.4f}",
                flush=True,
            )
    report["edge_sensitivity"] = edge_rows

    print("\n== 4. Walk-forward quarterly (expanding train, refit isotonic) ==")
    wf_rows = []
    pooled: list[dict] = []
    for split in walk_forward_splits(all_markets, args.min_train, args.min_test):
        calib = fit_isotonic_calibration(split["train"], blend=0.5, shrink=0.5)
        recs = run_per_market(
            None, split["test"], base_cfg, calib, BASE_TEACHER, "teacher", capture_trades=True
        )
        for record in recs:
            record["quarter"] = split["quarter"]
        pooled.extend(recs)
        stats = summarize_records(recs, 500, args.seed)
        yes_rate = float(np.mean([market["outcome"] for market in split["test"]]))
        row = {
            "quarter": split["quarter"],
            "n_train": len(split["train"]),
            "n_test": len(split["test"]),
            "yes_rate": yes_rate,
            "traded_frac": stats["traded_frac"],
            "mean_ret": stats["mean_ret"],
            "mean_log": stats["mean_log"],
            "ci95": stats["mean_log_ci95"],
            "cluster_t": stats["cluster_t"],
        }
        wf_rows.append(row)
        print(
            f"  {split['quarter']} train={len(split['train']):4d} test={len(split['test']):3d} "
            f"yes={yes_rate:.2f} traded={stats['traded_frac']:.0%} "
            f"mean={stats['mean_ret']:+.2%} meanlog={stats['mean_log']:+.4f} "
            f"CI95=[{stats['mean_log_ci95'][0]:+.4f},{stats['mean_log_ci95'][1]:+.4f}] "
            f"t={stats['cluster_t']:.2f}",
            flush=True,
        )
    report["walk_forward"] = wf_rows
    if pooled:
        pooled_stats = summarize_records(pooled, args.boot, args.seed)
        report["walk_forward_pooled"] = pooled_stats
        positive_quarters = sum(1 for row in wf_rows if row["mean_log"] > 0.0)
        report["walk_forward_positive_quarters"] = positive_quarters
        print(
            format_stats(
                f"pooled OOS ({positive_quarters}/{len(wf_rows)} quarters positive)",
                pooled_stats,
            ),
            flush=True,
        )

    print("\n== 5. Teacher entry breakdown on test (two seats, after costs) ==")
    test_recs_trades = run_per_market(
        None, test, base_cfg, calibration, BASE_TEACHER, "teacher", capture_trades=True
    )
    breakdown_rows = breakdown(test_recs_trades)
    report["test_breakdown"] = breakdown_rows
    print(f"  op counts: {breakdown_rows[0]['op_counts']}", flush=True)
    for row in breakdown_rows[1:]:
        print(
            f"  {row['side']:3s} {row['bucket']} n={row['n_entries']:3d} "
            f"cost={row['avg_entry_price']:.3f} win={row['realized_win_rate']:.2f} "
            f"raw_edge={row['raw_edge']:+.3f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nsaved {args.out} elapsed={time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
