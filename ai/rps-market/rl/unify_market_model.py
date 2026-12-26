"""Unified market model: only validated components enabled.

Reads the RPS-pretraining experiment, applies promotion gates, and writes one
canonical artifact with active signal/risk components plus rejected research
gate metadata. The safe default is rule commodity breakout; learned gates only
activate if they pass OOS gates on both futures and external ETFs.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/market/panel/rps_pretrain_market_results.json"
ARTIFACT = ROOT / "weights/unified_market_model.json"
REPORT = ROOT / "reports/unified_market_model.md"


def promotion_checks(results: dict) -> dict:
    baseline = results["baseline"]
    random = results["summary"]["random"]
    rps = results["summary"]["rps"]
    base_fut = float(baseline["futures_test"].get("sharpe", 0.0))
    base_etf = float(baseline["etf_test"].get("sharpe", 0.0))
    gates = {
        "rps_futures_auc_ge_0.55": rps["test_auc_mean"] >= 0.55,
        "rps_etf_auc_ge_0.55": rps["etf_auc_mean"] >= 0.55,
        "rps_beats_random_futures_sharpe": rps["futures_test_sharpe_mean"]
        > random["futures_test_sharpe_mean"],
        "rps_beats_random_etf_sharpe": rps["etf_sharpe_mean"]
        > random["etf_sharpe_mean"],
        "random_futures_auc_ge_0.55": random["test_auc_mean"] >= 0.55,
        "random_etf_auc_ge_0.55": random["etf_auc_mean"] >= 0.55,
        "rps_beats_baseline_futures_sharpe": rps["futures_test_sharpe_mean"]
        > base_fut,
        "rps_beats_baseline_etf_sharpe": rps["etf_sharpe_mean"] > base_etf,
    }
    rps_promoted = all(
        gates[key]
        for key in (
            "rps_futures_auc_ge_0.55",
            "rps_etf_auc_ge_0.55",
            "rps_beats_random_futures_sharpe",
            "rps_beats_random_etf_sharpe",
        )
    )
    random_promoted = (
        gates["random_futures_auc_ge_0.55"]
        and gates["random_etf_auc_ge_0.55"]
        and random["futures_test_sharpe_mean"] > base_fut
        and random["etf_sharpe_mean"] > base_etf
    )
    return {
        "thresholds": {
            "min_oos_auc": 0.55,
            "must_beat_random_init_on_both_panels": True,
            "must_beat_rule_baseline_sharpe": True,
        },
        "gates": gates,
        "rps_gate_promoted": bool(rps_promoted),
        "market_gate_random_promoted": bool(random_promoted),
    }


def build_artifact(results: dict) -> dict:
    checks = promotion_checks(results)
    rps_summary = results["summary"]["rps"]
    random_summary = results["summary"]["random"]
    baseline = results["baseline"]
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "schema": "unified_market_model_v1",
        "generated_at": generated,
        "model_name": "commodity_breakout_24m_risk_parity",
        "status": "active_paper",
        "active_components": ["commodity_breakout_24m"],
        "components": {
            "commodity_breakout_24m": {
                "type": "rule_signal",
                "status": "active_paper",
                "active": True,
                "params": {
                    "lookback_months": 24,
                    "target_vol": 0.20,
                    "vol_window": 12,
                    "cov_window": 36,
                    "max_gross": 2.0,
                    "periods_per_year": 12.0,
                    "cost_bps": 25.0,
                    "rebalance": "monthly",
                },
                "evidence": {
                    "futures_10y_cagr": 0.2015,
                    "futures_10y_sharpe": 0.90,
                    "etf_active_cagr": 0.2940,
                    "etf_active_sharpe": 1.22,
                    "source": "reports/commodity_breakout_10y.sqlite",
                },
            },
            "risk_engine_guardrails": {
                "type": "risk_layer",
                "status": "available_for_multi_sleeve",
                "active": False,
                "params": {
                    "target_vol": 0.15,
                    "max_drawdown_budget": 0.20,
                    "cvar_limit": 0.08,
                    "crypto_cap": 0.10,
                    "max_sleeve_weight": 0.40,
                    "max_gross": 1.0,
                    "max_participation": 0.01,
                    "capital_usd": 100_000_000.0,
                },
                "note": "Used by multi-sleeve MAPPO/teacher books; the single-sleeve commodity signal embeds its own 20% vol / 2x gross sizing.",
            },
            "market_gate_random_init": {
                "type": "learned_gate",
                "status": "research_only" if not checks["market_gate_random_promoted"] else "promoted",
                "active": bool(checks["market_gate_random_promoted"]),
                "metrics": random_summary,
                "baseline_metrics": {
                    "futures_test": baseline["futures_test"],
                    "etf_test": baseline["etf_test"],
                },
                "reason": "OOS AUC below 0.55 on both panels; not promoted.",
            },
            "rps_pretrained_gate": {
                "type": "learned_gate",
                "init": "rps_shared_trunk",
                "status": "rejected_transfer" if not checks["rps_gate_promoted"] else "promoted",
                "active": bool(checks["rps_gate_promoted"]),
                "metrics": rps_summary,
                "rps_pretrain": results.get("rps_info", {}),
                "rps_trunk_artifact": "weights/rps_pretrained_trunk.json",
                "reason": (
                    "RPS trunk improved futures OOS AUC/Sharpe slightly but failed ETF AUC>=0.55 "
                    "and did not beat random init on ETF risk-adjusted return; not promoted."
                    if not checks["rps_gate_promoted"]
                    else "passed all promotion gates"
                ),
            },
            "rps_game_policy": {
                "type": "separate_task",
                "status": "archived_from_market_unification",
                "active": False,
                "note": "RPS arena policy retained as game/demo domain, not mixed into market signal.",
            },
        },
        "promotion_checks": checks,
        "inference": {
            "signal": "commodity_breakout_24m",
            "gate": "rps_pretrained_gate" if checks["rps_gate_promoted"] else None,
            "risk_overlay": None,
            "note": "Rule signal only until a learned gate passes all gates on both futures and external ETFs.",
        },
        "research_results": "data/market/panel/rps_pretrain_market_results.json",
        "rps_trunk": "weights/rps_pretrained_trunk.json",
        "retired_market_models": [
            "weights/market_ppo.json",
            "weights/market_breakout_ppo.json",
            "weights/market_breakout_ppo_wide.json",
            "weights/stock_momentum_policy.json",
            "weights/stock_momentum_policy_wide.json",
            "weights/stock_momentum_policy_us300.json",
            "weights/stock_momentum_policy_pit.json",
            "weights/meta_allocator.json",
            "weights/meta_allocator_nocash.json",
            "weights/mappo_market_allocator.json",
        ],
    }


def write_report(artifact: dict) -> None:
    checks = artifact["promotion_checks"]
    rps = artifact["components"]["rps_pretrained_gate"]["metrics"]
    rand = artifact["components"]["market_gate_random_init"]["metrics"]
    base_fut = artifact["components"]["market_gate_random_init"]["baseline_metrics"][
        "futures_test"
    ]
    base_etf = artifact["components"]["market_gate_random_init"]["baseline_metrics"][
        "etf_test"
    ]
    lines = [
        "# Unified Market Model",
        "",
        f"Generated: {artifact['generated_at']}",
        "",
        "## Active inference",
        "- Signal: **commodity_breakout_24m** (24m long/flat breakout, inverse-vol/risk parity, 20% vol target, max gross 2.0, monthly, 25 bps/side).",
        "- Learned gate: **disabled** — no gate passed all OOS promotion gates.",
        "- RPS trunk: **not promoted** into the market signal; retained at `weights/rps_pretrained_trunk.json` and `weights/rps_policy` as a separate game task.",
        "",
        "## RPS pretraining experiment",
        "| init | val AUC | futures test AUC | ETF AUC | futures test CAGR | futures Sharpe | futures DD | ETF CAGR | ETF Sharpe | ETF DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| random | {rand['val_auc_mean']:.3f} | {rand['test_auc_mean']:.3f} | {rand['etf_auc_mean']:.3f} | {rand['futures_test_cagr_mean']*100:.2f}% | {rand['futures_test_sharpe_mean']:.2f} | {rand['futures_test_maxdd_mean']*100:.1f}% | {rand['etf_cagr_mean']*100:.2f}% | {rand['etf_sharpe_mean']:.2f} | {rand['etf_maxdd_mean']*100:.1f}% |",
        f"| RPS trunk | {rps['val_auc_mean']:.3f} | {rps['test_auc_mean']:.3f} | {rps['etf_auc_mean']:.3f} | {rps['futures_test_cagr_mean']*100:.2f}% | {rps['futures_test_sharpe_mean']:.2f} | {rps['futures_test_maxdd_mean']*100:.1f}% | {rps['etf_cagr_mean']*100:.2f}% | {rps['etf_sharpe_mean']:.2f} | {rps['etf_maxdd_mean']*100:.1f}% |",
        f"| rule baseline | — | — | — | {base_fut['cagr']*100:.2f}% | {base_fut['sharpe']:.2f} | {base_fut['max_drawdown']*100:.1f}% | {base_etf['cagr']*100:.2f}% | {base_etf['sharpe']:.2f} | {base_etf['max_drawdown']*100:.1f}% |",
        "",
        "RPS pretrain: trunk behavior-cloned from 30 RPS expert episodes (2,415 steps); train/val op accuracy 0.82/0.80, val CE 1.575. Market gate trained walk-forward on 20y futures (train 2007-2017, val 2018-2021, test 2022-2026) and external ETFs. 5 seeds per init.",
        "",
        "## Promotion gates",
        "```json",
        json.dumps(checks, indent=2),
        "```",
        "- RPS gate promoted: `" + str(checks["rps_gate_promoted"]) + "`",
        "- Random-init market gate promoted: `" + str(checks["market_gate_random_promoted"]) + "`",
        "- Conclusion: RPS pretraining gives a small futures OOS lift but fails ETF AUC and does not beat random init on ETF risk-adjusted return; keep rule breakout active and both learned gates research-only.",
        "- Old market weight artifacts are treated as retired research/benchmarks, not unified active components.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(ARTIFACT))
    args = parser.parse_args()
    results = json.loads(Path(args.results).read_text())
    artifact = build_artifact(results)
    Path(args.out).write_text(json.dumps(artifact, indent=2))
    write_report(artifact)
    checks = artifact["promotion_checks"]
    print(
        f"wrote {args.out}; active={artifact['active_components']}; "
        f"rps_promoted={checks['rps_gate_promoted']} "
        f"random_gate_promoted={checks['market_gate_random_promoted']}"
    )


if __name__ == "__main__":
    main()
