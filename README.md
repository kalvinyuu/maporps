# maporps

A multi-branch research system for multi-agent reinforcement learning
(MAPPO, PPO, DAgger, behavior cloning), probability calibration, and
risk-aware control. Branches: **Math / Stats**, **RPS**, **Finance**,
**Gambling**, **Simulations**, and **Coding**. Methods transfer between
branches under explicit out-of-sample gates; strategies stay local.

Built for reproducible experiments, independent verification, and an honest
record of rejected strategies. See [Architecture](docs/ARCHITECTURE.md) and
[Research Roles](docs/ROLES.md).

> **Research and paper only.** No live capital, no brokerage connectivity, and
> no deployable trading alpha is claimed. Several experiments exist to show a
> negative result; see [Strategy Graveyard](reports/strategy_graveyard.md).

## What's here

| Path | Description |
| --- | --- |
| `rl/` | 141 Python modules: environments, trainers, backtests, paper rebalance runners, risk engine, analyst agent, and unit tests. |
| `reports/` | Generated research artifacts: 10-year commodity backtest SQLite, self-audit, strategy graveyard, daily analyst brief, unified model report, and static Market Lab dashboard. |
| `docs/` | Architecture, research roles, named agents, execution paper, and reproduced benchmark log. |
| `branches/` | Per-branch inventories (starting with Math / Stats). |
| `transfer-ledger.json` | Provenance and verdict for every cross-branch method transfer. |
| `LICENSE` | MIT. |

Note: model weights and raw captured market data are **not** included in this
repository. The training scripts write checkpoints to a local `weights/`
directory; data captures live under `data/`.

## Research areas

- **RPS arena RL** — factorized `op × contract × stake` actor, CTDE MAPPO with
  centralized critic and risk-aware reward (downside/CVaR/ruin penalties),
  heuristic BC warm start, and hard-difficulty DAgger fine-tuning.
- **Systematic market signals** — 24-month long/flat commodity breakout with
  inverse-vol / risk-parity weighting and 20% vol target, point-in-time (PIT)
  S&P 500 stock momentum ranker, and monthly paper rebalance ledgers with
  next-open fills and explicit costs.
- **Multi-agent allocation** — regime-feature MAPPO sleeve allocator,
  GRU-memory residual teacher allocator with difference rewards, and a
  walk-forward risk overlay with guardrail intervention logging.
- **Non-trading control demos** — the same MAPPO stack applied to email send
  pacing (`pigeon`), shared-budget agent-task scheduling, and simulated
  matched-betting / pre-race exchange environments.
- **Execution research** — forward-captured public CLOB book snapshots,
  immediate/TWAP/limit replay baselines, and a shadow-execution simulator
  (see [Execution Paper](docs/execution-paper.md)).

## Headline results

From `reports/dashboard.json` and `reports/audit.json`:

| Series | CAGR | Sharpe | Max DD | Vol |
| --- | ---: | ---: | ---: | ---: |
| Commodity breakout 24m | 29.4% | 1.22 | -22.6% | 23.6% |
| MAPPO full (walk-forward) | 13.4% | 0.88 | -13.3% | 15.9% |
| MAPPO test | 19.4% | 1.16 | -10.9% | 16.6% |

**Self-audit:** survivorship bias was caught and quantified — current S&P 500
top-20 momentum reports 36.5% CAGR, which collapses to 13.0% under historical
point-in-time membership (a 23.5pp gap). The oversized equity momentum result
was rejected, along with 5 other strategies; only the commodity breakout 24m
passed all OOS promotion gates.

**RPS arena (100 seeds, 10 rounds/game):** MAPPO leads easy median PnL (4,785c)
by only +29c over BC; DAgger leads medium (4,197c); the heuristic leads hard
(4,429c) with the best downside profile. See `docs/execution-log.md` for the
reproduced benchmark tables and caveats.

**RPS-to-market transfer:** RPS trunk pretraining gives a small futures-only
lift (test AUC 0.551 vs 0.541 random init; Sharpe 1.08 vs 1.02), but external
ETF promotion gates failed and the trunk was **not** promoted into the active
market signal. See `reports/unified_market_model.md`.

## Quick start

Requires Python 3.10+ with standard scientific libraries (`numpy`, `pandas` are
used by several research scripts). Run from the repo root:

```sh
# Math / Stats branch tests (numpy + stdlib only)
python3 -m unittest discover -s rl -p 'test_stats_methods.py'

# All included unit tests
python3 -m unittest discover -s rl -p 'test_*.py'

# Backtest the active commodity breakout signal
python3 rl/backtest_market.py --source fred-monthly --strategy walk-forward --eval-start 1997-01-01

# Inspect the 10-year commodity research database
python3 rl/export_research_sqlite.py

# Train a factorized MAPPO arena actor (writes to ./weights/)
python3 rl/train_mappo.py --updates 20 --steps 128 --vec-envs 16 \
  --difficulties medium,hard,easy,medium,hard --learners 2 --teachers 1 \
  --eval-games 10 --anchor-coef 0.3 --downside-coef 0.5 --ruin-penalty 2 \
  --lr 1e-4 --out weights/mappo_policy.json

# Rebuild analyst brief, audit, strategy graveyard and static dashboard
python3 rl/build_dashboard.py
```

Scripts that train arena policies spawn a local JSON-lines env server backed by
the deterministic RPS market engine; they expect that engine to be available
in the parent workspace (`rps/src/engine/market/`). Market-data backtests run
standalone on local CSVs or public FRED/Yahoo/StockAnalysis sources.

## Reports & docs

- [Daily Analyst Brief](reports/daily_brief.md) — regime, book, guardrail interventions, plain-English trade reasons.
- [Self-Audit](reports/audit.json) — survivorship-bias gap, promotion gates, graveyard.
- [Strategy Graveyard](reports/strategy_graveyard.md) — rejected strategies and the evidence against them.
- [Unified Market Model](reports/unified_market_model.md) — active signal, promotion gates, RPS transfer ablation.
- [Commodity Breakout 10Y](reports/commodity_breakout_10y.md) — SQLite schema, panels, and example queries.
- [Market Lab Dashboard](reports/dashboard.html) — static HTML overview of the book, risk overlay, and audit.
- [Architecture](docs/ARCHITECTURE.md) — shared core, six specialist branches, controlled method transfer, evaluation gate.
- [Research Roles](docs/ROLES.md) — Researcher, Teacher, Verifier, Auditor, Publisher, Human; RPS persona mapping.
- [Named Agents](docs/AGENTS.md) — Ada, Bayes, Kelly, Nash, Vega: real utility functions, role bindings, and 100-seed baseline.
- [Math / Stats Branch](branches/math-stats.md) — numpy-only evaluation methods and its five named core agents (Ezra, Maya, Milo, Amina, Zara).
- [Transfer Ledger](transfer-ledger.json) — accepted and rejected cross-branch transfers with evidence.
- [RPS → Simulations Verification](experiments/rps-to-simulations/report.md) — full role-loop run; pacing accepted, scheduling rejected on multi-seed reproduction.
- [Execution Paper](docs/execution-paper.md) — sim-to-real execution thesis, reproduced benchmarks, and planned real-world tests.
- [Execution Log](docs/execution-log.md) — 2026-12-26 experiment log and microstructure capture notes.

## License

MIT — see [LICENSE](LICENSE).
