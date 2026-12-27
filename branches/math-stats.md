# Branch: Math / Stats

**Role in maporps:** method supplier and evaluation gate for every other
branch. Answers *"is this finding real?"* — never *"what action to take?"*.

**Constraint:** numpy + Python stdlib only. No torch, no domain imports, no
learned parameters. Every method is unit-tested in `rl/test_stats_methods.py`.

## Shared module: `rl/stats_methods.py`

| Function | Purpose | Consumers |
| --- | --- | --- |
| `summarize` | n, mean, median, std, min, max | Publisher, Verifier |
| `bootstrap_ci` | seeded percentile CI for mean/median | Publisher, Verifier |
| `seed_gate` | fraction of training seeds beating a fixed baseline; accept/reject | Verifier, Auditor (see `experiments/rps-to-simulations/gate.json`) |
| `survivorship_gap` | CAGR gap in pp between biased and point-in-time panels | Auditor |
| `calibration` | logloss, Brier, ECE | Gambling, RPS probability transfer |
| `tail_risk` | p10, CVaR, worst | Finance, Nash-style auditing |
| `monte_carlo` | seeded resampling distribution + CI + P(positive) | Researcher, Auditor, stress tests |

## Named core agents (`rl/branch_agents.py`)

Five arbitrary modern names sampled deterministically on 2026-12-27
(`random.Random("maporps-2026-12-27").sample(...)`), each bound to a role,
an RPS persona temperament from [docs/AGENTS.md](../docs/AGENTS.md), and a
concrete `stats_methods.py` tool. Callable via `run(name, experiment)`.

| Agent | Role | Persona temperament | Tool |
| --- | --- | --- | --- |
| **Ezra** | Auditor | Nash (variance penalty) | `survivorship_gap` + `tail_risk` → `reject` |
| **Maya** | Verifier | Bayes (confidence sharpening) | `seed_gate` |
| **Milo** | Teacher | Kelly (log growth) | `bootstrap_ci` + `monte_carlo` |
| **Amina** | Researcher | Vega (variance seeking) | `calibration` |
| **Zara** | Publisher | Ada (expected value) | verdict + evidence + limitations |

Tests in `rl/test_branch_agents.py` include Maya reproducing the real
scheduler (2/5 reject) and pacing (5/5 pass) verdicts, and Ezra reproducing the
23.5pp survivorship gap.

## Existing scattered methods in `rl/`

| File | Method | Status |
| --- | --- | --- |
| `research_stock_robustness.py` | weighting/regime/sector/cost grids, bootstrap CI | domain-specific; candidate for consolidation |
| `research_commodity_robustness.py` | parameter/cost/random-subset/ETF-survivorship/FRED audit | domain-specific |
| `random_stress_test.py` | random historical window + random ETF subset | Monte Carlo precursor |
| `risk_engine.py` | vol, CVaR, drawdown, concentration caps | risk guardrails, stays in Finance |
| `real_models.py` | logloss / Brier vs market odds | calibration reference |
| `research_point_in_time.py` | survivorship-bias measurement | produced the 23.5pp audit catch |
| `build_dashboard.py` | self-audit gates, strategy graveyard, daily brief | publisher pipeline |

## Acceptance rule for new methods

1. Pure numpy / stdlib, no branch-specific imports.
2. Unit test with hand-checkable inputs or a real experiment verdict.
3. A current Auditor, Verifier, or Teacher caller — no speculative tools.

## Deliberately out of scope (for now)

- **HMM / wavelets / Fourier / symbolic calculus / logic solvers** — modelling
  or general-math tools with no current caller; they belong in a future branch
  experiment with a stated hypothesis, not shared infrastructure.
- **Torch / autodiff** — stays in `rl/rl_common.py` and `rl/train_*.py`.
- **Strategy rules and data fetching** — stay in their own branches.

## Evidence

- `experiments/rps-to-simulations/gate.json` — shared `seed_gate` reproduces
  the 2026-12-27 verdicts: pacing 5/5 pass, scheduler 2/5 fail.
- `reports/audit.json` — 23.5pp survivorship gap, 6 rejected strategies.
- `experiments/named-agents-baseline/arena-100-seeds.txt` — p10 / positive-rate
  tail statistics behind the persona→role mapping.
