# maporps Architecture

maporps is a **multi-branch research system**, not one enormous neural network.
The unit of value is a verified, reproducible finding — including failed ones.

## Four layers

| Layer | Responsibility | In this repo |
| --- | --- | --- |
| **1. Shared core** | Reusable learning representations, method primitives, environment protocol, and evaluation ledger. Method-agnostic: PPO, MAPPO, DAgger, BC, and rule-based teachers all plug in. | `rl/rl_common.py` (factorized `op × contract × stake` actor, masked sampling, factor KL, checkpoint export/load), `rl/test_*.py`, `reports/audit.json` |
| **2. Specialist branches** | Independent environments, policies, data, and baselines per domain. No shared mega-network across branches. | `rl/*_env.py`, `rl/train_*.py`, `reports/` |
| **3. Knowledge exchange** | Controlled transfer of **methods** (representations, risk penalties, calibrated estimators, learning algorithms) with explicit provenance. Strategies are not transferred wholesale. | `transfer-ledger.json`, `reports/unified_market_model.md` |
| **4. Evaluation system** | Out-of-sample promotion gates, independent reproduction, bias/leakage audit, and rejection. | `rl/build_dashboard.py`, `rl/risk_engine.py`, `reports/audit.json`, `reports/strategy_graveyard.md` |

**Why not one shared model:** `unified_model_v0` and `unified_model_v1` (pooled
RPS + futures + FRED + PIT stock multi-task training) failed their OOS promotion
gates and remain research-only. The active inference path is a single-domain
commodity breakout signal, with the learned gate disabled. That is empirical
evidence for specialist branches plus controlled transfer.

## Branches

| Branch | What it teaches others | Repo surface |
| --- | --- | --- |
| **Math / Stats** | Probability calibration, estimation, uncertainty quantification, hypothesis testing, bias detection | `rl/real_models.py` (logloss/Brier calibration), `rl/random_stress_test.py`, `rl/research_stock_robustness.py`, `rl/research_commodity_robustness.py`, `rl/risk_engine.py` (vol/CVaR), `reports/audit.json` |
| **RPS** | Opponent modelling, mixed-strategy equilibrium, risk-under-uncertainty, multi-seat coordination, persona-conditioned behaviour | `rl/rl_common.py`, `rl/train_mappo.py`, `rl/train_ppo.py`, `rl/train_dagger.py`, `rl/train_rps_personality.py`, `rl/train_rps_personality_rl.py` |
| **Finance** | Risk assessment, uncertainty, allocation under costs and drawdown limits | `rl/backtest_market.py`, `rl/stage0_tradable.py`, `rl/paper_*`, `rl/train_mappo_allocator*.py`, `rl/risk_engine.py` |
| **Gambling** | Probability calibration, opponent/market modelling, liquidity and drift | `rl/betting_env.py`, `rl/betting_trade_env.py`, `rl/polymarket_env.py`, `rl/real_market_env.py`, `rl/real_models.py` |
| **Simulations** | Emergent cooperation, adaptation, shared-resource scheduling | `rl/pacing_env.py`, `rl/scheduler_env.py`, `rl/mappo_allocator_env.py`, multi-seat envs |
| **Coding** | Planning, optimisation, tool use | env server harnesses and benchmark runners; earliest branch |

### Math / Stats as a foundation branch

Math / Stats is the method supplier for the other branches: calibrated
probabilities, logloss/Brier scoring, CVaR and drawdown statistics, cost and
bootstrap sensitivity grids, and survivorship-bias measurement. Its negative
results are as valuable as its positive ones — e.g. `rl/real_models.py` shows
the EPL and horse models do not beat market-implied odds, which is why no
Gambling strategy was promoted.

### RPS as a branch

RPS is the primary game-theory branch and the shared training ground for
opponent anticipation and persona-conditioned decision-making. It is cheap to
evaluate (deterministic seeds, 100-game benchmark), already has a factorized
actor and CTDE MAPPO critic, and has three built-in personas
(`conservative`, `balanced`, `aggressive`) × three difficulties
(`easy`, `medium`, `hard`). See [ROLES.md](ROLES.md) for how those personas
back the research roles.

## Method transfer, not strategy transfer

- **Methods transfer:** factorized masked actor, centralized critic, risk-aware
  reward (downside/CVaR/ruin), BC warm start, OOS promotion gates, self-audit.
- **Strategies stay local:** "24m commodity breakout, 20% vol target" or "PIT
  S&P 500 top-20 momentum" are domain-specific and are gated locally.

A transfer is only accepted when it beats the receiving branch's own baseline
out-of-sample, on held-out data, with costs and bias checks applied. Each
attempt — accepted or rejected — gets an entry in
[transfer-ledger.json](transfer-ledger.json).
