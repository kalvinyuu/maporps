# RPS Market as a Sim-to-Real Execution Trainer: Current State, Hypotheses, and Planned Real-World Tests

**Date:** 2026-12-26  
**Authoring context:** Feynman research draft (workspace `/Users/kalvinyu/Dev/attempts/ai`)  
**Status:** Honest research/planning draft. No new training, no shadow execution, and no live trading were run for this draft.

## Executive Summary

This paper evaluates whether the existing RPS Market agent stack can improve real-world trading performance. The evidence supports a narrow claim: RPS is best used as a **sim-to-real pretraining and stress-testing environment for execution, inventory management, and risk control**. It does not support a claim that RPS currently provides real-world directional trading alpha.

Reproduced RPS arena benchmarks (2026-12-26) show MAPPO is competitive on easy-mode median PnL but not broadly dominant: it beats the behavior-cloned (BC) warm start by only +29c median on easy and trails DAgger or heuristic baselines on medium/hard. Repo-reported market-transfer experiments show a small futures-only lift from RPS pretraining, but external ETF promotion gates failed and unified multi-task models remained research-only. Repo-reported Polymarket and real-event experiments show no robust, deployable edge under the current data and simulator assumptions.

The proposed real-world path is therefore an **execution assistant**: train and evaluate an agent on parent-order execution (wait/post/cancel/cross spread/size) against immediate-market and TWAP baselines, using forward-captured CLOB microstructure and conservative fill models. All real-world tests below are planned; they are blocked until microstructure capture and a validated execution simulator exist.

## 1. Current State (Observed)

### 1.1 RPS arena: reproduced benchmark (directly run)

**Method (observed):** From `ai/`, ran 100 fixed benchmark seeds per difficulty, 10 rounds per game, using the existing benchmark scripts. Raw outputs are saved in `experiments/rps-mappo-2026-12-26/*.txt`.

| Difficulty | Policy | Median PnL (c) | Mean PnL (c) | p10 (c) | CVaR5 (c) | Positive games | Raw log |
|---|---|---:|---:|---:|---:|---:|---|
| Easy | Heuristic | 3,626 | 4,102 | 338 | -1,537 | 93/100 | `experiments/rps-mappo-2026-12-26/heuristic.txt` |
| Easy | BC | 4,756 | 4,533 | 323 | -1,497 | 91/100 | `experiments/rps-mappo-2026-12-26/bc.txt` |
| Easy | MAPPO | 4,785 | 4,444 | 282 | -1,450 | 90/100 | `experiments/rps-mappo-2026-12-26/mappo.txt` |
| Easy | Hard DAgger | 4,736 | 4,519 | 317 | -2,420 | 91/100 | `experiments/rps-mappo-2026-12-26/hard-dagger.txt` |
| Medium | Heuristic | 3,713 | 4,039 | 375 | -1,032 | 91/100 | `experiments/rps-mappo-2026-12-26/heuristic.txt` |
| Medium | BC | 3,515 | 3,540 | 49 | -1,959 | 90/100 | `experiments/rps-mappo-2026-12-26/bc.txt` |
| Medium | MAPPO | 3,657 | 3,710 | 309 | -1,422 | 91/100 | `experiments/rps-mappo-2026-12-26/mappo.txt` |
| Medium | Hard DAgger | 4,197 | 4,055 | -193 | -2,095 | 89/100 | `experiments/rps-mappo-2026-12-26/hard-dagger.txt` |
| Hard | Heuristic | 4,429 | 4,352 | 1,207 | -351 | 97/100 | `experiments/rps-mappo-2026-12-26/heuristic.txt` |
| Hard | BC | 3,307 | 3,737 | 487 | -1,923 | 91/100 | `experiments/rps-mappo-2026-12-26/bc.txt` |
| Hard | MAPPO | 3,307 | 3,787 | 23 | -1,446 | 90/100 | `experiments/rps-mappo-2026-12-26/mappo.txt` |
| Hard | Hard DAgger | 4,340 | 4,453 | 216 | -2,206 | 92/100 | `experiments/rps-mappo-2026-12-26/hard-dagger.txt` |

**Observed interpretation:** MAPPO is the easy-mode median-PnL leader in this run, but the margin over BC is small (+29c median, -89c mean, lower win rate). DAgger leads medium median/mean; the heuristic leads hard median and has the best hard downside profile. These are point estimates; paired confidence intervals and multi-seed training runs were not computed.

### 1.2 Evaluation and transfer risks in code (observed)

- `rps-market/rl/train_mappo.py` selects checkpoints on `arena-1..100` (the same public benchmark seed family) and exports metadata with `evalGames: 100` while embedded eval summaries contain 10-game rows; `bestSingleEnvMedianCents` stores the risk score (`min/avg of median + 0.5*p10`), not a plain median.
- Training/evaluation mismatch: documented MAPPO training uses multiple learner/teacher seats; runtime evaluation (`rps/src/rl/policy.ts`, `rps/src/engine/market/policy.ts`) evaluates one learned seat against bots.
- `rps-market/rl/experiment_rps_pretrain_market.py` is a controlled RPS-trunk pretraining experiment into a market-gate model; it compares RPS initialization against random initialization.
- `rps-market/rl/polymarket_env.py` models daily YES prices with immediate fills, fixed half-spread, linear impact, and simple fee bps. It does not model bid/ask ladders, limit orders, queue position, cancellations, partial fills, or latency.
- `rps-market/rl/validate_polymarket.py` performs clustered per-market stats, cost stress, edge-threshold sweep, and walk-forward splits.

### 1.3 Repo-reported market results (not rerun in this draft)

The following are recorded in `rps-market/README.md` and referenced artifacts; they are treated as repo-reported observations, not newly reproduced results.

| Area | Repo-reported result | Source (local) | Status |
|---|---|---|---|
| RPS trunk -> futures gate | RPS init: val AUC 0.585, futures test AUC 0.551, ETF AUC 0.548, futures Sharpe 1.08, ETF Sharpe 1.24. Random init: futures AUC 0.541 / Sharpe 1.02, ETF AUC 0.536 / Sharpe 1.28. ETF AUC gate >=0.55 failed for RPS init; not promoted. | `rps-market/README.md` ("RPS pretraining -> unified market model"), `rps-market/rl/experiment_rps_pretrain_market.py` | Research-only |
| Unified v0 | Mean market val/test/ETF AUC 0.589/0.542/0.547; OOS AUC gates failed; inactive. | `rps-market/README.md` ("Joint multi-task unified v0"), `weights/unified_model_v0.json` | Research-only |
| Unified v1 | Mean RPS val op acc 0.680; test AUC all 0.532 (futures 0.499, FRED 0.529, stocks 0.534, external ETF 0.550); all four promotion gates failed. | `rps-market/README.md` ("Pooled unified v1"), `weights/unified_model_v1.json` | Research-only |
| Real-market combined MAPPO | EPL/horse models do not beat market baselines; MAPPO learns to abstain (0 PnL/reward) while heuristic book value has negative risk-adjusted reward on train and mixed test behavior. | `rps-market/README.md` ("Real-data models + combined MAPPO") | No edge established |
| Polymarket MAPPO | Teacher positive under assumed 1c spread but walk-forward 3/8 quarters positive; pooled OOS mean log +0.0020, CI95 [-0.0018, +0.0061], cluster t=0.98; edge drops at ~1.5c and disappears >=2c; concentrated in cheap-YES bucket. | `rps-market/README.md` ("Polymarket prediction-market MAPPO"), `rps-market/rl/validate_polymarket.py` | Not robust enough for live use |
| Allocator/risk | MAPPO allocator trails simple inverse-vol teacher on full/test CAGR/Sharpe; v2 collapses near zero residual; risk overlay improves drawdown but not enough to promote. | `rps-market/README.md` ("First market MAPPO allocator", "MAPPO market v2 residual allocator", "Risk engine") | Research-only |

## 2. Hypotheses and Theory

The items below are hypotheses to test. They are not validated trading claims.

### H1. Execution-transfer hypothesis
RPS pretraining improves **execution and risk-control behavior** (sizing, waiting, exposure management, downside control) in a real-market execution simulator, relative to an identical real-only model.

### H2. No-alpha hypothesis
RPS pretraining does **not** provide reliable directional return alpha for real markets without a separate, validated signal source.

### H3. Bridge-fidelity hypothesis
Transfer, if any, depends more on simulator fidelity (spread/depth/fees/latency/queue/fill dynamics) than on larger model capacity.

### H4. Promotion hypothesis
An RPS-pretrained execution policy should be promoted only if it beats both non-RL baselines (immediate market, TWAP) and a real-only RL baseline on predeclared out-of-sample execution metrics.

### Theory / rationale (external, supports design not performance)

- **Sim-to-real dynamics randomization:** training across varied simulated dynamics can improve robustness to real-world mismatch (Peng et al., 2017, arXiv:1710.06537). This motivates randomizing market microstructure in simulation, but robotics transfer does not imply financial transfer.
- **Offline/fixed-batch RL caution:** standard off-policy methods can fail when learning from fixed logs due to extrapolation error (Fujimoto, Meger & Precup, 2018, arXiv:1812.02900). This motivates interactive execution simulators for on-policy MAPPO or explicit offline-RL methods for static logs.
- **Evaluation rigor:** few-run/selective RL evaluation can overstate gains (Agarwal et al., 2021, arXiv:2108.13264). This motivates multiple seeds, paired intervals, and hidden final tests.
- **Backtest selection bias:** multiple trials can inflate apparent Sharpe/performance (Bailey & López de Prado, 2014, DOI:10.3905/jpm.2014.40.5.094). This motivates predeclared gates and trial tracking.
- **MAPPO implementation sensitivity:** MAPPO performance depends on implementation choices such as value normalization, critic inputs, data reuse, clipping, and batch size (Yu et al., 2022, arXiv:2103.01955). This is relevant to RPS training quality but does not establish market transfer.

## 3. Methods (Planned)

### 3.1 Target task: prediction-market parent-order execution

**Task definition (planned):** Given a parent order (e.g., buy/sell N YES shares), deadline, and live market state, the agent chooses wait/post/cancel/cross-spread and size bucket.

**Baselines:** immediate market order; TWAP; fixed offset/spread posting rule; random valid; real-only BC+MAPPO; RPS-pretrained BC+MAPPO.

**Primary metric:** implementation shortfall vs arrival mid, net of all fees/rebates, conditional on completion-rate threshold.  
**Secondary metrics:** fill/completion rate, unfilled quantity, spread paid, realized impact, post-trade adverse selection, inventory variance, worst-tail shortfall, drawdown/risk-limit breaches.

### 3.2 Data capture (planned, required before real-world claims)

Capture forward CLOB microstructure:

- `/book` snapshots (bids/asks/sizes/tick size/min order size/last trade price) at decision time.
- Trades/prints and timestamps.
- Per-market fee configuration (`feesEnabled`, fee schedule/rate fields as exposed).
- Event/market resolution grouping and identifiers.
- Action latency, cancellations, partial fills, and simulated-vs-real fill outcomes during shadow runs.

**Data caveat (observed in docs check):** Polymarket CLOB `/book` is a current order-book endpoint. An official `book-history` endpoint was found for Polymarket perpetuals (30-second L2 snapshots, history starting 2026-05-05), not CLOB prediction markets. No official CLOB historical L2 source was verified in this draft.

### 3.3 Simulator bridge (planned)

Build a shared execution interface:

- **Observations:** mid/reference, spread, near-touch depth, recent flow, volatility, time left, remaining parent order, inventory, cash, fee/risk state.
- **Actions:** wait, market buy/sell, post/cancel, size bucket, price offset bucket.
- **RPS adapter:** randomize spreads, depth, fees, latency, fill probability, partial fills, toxic flow, volatility shocks, and risk limits; keep RPS-only throw/payoff features out of shared real observation.
- **Real adapter:** replay captured books/trades with conservative crossing/trade-through rules, queue penalties, partial fills, and latency.
- **Risk coordinator:** hard caps on gross/net exposure, per-market/event-cluster exposure, max order size, stale-data rejection, daily loss and kill switch.

### 3.4 Training protocol (planned)

- Predeclare task, metrics, splits, and promotion gates before runs.
- BC warm-start from TWAP/fixed-execution teacher.
- Train arms B-D with identical architecture and real-training budget.
- MAPPO only in interactive simulator; static logs require offline-RL/off-policy evaluation handling.
- Randomize microstructure parameters in bridge pretraining; ablate randomization.

### 3.5 Evaluation protocol (planned)

- Chronological walk-forward splits, event-clustered; purge/embargo overlapping outcomes.
- Several independent seeds; report paired deltas and bootstrap confidence intervals.
- Cost/latency/fill stress grid (spread, depth haircut, fee regime, queue penalty, latency).
- Track number of configurations/trials; apply selection-bias-aware reporting (e.g., deflated/adjusted metrics where appropriate).
- One final hidden period scored once.
- Forward shadow execution before any capital: compare expected vs realized fills/shortfall.

## 4. Test Results (Observed so far)

### 4.1 Completed tests

| Test | Date | Result | Evidence |
|---|---|---|---|
| RPS arena 100-seed benchmark reproduction | 2026-12-26 | MAPPO easy median best (4785c) but near BC (4756c); DAgger best medium median (4197c); heuristic best hard median (4429c) and best hard downside profile. | `experiments/rps-mappo-2026-12-26/*.txt` |
| Code/README evidence review | 2026-12-26 | Identified benchmark-selection leakage risk, training/deploy mismatch, metadata inconsistency, and non-microstructure Polymarket simulator assumptions. | `rps-market/rl/train_mappo.py`, `rps/src/rl/policy.ts`, `rps-market/rl/polymarket_env.py`, `rps-market/rl/validate_polymarket.py`, `rps-market/README.md` |
| Repo-reported transfer review | 2026-12-26 | RPS pretraining small futures lift but failed ETF gate; unified v0/v1 failed promotion gates. | `rps-market/README.md`, local artifact paths listed above |

### 4.2 Tests not run (blocked / not performed)

| Test | Status | Why blocked / note |
|---|---|---|
| Real CLOB microstructure capture smoke test | Run (limited) | 3 public Polymarket CLOB `/book` snapshots captured to `experiments/rps-mappo-2026-12-26/polymarket_book_capture_sample.jsonl` and replayed; no orders. Full forward capture still needed. |
| Conservative fill-model validation vs realized shadow orders | Not run | No shadow-order logs. |
| Execution baseline bake-off (immediate/TWAP/fixed offset) | Not run | Needs execution simulator and captured data. |
| Real-only vs RPS-pretrained MAPPO execution ablation | Not run | Needs task/simulator and controlled training runs. |
| Hidden-period execution test | Not run | Depends on above. |
| Live capital test | Not run | Explicitly out of scope until shadow gates pass. |

## 5. Real-World Test Plan (Planned)

### Gate 0 — Data and simulator readiness
- [ ] Build forward CLOB capture for selected markets.
- [ ] Verify timestamp alignment (book/trade/decision).
- [ ] Implement conservative fill model with queue/latency/partial-fill assumptions.
- [ ] Pass unit tests for no-lookahead and accounting.

### Gate 1 — Offline replay / simulated execution
- [ ] Run A/B/C/D arms on identical chronological splits.
- [ ] Require B/C/D to report >=3 seeds with paired CIs.
- [ ] Promotion candidate only if it beats TWAP and real-only MAPPO on primary metric without risk-limit breaches.

### Gate 2 — Shadow (paper) real-world execution
- [ ] Generate orders in real time but do not submit capital, or submit tiny capped paper/shadow orders if infrastructure exists.
- [ ] Compare expected vs realized fills, slippage, fees, and adverse selection.
- [ ] Kill on stale data, fill-model error, or risk-limit breach.

### Gate 3 — Limited capital (future decision)
- [ ] Only after Gates 0-2 pass on predeclared criteria.
- [ ] Fixed max loss, max order size, max exposure, and manual kill switch.
- [ ] Independent post-mortem log for every run.

**Decision rule:** If RPS-pretrained arms do not beat real-only arms and TWAP on fresh validation, keep the simulator/baselines and drop RPS pretraining for that task.

## 6. Risks and Limitations

- No causal proof that RPS game dynamics map to real market microstructure.
- Daily-price backtests can overstate executable edge.
- Aggregated L2 data does not reveal queue position.
- Fee/rebate regimes are market-specific and can change.
- Small numbers of regimes/quarters make performance unstable.
- Selection bias is likely when many configs are tried.
- A cost-reducing execution agent does not guarantee profitable trading.

## 7. Open Questions

1. Is the first target prediction-market execution, market making, or execution for existing commodity/stock signals?
2. Can forward CLOB capture provide enough depth/trade coverage for a reliable simulator?
3. What fill model is conservative enough to avoid optimistic paper results?
4. Does RPS pretraining help at all once real microstructure is modeled, or is real-only BC sufficient?
5. What is the minimum acceptable completion rate when optimizing implementation shortfall?

## 8. Paper or Series (Recommendation)

**Recommendation:** one living paper, not a fragmented series yet.

- **Paper 1 (this document, living):** current state, hypotheses, theory, methods, observed tests, and predeclared real-world test gates.
- **Addendum A (only after Gate 1):** execution-simulator results, ablations, and negative results.
- **Addendum B (only after Gate 2):** shadow execution results with realized-vs-expected fill/shortfall.
- **Separate paper (only if warranted):** directional alpha / portfolio allocation, because it is a different claim and currently unsupported.

This avoids splitting weak evidence across multiple papers.

## 9. Next Steps

1. Implement CLOB forward-capture schema and a no-lookahead execution simulator.
2. Add TWAP/immediate/fixed-offset baselines and an implementation-shortfall report.
3. Run the A/B/C/D ablation with predeclared gates.
4. Publish results as an updated version of this paper (or split into a methods paper + results addendum only if the real-world tests are completed).

## Sources

### Local evidence (primary for this draft)
- `rps/src/rl/policy.ts`
- `rps/src/engine/market/policy.ts`
- `rps/src/engine/market/mapoEnv.ts`
- `rps/src/engine/market/rlSchema.ts`
- `rps-market/rl/train_mappo.py`
- `rps-market/rl/experiment_rps_pretrain_market.py`
- `rps-market/rl/train_unified_model.py`
- `rps-market/rl/train_unified_model_v1.py`
- `rps-market/rl/polymarket_env.py`
- `rps-market/rl/validate_polymarket.py`
- `rps-market/README.md`
- `experiments/rps-mappo-2026-12-26/heuristic.txt`
- `experiments/rps-mappo-2026-12-26/bc.txt`
- `experiments/rps-mappo-2026-12-26/mappo.txt`
- `experiments/rps-mappo-2026-12-26/hard-dagger.txt`
- `outputs/rps-market-real-world-transfer-plan.md`
- `notes/2026-12-26-rps-market-real-world-execution-log.md`

### External sources
- Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., Wu, Y. (2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*. arXiv:2103.01955. https://arxiv.org/abs/2103.01955
- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. arXiv:2108.13264. https://arxiv.org/abs/2108.13264
- Peng, X. B., Andrychowicz, M., Zaremba, W., Abbeel, P. (2017). *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*. arXiv:1710.06537. https://arxiv.org/abs/1710.06537
- Fujimoto, S., Meger, D., Precup, D. (2018). *Off-Policy Deep Reinforcement Learning without Exploration*. arXiv:1812.02900. https://arxiv.org/abs/1812.02900
- Bailey, D. H., López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality*. Journal of Portfolio Management. DOI:10.3905/jpm.2014.40.5.094. https://doi.org/10.3905/jpm.2014.40.5.094
- Polymarket Docs. *Get order book* (CLOB). https://docs.polymarket.com/api-reference/market-data/get-order-book
- Polymarket Docs. *Fees*. https://docs.polymarket.com/trading/fees
- Polymarket Docs. *Get Book History* (perps historical L2 snapshots; not CLOB prediction-market history). https://docs.polymarket.com/api-reference/get-book-history
