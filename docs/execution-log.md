# RPS Market real-world execution transfer — log

Date: 2026-12-26
Workspace: /Users/kalvinyu/Dev/attempts/ai
Status: research/planning only; no code changed; no new training; no real orders

## Request
- User asked to use the RPS market to improve trading performance and real-world use.
- User confirmed plan items 1-4 and asked for an honest paper/report: current state, hypotheses, theories, methods, test results, and planned real-world tests. User also asked for logs.

## Evidence collected (observed)
- Inspected RPS runtime/training: `rps/src/rl/policy.ts`, `rps/src/engine/market/policy.ts`, `rps/src/engine/market/mapoEnv.ts`, `rps/src/engine/market/rlSchema.ts`, `rps/src/server/marketArena.ts`, `rps/README.md`.
- Inspected RPS-market transfer/trading code: `rps-market/rl/experiment_rps_pretrain_market.py`, `train_unified_model.py`, `train_unified_model_v1.py`, `train_mappo.py`, `polymarket_env.py`, `validate_polymarket.py`, `README.md`.
- Reproduced RPS arena benchmarks (100 seeds x 10 rounds per difficulty) on 2026-12-26; raw outputs:
  - `experiments/rps-mappo-2026-12-26/heuristic.txt`
  - `experiments/rps-mappo-2026-12-26/bc.txt`
  - `experiments/rps-mappo-2026-12-26/mappo.txt`
  - `experiments/rps-mappo-2026-12-26/hard-dagger.txt`
- Reviewed repo-reported transfer/Polymarket/real-market results in `rps-market/README.md` and referenced artifacts (not rerun).
- Checked external primary sources via tools: Yu et al. 2022 (arXiv:2103.01955), Agarwal et al. 2021 (arXiv:2108.13264), Peng et al. 2017 (arXiv:1710.06537), Fujimoto et al. 2018 (arXiv:1812.02900), Bailey & López de Prado 2014 (DOI/SSRN record), Polymarket docs (CLOB /book, fees, perps book-history).

## Key observed results
- RPS arena (reproduced): MAPPO best easy median 4785c but only +29c vs BC (4756c) and lower win rate; DAgger best medium median 4197c; heuristic best hard median 4429c with best p10/CVaR5/win rate.
- Repo-reported RPS->market transfer: small futures lift (AUC 0.551 vs 0.541, Sharpe 1.08 vs 1.02) but ETF gate failed (AUC 0.548 < 0.55, Sharpe 1.24 < 1.28 random init); not promoted.
- Repo-reported unified v0/v1: failed promotion gates; inactive.
- Repo-reported Polymarket: walk-forward positive 3/8 quarters, pooled mean log +0.0020 CI includes zero, edge dies around 1.5-2c spread, concentrated in one cheap-YES bucket; env is daily-price/fixed-spread/linear-impact approximation.

## Decisions / recommendation
- Do not claim directional trading alpha from RPS.
- Use RPS as sim-to-real pretraining/stress test for execution, inventory, and risk control.
- First real-world target: prediction-market parent-order execution with TWAP/immediate baselines.
- Real-world tests are planned only (no live capital, no shadow orders run).

## Recommendation logged
- One living paper/register + addenda only after gate results; no series until real-world evidence exists.

## Artifacts written
- `outputs/rps-mappo-performance-and-virality-plan.md` (earlier)
- `outputs/rps-market-real-world-transfer-plan.md`
- `papers/rps-market-real-world-execution-paper.md` (this request)

## Gaps / blocked
- No official CLOB historical L2 source verified; forward CLOB book capture needed.
- No queue-position/fill-probability ground truth from daily bars or aggregated snapshots.
- No new MAPPO training, no shadow execution, no live trading performed.

## Step 1 started (execution baseline v0)
- Added `rps-market/rl/execution_baselines.py`: conservative parent-order simulator (BookSnapshot/ParentOrder/ExecutionReport), baselines `run_immediate_market`, `run_twap_market`, `run_limit_then_market`; metric includes implementation shortfall bps vs arrival mid + fees; no-lookahead window support.
- Added `rps-market/rl/test_execution_baselines.py` (7 tests).
- Verification: `cd rps-market/rl && python3 -m unittest -v test_execution_baselines.py` => 7 tests, OK.
- Caveats: top-of-book only, no queue position, no latency model, no partial queue dynamics, synthetic snapshots only; not a trading connector.

## Step 1b started (capture schema + replay adapter)
- Added `rps-market/rl/execution_capture.py`: JSONL schema `rps-execution-capture/v0` (ts_ms/bid/ask/bid_size/ask_size/optional last_trade), validator/loader, writer, and `replay_baselines()` report.
- Added `rps-market/rl/test_execution_capture.py` (5 tests).
- Verification: `cd rps-market/rl && python3 -m unittest -v test_execution_capture.py` => 5 tests, OK.
- Quick synthetic smoke test (no real data): wrote `experiments/rps-mappo-2026-12-26/synthetic_clob_capture_v0.jsonl` and replayed baselines (buy 100, fee 2bps, flat 0.49/0.51 book) => immediate/TWAP/limit reports produced, completion 1.0, shortfall ~202.04bps.
- Caveats: schema is minimal; no live capture client, no trade/queue/latency fields yet, no real CLOB data captured.

## Step 1b caveats addressed (v1 schema)
- Extended `BookSnapshot`/capture schema to `rps-execution-capture/v1` with optional `fee_bps,tick_size,min_order_size,latency_ms,trades` fields; replay can use snapshot fee_bps.
- Added `rps-market/rl/capture_polymarket_book.py` (public CLOB `/book` poller via curl; no orders).
- Tests now 14 total passing (`test_execution_baselines.py` + `test_execution_capture.py`).

## Step 2 started (forward capture proof)
- Fetched a real public token id from Gamma API (`Xi Jinping out before 2027?`, token `32338...93401`, feeType politics_fees, feesEnabled True, tick 0.001).
- Captured 3 real public CLOB book snapshots to `experiments/rps-mappo-2026-12-26/polymarket_book_capture_sample.jsonl` (no orders).
- Replayed baselines on captured file (buy 1000, fee_bps 0.0): immediate/TWAP/limit completed 1.0, avg fill 0.002, shortfall 3333.33bps due 0.001/0.002 spread/mid; this is a microstructure cost example, not a trading signal.
- Remaining caveats (not fully fixable without more data): aggregated L2 has no queue position; no real shadow-fill/latency/cancel event capture yet; fee model still needs per-market effective taker/maker handling; no historical CLOB L2 source verified.

## Step 2 continued (real capture + replay report)
- Ran 12-snapshot public CLOB capture (60s, 5s interval) for UK football market "Will Manchester City FC win on 2026-12-26?" (Polymarket public CLOB) into `experiments/rps-mappo-2026-12-26/polymarket_book_capture_mancity.jsonl`.
- Replayed baselines; found/fixed TWAP mop-up bug (decision indices were skipped during mop-up, causing avoidable partial fill when a slice hit thin top-of-book). Fixed in `execution_baselines.py`; 14 tests still pass.
- Generated `experiments/rps-mappo-2026-12-26/execution_replay_mancity_report.json`.
  - buy 1000 fee 0bps: immediate/TWAP/limit shortfall 74.07bps, all complete (arrival mid 0.675, ask 0.68).
  - sell 1000 fee 0bps: immediate shortfall 74.07bps.
  - fee 100bps sensitivity included in report.
- Removed an earlier unrelated capture artifact per user request; replaced with UK football capture.
- Interpretation: public microstructure cost smoke test only, not a trading signal. Queue position/fill probability still unknown.

## Step 2 shadow schema (expected vs observed)
- Added `rps-market/rl/execution_shadow.py`: `ShadowRecord`, `record_from_report`, `compare()`, `write_shadow_log()` for expected-vs-observed execution comparison.
- Added `rps-market/rl/test_execution_shadow.py` (2 tests). Total 16 tests pass across execution modules.
- Generated synthetic demo (NOT real fills): `experiments/rps-mappo-2026-12-26/execution_shadow_demo.jsonl` and `.json` from Man City capture expected immediate fill vs synthetic observed slippage/partial fill.
- Remaining: real shadow fills/cancel/latency events from paper mode; queue/fill model calibration.

## Step 2 capture summary tooling
- Added `rps-market/rl/execution_capture_summary.py` (spread/depth/latency/duration summary for a capture JSONL).
- Generated `experiments/rps-mappo-2026-12-26/polymarket_book_capture_mancity_summary.json` (12 snapshots, 56.3s, spread 0.01 constant, mean bid size 438197, ask size 75354, latency mean 115ms).

## Step 3 scaffold (execution RL env)
- Added `rps-market/rl/execution_env.py`: toy gym-like execution env over captured snapshots (obs: normalized book/remaining/time; actions: wait/market slice/limit mid/limit aggressive; reward: negative shortfall bps contribution + unfilled penalty + terminal mop-up).
- Added `rps-market/rl/test_execution_env.py` (2 tests). 18 execution-related tests pass.
- Smoke: Man City capture, market-slice policy => shortfall 74.07bps, 11 fills.
- Caveat: toy only; not calibrated, no queue model, tiny data, no trained policy yet. Needed for real usefulness: enough multi-market captures, real-only BC/MAPPO baseline, RPS-pretrained ablation, fresh-data evaluation.

## Step 3 runnable harness
- Added `rps-market/rl/evaluate_execution.py` (baseline policy eval on capture: immediate/twap/wait_then_market/random).
- Added `rps-market/rl/train_execution_bc.py` (tiny BC clone of TWAP teacher; saves weight payload + metrics).
- Sanity run on Man City capture: BC reproduced TWAP (shortfall 74.07bps, completion 1.0, n_fills 11). Eval harness shows wait_then_market worse reward due to unfilled-time penalty despite terminal mop-up.
- Still not a meaningful improvement: only 1 market/12 snapshots; no RPS-pretrained ablation; no fresh held-out windows; no calibrated fill model.

## Step 3 ablation harness
- `evaluate_execution.py` supports multiple captures and aggregate metrics.
- Added `ablate_execution.py` for random-init vs optional pretrained-init BC, evaluated on held-out capture(s) alongside baselines.
- Smoke: trained on Man City capture A, tested on capture B (different price window) => random-init BC shortfall 68.03bps, completion 1.0. Pretrained-init path supported but no RPS-pretrained execution model supplied.
- Still not done properly: tiny same-market data, no calibrated fill model, no real RPS-pretrained execution weights, no MAPPO policy optimization, no predeclared gate.

## More market data
- Captured 3 additional public markets (no Cuba): Hawks spread, James Madison vs Pittsburgh, Bengals vs Colts (6 snapshots each) + summaries.
- Updated capture manifest with 4 markets.
- Ran ablation across 5 capture files (train 3, test 2): harness runs; random-init BC matches baseline shortfall on stable books. Still not model improvement evidence.

## Equity/ETF capture plumbing
- Added `rps-market/rl/capture_equity_quotes.py` with providers `tiingo,twelvedata,eodhd,yfinance,auto`.
- Smoke captures: SPY and GLD (3 snapshots each, auto provider). Bid/ask equaled last in these quote snapshots (no true spread) — spread must be modeled separately for execution realism.

## Equity spread sensitivity
- `capture_equity_quotes.py` supports `--assumed-spread-bps` when bid/ask missing; rows labeled with `spread_model`/`assumed_spread_bps`.
- Example: SPY 2 snapshots with assumed 5bps spread (mid 740.22998 => bid 740.04492 / ask 740.41504). Modelled spread, not observed.

## More data (Polymarket + equities)
- Polymarket batch_round1: 20 markets x 6 snapshots (10 from manifest head + 10 next). Total polymarket capture files now 26.
- Equity captures using API keys (auto/tiingo): SPY,QQQ,GLD,AAPL,NVDA (modelled 5bps spread). TwelveData auto missed GLD/AAPL/NVDA; Tiingo returned data.
- Total capture files: 31 (polymarket 26 + synthetic 1 + equity 4+). Still far from 1k windows; plumbing supports batch capture.

## Sensitivity ablation (modelled spread/fee, futures windows)
- Ran `execution_sensitivity_report.json` on 200 held-out futures windows across spread 1/5/20/50bps and fee 0/2/10bps.
- Result: immediate==TWAP in this toy env; wait_then_market worse (higher shortfall/reward penalty) because env lacks price-improvement/queue/adverse-selection dynamics. No learned-policy edge possible yet.
- Implication: env must model fill probability/adverse selection/price movement before BC/MAPPO can be meaningful.

## Step 2 realism pass
- Added passive/mid limit action semantics (cross on next snapshot; price-improvement vs fill uncertainty) and regime params in env.
- Quick CL_F check (100 windows, 10bps spread, 1bps fee): immediate/twap 107.81bps/29 fills complete; passive 272.80bps/14.54 fills; mid 275.58bps/14.78 fills (mop-up penalty dominates). Tradeoff exists; policy needs learning/tuning.

## Mixed-regime BC run
- Trained BC on 1500 futures windows (mixed spread regimes), 43500 samples, 40 epochs.
- Held-out 200 windows: BC matched immediate/TWAP at 5/20/50bps (56.43/63.97/79.05bps, completion 1.0). No improvement over baseline (teacher=TWAP).
- Conclusion: no learned edge until env has meaningful limit-fill/adverse-selection dynamics and a stronger teacher/objective.

## Observed Polymarket window eval (toy fill model)
- 23 usable Polymarket captures (2 degenerate skipped), observed spreads, toy fill/adverse model.
- immediate/TWAP: 605.70bps shortfall, 0.793 completion.
- passive: -117.97bps shortfall, 0.762 completion.
- adaptive: -84.38bps shortfall, 0.793 completion.
- Not a real trading result; shows tradeoff is sensitive to fill/adverse assumptions. Needs calibration.
