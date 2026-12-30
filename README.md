# LAS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**LAS turns an outcome into checked work.** State what should get done, name the
target, and get a verified diff or an explicit blocked result. The first
executor is the verified coding fill loop (`code.fill`), with checked work
orders, isolated builds, explicit apply and rollback on failure.

LAS is **MIT-licensed end to end** — the harness (server, web dashboard, RL
trainers, env servers) and the released model weights in [`weights/`](weights)
are all MIT, copyright shopG41 contributors.

This folder is the Python LAS core (model definitions, `weights/`, `data/`,
`contracts/`, env servers and research data). The apps live in
[`../LAS_STACK/`](../LAS_STACK): `horo/` frontend (`@shopg41/horo`), `carbon/`
engine server (`@shopg41/carbon`), `casa/` Python RL harness and `playground/`
chamber views.

## Install & download

```sh
cd ai/LAS_STACK/horo && bun run serve     # start the web harness → http://127.0.0.1:8787
pip install las-harness            # Python client + CLI for the work-loop API
bunx @shopg41/las executors        # JS client + CLI for the same API
```

- **Hugging Face model** — weights + model card: <https://huggingface.co/shopg41/las>
- **Hugging Face Space** — static dashboard demo: <https://huggingface.co/spaces/shopg41/las-dashboard>
- **npm** — [`@shopg41/las`](https://www.npmjs.com/package/@shopg41/las)
- **PyPI** — [`las-harness`](https://pypi.org/project/las-harness/)
- **Download weights directly** — `hf download shopg41/las --local-dir weights`

The RL stacks, market research, homeoSociety MAPPO, env servers and specialized
branches remain workspaces under that surface. RPS runs the inference path
(`rps/src/engine/market/policy.ts`, `rps/src/rl/policy.ts`) and imports the
weights from `ai/las/weights/`.

## Work loop

Start the local app:

```sh
cd LAS_STACK/horo && bun run serve   # http://127.0.0.1:8787/#/work
```

A work order has one outcome, one `task` executor, and its JSON `params`. The
executors live in `LAS_STACK/carbon/executors.ts`; `WorkService` owns the record,
isolated folder, checks, artifact and apply lifecycle.

- `code.fill` — `{ file, symbol, roots? }`: copy the target and test folders,
  run the verified fill loop (parse, typecheck, tests), and return a checked
  diff.
- `code.assess` — `{ file, symbol?, roots? }`: run parse, typecheck and tests on
  an existing file in an isolated copy, with no diff and no apply.

`POST /api/work` with `{ "outcome": "…", "task": "code.fill", "params": { "file": "path/to/task.ts", "symbol": "fnName" } }`.
The older `{ file, symbol }` shorthand is still accepted for `code.fill`.

A test does not have to sit next to the source: `testPathFor` also finds
`test/<relative>.test.ts` layouts. The isolated copy starts with the target
folder and its test folder; `roots` (a path or list of paths relative to the AI
root) adds folders such as `lib` when imports cross project boundaries. Root
`package.json`, `tsconfig.json` and `bunfig.toml` are copied when present, and
heavy folders such as `node_modules`, `.git` and `.venv` are skipped. The copy
is capped at 2000 files / 25 MB and rejects symlinks, including symlinked path
components. `GET /api/work`, `GET /api/work/executors`, `GET /api/work/:id`,
and `GET /api/work/:id/log` read the work/registry; `POST /api/work/:id/run`
runs it again. SSE emits `work` and `work-log` events.

Apply is a separate, explicit step: `POST /api/work/:id/apply` accepts only a
`verified` work order with a diff. It refuses if the source does not match the
pre-run fingerprint or if the isolated result changed, rechecks the fingerprint
immediately before commit, writes the result, and runs the executor's
`verifyApplied` check against the source. It restores the original bytes if that
check fails; on success the work becomes `applied` and records `applied_at`.

`code.fill` needs a fillable function (empty body,
`throw new Error("not implemented")`, or `return __HOLE__`). A failed or
unmatched target ends `blocked` with its checks and log rather than writing a
guess; applying a diff never applies a non-verified result.

## Layout

| path                                       | purpose                                                                                      |
| ------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `weights/policy.json`                      | factorized heuristic-teacher BC actor (`policy.json`)                                        |
| `weights/mappo_policy.json`                | risk-aware MAPPO shared actor + centralised critic                                           |
| `weights/policy_hard.json`                 | hard-difficulty DAgger specialist                                                            |
| `weights/market_ppo.json`                  | trained monthly commodity PPO policy + feature scaler/config                                 |
| `weights/market_breakout_ppo.json`         | commodity PPO trained with breakout teacher (20% target vol)                                 |
| `weights/stock_momentum_policy.json`       | ranker trained on expanded 50-stock 12m momentum teacher                                     |
| `weights/stock_momentum_policy_wide.json`  | ranker retrained on 100-stock panel                                                          |
| `weights/stock_momentum_policy_us300.json` | ranker retrained on 300-stock US panel                                                       |
| `weights/market_breakout_ppo_wide.json`    | commodity PPO retrained on 17-commodity panel (incl. energy)                                 |
| `weights/rps_pretrained_trunk.json`        | RPS expert-BC shared trunk (research pretraining artifact)                                   |
| `weights/unified_market_model.json`        | unified model artifact: active commodity breakout, retired/rejected components listed        |
| `weights/unified_model_v0.json`            | joint multi-task v0: shared trunk + RPS head + market gate head (research only)              |
| `weights/unified_model_v1.json`            | pooled v1: RPS + futures + FRED + PIT stock panel (research only, failed gates)              |
| `weights/rps_personality_skills.json`      | RPS persona+skill conditioned actor (conservative/balanced/aggressive x easy/medium/hard)    |
| `weights/rps_personality_skills_rl.json`   | PPO/RL fine-tuned RPS persona+skill actor + before/after game rewards (research)             |
| `weights/mappo_market_allocator_v2.json`   | residual teacher MAPPO v2 with GRU memory + difference rewards (research only)               |
| `../LAS_STACK/casa/rl_common.py`                          | factorized actor (`op 6 × contract 62 × stake 8`), masked sampling, factor KL, export/load   |
| `../LAS_STACK/casa/train_ppo.py`                          | heuristic BC + single-agent PPO env client                                                   |
| `../LAS_STACK/casa/train_mappo.py`                        | vectorized MAPPO trainer (learners + in-game teacher + bots, CTDE critic, risk penalties)    |
| `../LAS_STACK/casa/train_dagger.py`                       | hard-focused DAgger fine-tune                                                                |
| `../LAS_STACK/casa/backtest_market.py`                    | no-lookahead backtest on Binance, Yahoo or local CSV data (costs, quantiles, CVaR)           |
| `../LAS_STACK/casa/market_data.py`                        | local CSV loader accepting Yahoo (`Date,...,Close`) and FRED (`observation_date,SERIES`)     |
| `../LAS_STACK/casa/market_teacher.py`                     | feature toolset + long/flat vol-targeted trend teacher (efficiency/z-score for RL)           |
| `../LAS_STACK/casa/systematic_strategy.py`                | risk-parity multi-horizon trend portfolio with covariance vol targeting                      |
| `../LAS_STACK/casa/stage0_tradable.py`                    | Stage 0 test on tradable commodity/stock ETFs, next-open lag and cost stress                 |
| `../LAS_STACK/casa/paper_rebalance.py`                    | Stage 1 monthly paper rebalance: live signal, pending orders, next-open fills, JSON ledger   |
| `../LAS_STACK/casa/paper_stock_rebalance.py`              | Stage 1 paper rebalance for stock momentum rules or trained ranker (--universe/--model)      |
| `../LAS_STACK/casa/fetch_global_panel.py`                 | quota-aware FTSE100/UK download queue using keys in `ai/.env`                                |
| `../LAS_STACK/casa/research_wider_market.py`              | evaluate momentum/ranker on US 300-name panel and partial UK FTSE100 panel                   |
| `../LAS_STACK/casa/research_other_assets.py`              | evaluate EW/momentum on broad ETFs, volatility ETPs and crypto monthly panels                |
| `../LAS_STACK/casa/fetch_trending_microcaps.py`           | forward-snapshot GeckoTerminal Solana trending micro-cap pools (Phantom-like feed)           |
| `../LAS_STACK/casa/paper_daily_marks.py`                  | daily NAV marks, SPY comparison, fill/cost reconciliation for all paper ledgers              |
| `../LAS_STACK/casa/research_stock_robustness.py`          | US300 momentum stress grid: weighting, regime, sectors, cadence, costs, bootstrap CI         |
| `../LAS_STACK/casa/research_multi_asset_trend.py`         | rule-based multi-sleeve trend mix (commodity + PIT stocks + bonds + BTC/ETH) with vol target |
| `../LAS_STACK/casa/fetch_pit_panel.py`                    | fetch monthly histories for every S&P 500 member since 2017 (point-in-time panel)            |
| `../LAS_STACK/casa/research_point_in_time.py`             | survivorship-bias test: current S&P 500 vs historical point-in-time members                  |
| `../LAS_STACK/casa/fetch_pit_tiingo.py`                   | Tiingo fallback for missing PIT removed tickers with ticker-reuse validation                 |
| `../LAS_STACK/casa/research_commodity_robustness.py`      | commodity breakout parameter/cost/random-subset/ETF-survivorship/FRED robustness audit       |
| `../LAS_STACK/casa/research_breakout_upgrade.py`          | breakout upgrade grid on ETFs, 20 continuous futures, and FRED long history                  |
| `../LAS_STACK/casa/export_research_sqlite.py`             | export detailed 10Y backtest research DB (NAV/weights/trades/breakdowns)                     |
| `../LAS_STACK/casa/experiment_rps_pretrain_market.py`     | RPS expert BC trunk pretraining -> walk-forward market gate transfer experiment              |
| `../LAS_STACK/casa/research_meta_allocator_pit.py`        | PIT stock sleeve retest of static 50/50/meta blends (8.8y clean overlap)                     |
| `../LAS_STACK/casa/unify_market_model.py`                 | apply OOS promotion gates and write the single unified market-model artifact                 |
| `../LAS_STACK/casa/unified_market_model.py`               | inference wrapper for the unified artifact (active commodity breakout; gates disabled)       |
| `../LAS_STACK/casa/train_unified_model.py`                | joint multi-task v0 trainer: shared trunk + RPS expert head + pooled futures gate head       |
| `../LAS_STACK/casa/train_unified_model_v1.py`             | pooled v1 trainer: RPS + futures + FRED + PIT stock panel -> one shared multi-task model     |
| `../LAS_STACK/casa/train_rps_personality.py`              | RPS persona x skill conditioned actor training (stake personalities, difficulty skills)      |
| `../LAS_STACK/casa/train_rps_personality_rl.py`           | PPO in-game fine-tune of RPS persona/skill actor with before/after cell evaluation           |
| `../LAS_STACK/casa/mappo_allocator_v2_env.py`             | residual-action MAPPO env over teacher + risk projection + difference rewards                |
| `../LAS_STACK/casa/train_mappo_allocator_v2.py`           | MAPPO v2 trainer: GRU temporal encoder, central per-agent critic, residual deltas            |
| `../LAS_STACK/casa/unified_model_v0.py`                   | multi-task v0 network definition (shared tanh trunk, task projections/heads)                 |
| `../LAS_STACK/casa/train_stock_momentum_pit.py`           | retrain ranker on point-in-time S&P 500 membership only, plus unseen-name checks             |
| `../LAS_STACK/casa/paper_monthly_run.py`                  | one-command monthly paper routine: commodity + PIT blend rebalances + daily marks            |
| `../LAS_STACK/casa/paper_pit_blend.py`                    | PIT stock top12 + commodity breakout blend paper ledgers (static 50/50 or inverse-vol)       |
| `../LAS_STACK/casa/mappo_allocator_env.py`                | regime-feature env for 3 sleeve agents, weight buckets, turnover-cost book                   |
| `../LAS_STACK/casa/train_mappo_allocator.py`              | BC-warm-start + MAPPO allocator trainer with walk-forward val/test and explanations          |
| `../LAS_STACK/casa/build_dashboard.py`                    | risk overlay, strategy audit/graveyard, static dashboard + daily brief                       |
| `../LAS_STACK/casa/risk_engine.py`                        | portfolio guardrails: liquidity/concentration, crypto cap, drawdown breaker, vol/CVaR caps   |
| `../LAS_STACK/casa/research_risk_engine.py`               | walk-forward risk-engine overlay on MAPPO + teacher with intervention log                    |
| `../LAS_STACK/casa/analyst_agent.py`                      | deterministic analyst agent: change explanations, anomaly detection, daily brief             |
| `../LAS_STACK/casa/random_stress_test.py`                 | random historical window + random ETF subset stress test (not for tuning)                    |
| `../LAS_STACK/casa/sec_fundamentals.py`                   | SEC XBRL as-filed annual EPS + split-adjusted P/E fundamentals                               |
| `../LAS_STACK/casa/research_fundamentals.py`              | research grid: P/E + momentum/MA/breakout/RSI stock strategies                               |
| `../LAS_STACK/casa/research_smart_rebalance.py`           | expanded 50-stock equal-weight + smart rebalancing (momentum/trend/gold/PE) research         |
| `../LAS_STACK/casa/research_pairs.py`                     | market-neutral pair-trading research (rolling hedge ratio, z-score, costs)                   |
| `../LAS_STACK/casa/train_market_ppo.py`                   | BC + PPO trainer on FRED monthly commodities with chronological train/val/test               |
| `../LAS_STACK/casa/train_stock_momentum.py`               | supervised ranker trained on expanded 50-stock 12m momentum teacher                          |
| `../LAS_STACK/casa/train_meta_allocator.py`               | monthly linear allocator over commodity breakout + stock momentum + cash                     |
| `../LAS_STACK/casa/fetch_polymarket.py`                   | Polymarket resolved binary markets + daily YES price history (Gamma + Data API, curl/cache)  |
| `../LAS_STACK/casa/polymarket_env.py`                     | prediction-market MAPPO env (seats, op×stake actor, price impact, calibration teacher)       |
| `../LAS_STACK/casa/train_polymarket_mappo.py`             | BC + MAPPO on Polymarket batches, chronological split, mean-log validation selection         |
| `../LAS_STACK/casa/test_polymarket_env.py`                | env accounting, no-lookahead, masks, batch bankroll and teacher/action checks                |
| `weights/pacing_mappo.json`                | MAPPO send-pacing demo actor for `pigeon` mailboxes (non-trading use case)                   |
| `../LAS_STACK/casa/pacing_env.py`                         | send-pacing env: shared actor over mailboxes, shared domain reputation, risk-aware reward    |
| `../LAS_STACK/casa/train_pacing_mappo.py`                 | MAPPO trainer + baselines for send pacing                                                    |
| `../LAS_STACK/casa/test_pacing_env.py`                    | determinism, mask and obs-shape checks for the pacing env                                    |
| `weights/scheduler_mappo.json`             | MAPPO agent-task scheduler demo actor (shared budget, op wait/run x effort tier)             |
| `../LAS_STACK/casa/scheduler_env.py`                      | task-slot scheduler env: shared budget, difficulty/value/deadline, masked effort tiers       |
| `../LAS_STACK/casa/train_scheduler_mappo.py`              | BC warm-start + MAPPO trainer and scheduling baselines                                       |
| `../LAS_STACK/casa/test_scheduler_env.py`                 | budget-mask, determinism and termination checks for the scheduler env                        |
| `weights/betting_mappo.json`               | MAPPO matched-betting actor for 3 UK/Ireland tracks (Ascot/Newmarket/Leopardstown)           |
| `../LAS_STACK/casa/betting_env.py`                        | matched-betting exchange env: back bookie / lay exchange, liquidity, commission, drift       |
| `../LAS_STACK/casa/train_betting_mappo.py`                | BC warm-start + MAPPO trainer and matched-betting baselines                                  |
| `../LAS_STACK/casa/test_betting_env.py`                   | hedge math, mask/shape, determinism, track rotation and bankroll checks                      |
| `weights/betting_trade_mappo.json`         | MAPPO pre-race trading actor (more than matched bets) for the 3 tracks                       |
| `../LAS_STACK/casa/betting_trade_env.py`                  | 4-tick pre-off exchange env: back/lay exchange, matched, book value, shared liquidity        |
| `../LAS_STACK/casa/train_betting_trade_mappo.py`          | BC-matched warm-start + MAPPO trainer and multi-strategy baselines                           |
| `../LAS_STACK/casa/test_betting_trade_env.py`             | tick/settlement accounting, determinism, masks and bankroll checks                           |
| `weights/real_mappo.json`                  | combined real-market MAPPO actor (EPL + 3 horse tracks, learned to abstain)                  |
| `../LAS_STACK/casa/fetch_epl.py`                          | EPL results + B365 bookmaker / Betfair Exchange odds (football-data.co.uk)                   |
| `../LAS_STACK/casa/fetch_racing.py`                       | real Sporting Life results + SP/opening odds by cohort (`aw` 6 all-weather tracks default; `legacy` 3 tracks) |
| `../LAS_STACK/casa/racing_baseline.py`                    | causal racing panel + market-implied baseline audit (calibration, overround, CLV)             |
| `../LAS_STACK/casa/real_models.py`                        | EPL logistic model + per-track conditional-logit horse models, holdout metrics               |
| `../LAS_STACK/casa/real_market_env.py`                    | combined real-event env (horses book-only value; EPL matched/value/exchange)                 |
| `../LAS_STACK/casa/train_real_mappo.py`                   | BC + MAPPO on real event cards, out-of-sample test evaluation                                |
| `../LAS_STACK/casa/test_real_market_env.py`               | real-env settlement, masks, determinism and bankroll checks                                  |
| `../LAS_STACK/casa/test_systematic_strategy.py`           | systematic weights, no-lookahead and portfolio cost checks                                   |
| `../LAS_STACK/casa/test_train_market_ppo.py`              | action bucket, actor-critic shape and deterministic policy-signal checks                     |
| `../LAS_STACK/casa/market_env.py`                         | risk-aware reward model + single-asset `MarketEnv` (position action, costs, ruin penalty)    |
| `../LAS_STACK/casa/test_backtest_market.py`               | no-lookahead, lag/turnover-cost and metric checks for the backtest                           |
| `../LAS_STACK/casa/test_market_tools.py`                  | local CSV, teacher no-lookahead, environment reward/cost/ruin checks                         |
| `../LAS_STACK/casa/test_systematic_strategy.py`           | systematic weights, no-lookahead and portfolio cost checks                                   |
| `../LAS_STACK/casa/loop_runner.py`                        | autonomous train -> gate -> promote loops for homeo / app / breaker, persisted in `loops`    |
| `../LAS_STACK/casa/homeo_train_loop.py`                   | homeo replay loop with start-round resume, patience early-stop and best-policy snapshot      |
| `scripts/arena-env-server.ts`              | JSON-lines single-agent RL env server (imports `rps/src/engine/market/rlEnv`)                |
| `scripts/mapo-env-server.ts`               | JSON-lines multi-agent RL env server (imports `rps/src/engine/market/mapoEnv`)               |
| `scripts/benchmark-rl.ts`                  | 100-game median/quantile/CVaR benchmark against the RPS arena                                |
| `../LAS_STACK/horo/`                                     | Web harness + Playground (Preact/Vite): work loop, Market Lab, chamber, policy lab           |

## Commands

From `ai/`:

```sh
python3 LAS_STACK/casa/train_ppo.py --updates 0 --bc-difficulties all \
  --bc-episodes 30 --bc-epochs 160 --hidden 128 --eval-every 100000 \
  --eval-games 100 --out las/weights/policy.json
python3 LAS_STACK/casa/train_mappo.py --updates 20 --steps 128 --vec-envs 16 \
  --difficulties medium,hard,easy,medium,hard --learners 2 --teachers 1 \
  --eval-games 10 --anchor-coef 0.3 --downside-coef 0.5 --ruin-penalty 2 \
  --lr 1e-4 --out las/weights/mappo_policy.json
python3 LAS_STACK/casa/train_dagger.py --rounds 1 --episodes 40 \
  --expert-episodes 20 --epochs 80 --eval-every 20 --eval-seeds 20 \
  --lr 1e-4 --out las/weights/policy_hard.json
bun las/scripts/benchmark-rl.ts hard 100
python3 LAS_STACK/casa/backtest_market.py
python3 LAS_STACK/casa/backtest_market.py --source fred-monthly \
  --strategy walk-forward --eval-start 1997-01-01
python3 LAS_STACK/casa/stage0_tradable.py
python3 LAS_STACK/casa/paper_rebalance.py --as-of 2026-12-23
python3 LAS_STACK/casa/paper_stock_rebalance.py --as-of 2026-12-24
python3 LAS_STACK/casa/random_stress_test.py --simulations 100 --seed 7
python3 LAS_STACK/casa/train_market_ppo.py
python3 LAS_STACK/casa/train_stock_momentum.py
python3 LAS_STACK/casa/fetch_polymarket.py --limit 1500 --max-per-event 2
python3 LAS_STACK/casa/train_polymarket_mappo.py
python3 LAS_STACK/casa/train_pacing_mappo.py --updates 150
python3 LAS_STACK/casa/train_scheduler_mappo.py --updates 200
python3 LAS_STACK/casa/train_betting_mappo.py --updates 300
python3 LAS_STACK/casa/train_betting_trade_mappo.py --updates 120
python3 LAS_STACK/casa/fetch_epl.py
python3 LAS_STACK/casa/fetch_racing.py --from 2025-09-01 --to 2025-09-30 --delay 0.15 --cohort aw
python3 LAS_STACK/casa/fetch_racing.py --from 2024-05-01 --to 2024-09-30 --delay 0.25 --cohort legacy
python3 LAS_STACK/casa/racing_baseline.py --cohort aw
python3 LAS_STACK/casa/real_models.py
python3 LAS_STACK/casa/train_real_mappo.py --updates 150
python3 -m unittest discover -s LAS_STACK/casa -p 'test_*.py'
python3 LAS_STACK/casa/loop_runner.py --kind breaker --max-rounds 3 --patience 2
python3 LAS_STACK/casa/loop_runner.py --kind all --max-rounds 2          # homeo + app + breaker
bun run rps:web:dev      # Market Lab frontend on http://localhost:5177
bun run rps:web:build    # syncs dashboard data and builds LAS_STACK/horo/dist
```

**Market Lab web frontend (`horo/`):** Preact + signals + Vite, reading local
JSON only (no backend/auth). `bun run sync` runs `build_dashboard.py` then
`scripts/sync-data.ts` to build `public/app-data.json` from
`reports/dashboard.json`, `mappo_allocator_weights.csv`, `paper/daily_marks.csv`,
and `reports/daily_brief.md`. Tabs: Overview (regime, book, allocation history
chart, paper sparklines), Risk (guardrail checks, intervention counts, raw vs
risk-managed table, trade-reason log), Audit & graveyard (self-audit gates,
filterable strategy cards), Analyst (TL;DR, anomalies, full brief). `bun run
build` runs sync -> `tsc --noEmit` -> Vite build. Standalone package with its
own node_modules (`cd LAS_STACK/horo && bun install` once).

**Harness server (`LAS_STACK/horo/server.ts`, `bun run serve`):** allowlisted run
presets, eval gates, rules/memory/policy registry, and the autonomous loops.
Loop state lives in `mappo.sqlite` (`loops` table) and is exposed at
`GET /api/loops`; `POST /api/loops/:kind/stop` marks a loop cancelled and kills
its active run. Presets `loop:homeo`, `loop:app`, `loop:breaker`, `loop:all`
run `loop_runner.py` unattended (stop at max rounds / target / patience).

**Webhooks:** deliver LAS events (`run.finished`, `decisions.recorded`,
`loop.stopped`, `loop.triggered`, `webhook.test`) to JSON endpoints managed from
the dashboard at `#/apps` (`GET/POST/PUT/DELETE /api/webhooks`,
`POST /api/webhooks/:id/test`, delivery log in `las/data/webhooks.json`). Each
endpoint has optional `x-las-secret` signing and an event filter (`*` or a
comma-separated list). `LAS_WEBHOOK_URL` / `LAS_WEBHOOK_SECRET` still deliver as
an env-configured endpoint alongside stored ones. Trigger a loop from outside
with `POST /api/hooks/loop` body `{"kind":"homeo|app|breaker|all"}`; when
`LAS_WEBHOOK_SECRET` is set, send it as `x-las-secret` or a Bearer token.
Already-running loops return 409.

**Apps (`#/apps`):** store bearer-token connections for the shopG41 suite in
`las/data/apps.json` (0600, tokens redacted in API responses) and run actions
from the dashboard or API. `shopg41` connections call the store's MCP endpoint
`POST /api/mcp` (`blog.create`, `blog.publish`, `stores.create`, `stores.style`,
`products.create`, `webhooks.list`, …); `pigeon` sends email
(`/api/emails/send`); `coop` lists accounts/posts and creates/publishes social
posts (`/api/posts`). Routes: `GET/POST /api/apps`, `DELETE /api/apps/:id`,
`POST /api/apps/:id/run` with `{ "action": "blog.create", "params": {…} }`.
Orchestrator missions can use the `app.call` op
(`{ app|connection_id, action, params }`), which always pauses for approval
before running.

`bun run rps:backtest:commodities`, `bun run rps:backtest:stocks`,
`bun run rps:stage0`, `bun run rps:paper` and `bun run rps:train:market` run
those directly.

Equivalent shorthand from `ai/`: `bun run rps:bench [difficulty] [games] [policy]`,
`bun run rps:train:ppo`, `bun run rps:train:mappo`, `bun run rps:train:dagger`,
`bun run rps:fetch:polymarket`, `bun run rps:train:polymarket`.
From `rps/`: `bun run bench:rl`, `bun run train:ppo`, `bun run train:mappo`,
`bun run train:dagger`.

The trainer scripts resolve `ROOT` to `ai/las`, spawn the env servers
with `cwd=ROOT`, and default `--init/--out` to `weights/`. The TS env servers
import the deterministic market engine directly from `rps/src/engine/market/`
so rules never drift.

## Current accounting

Each of the 10 arena rounds starts with a fresh 2000c bankroll; match PnL is
cumulative (loss range -20000c to positive). The benchmark prints median, mean,
std, quantiles p05-p95, min/max, CVaR5/CVaR10, win/loss counts, win rate,
average win/loss, profit factor and large-loss count.

## Non-trading demo: Pigeon send pacing

`pacing_env.py` + `train_pacing_mappo.py` reuse the MAPPO stack (shared
factorized actor across seats, centralized critic over all mailboxes, per-seat
GAE, clipped PPO) on email send pacing: op = wait/send, stake = batch-size
bucket, shared domain reputation, bounces/complaints/backlog in the
risk-aware reward. 150 updates (~20s CPU), 30 eval episodes:

| policy      |  reward | delivered | bounces | complaints | burned mailboxes |
| ----------- | ------: | --------: | ------: | ---------: | ---------------: |
| learned     |    4.04 |     447.4 |    99.9 |       5.93 |             0.00 |
| heuristic   |   -7.19 |     256.0 |    35.7 |       1.67 |             0.00 |
| fixed 8     | -137.67 |     406.2 |   155.4 |       5.70 |            64.13 |
| always send | -133.88 |     404.3 |   153.7 |       8.67 |            60.87 |
| random      |  -65.47 |     403.7 |   121.1 |       6.70 |            30.13 |

## Non-trading demo: agent-task scheduler

`scheduler_env.py` + `train_scheduler_mappo.py` schedule four task slots with a
shared budget: tasks have difficulty, value and deadline; op = wait/run, stake =
effort tier with rising cost and success probability, masks block unaffordable
tiers. BC warm-start from the EV-aware heuristic, then MAPPO (200 updates,
~20s CPU, 30 eval episodes):

| policy     | reward | completed | expired |  runs | spent |
| ---------- | -----: | --------: | ------: | ----: | ----: |
| learned    |   8.54 |     10.27 |   17.17 | 12.17 | 23.86 |
| ev_aware   |   8.26 |      9.73 |   17.20 | 10.33 | 23.83 |
| match      |   8.07 |     10.23 |   17.10 | 10.73 | 23.76 |
| always_min |  -3.54 |     16.10 |   14.57 | 48.00 | 24.00 |
| always_max |  -4.19 |      4.33 |   18.20 |  5.00 | 24.00 |
| random     |   1.89 |      7.77 |   17.53 | 10.77 | 23.82 |

## Non-trading demo: matched betting across 3 UK/Ireland tracks

`betting_env.py` + `train_betting_mappo.py` reuse the MAPPO stack on a
Betfair-exchange-like horse-racing day across **Ascot, Newmarket and
Leopardstown** (6 races each, 18 races, 2 seats sharing exchange lay liquidity).
A bookmaker price boost creates back-and-lay value against the exchange lay
price; seats pick op (wait / matched / back-only / lay-only) x horse (up to 8)
x stake bucket (5-100% of max). Matched bets are equal-profit hedged after 5%
exchange commission, lay odds drift on fill (track-dependent), directional
bets carry variance and the reward penalises downside. This is a **simulated**
exchange, not Betfair historical data (live/historical Betfair data needs a key
and licence). BC warm-start from the EV heuristic (best positive edge > 1.5%,
60% of max stake) then 300 MAPPO updates (~46s CPU), 60 eval race days:

| policy         | reward |    pnl | bankroll | matched | back |  lay | drifted |
| -------------- | -----: | -----: | -------: | ------: | ---: | ---: | ------: |
| learned        |   3.82 |  39.76 |   1019.9 |   12.47 | 0.00 | 0.00 |    1.75 |
| ev_heuristic   |   3.81 |  39.09 |   1019.5 |   10.87 | 0.00 | 0.00 |    1.40 |
| always_matched | -56.33 | -353.7 |    823.2 |   32.40 | 0.00 | 0.00 |    3.97 |
| random         | -235.4 | -470.7 |    764.6 |    7.38 | 7.10 | 7.23 |    1.80 |
| wait           |   0.00 |   0.00 |   1000.0 |    0.00 | 0.00 | 0.00 |    0.00 |

Learning matches the heuristic (slightly more trades for ~same PnL) and avoids
backing/laying unhedged; it does not yet beat the heuristic by a real margin.

## Non-trading demo: pre-race exchange trading (more than matched bets)

`betting_trade_env.py` + `train_betting_trade_mappo.py` extend the 3-track day
to **4 pre-off ticks per race** (18 races = 72 steps) and allow more than
matched bets: back exchange, lay exchange, matched bookie+exchange, and
bookmaker back-only value bets (capped at 5% of bankroll). Exchange prices
start near (small mispricing) and converge toward the hidden true probability;
a noisy form signal is visible; exchange winnings pay 5% commission and all
positions settle at the race result. BC warm-starts a shared factorized actor
from the matched-only heuristic (100% max stake on positive ROI > 1.5%), then
120 MAPPO updates (~56s CPU). 200 fresh race days, totals over 2 seats (£1,000
each), reward includes downside/ruin penalties:

| policy          | reward |    pnl | matched | back_ex | lay_ex | bk_only | up days |
| --------------- | -----: | -----: | ------: | ------: | -----: | ------: | ------: |
| learned         |   4.28 |   43.3 |    6.87 |    0.00 |   0.00 |    0.00 |   97.5% |
| matched_only    |   5.91 |   59.1 |   10.57 |    0.00 |   0.00 |    0.00 |  100.0% |
| value_heuristic |   1.60 |   52.3 |    9.11 |    0.00 |   0.00 |    8.12 |   62.0% |
| book_value      |  -7.72 |   -2.2 |    0.00 |    0.00 |   0.00 |   15.98 |   43.0% |
| always_back     | -265.2 | -871.8 |    0.00 |   32.19 |   0.00 |    0.00 |    5.0% |
| random          | -220.7 | -702.2 |   20.85 |   21.44 |  20.50 |   20.75 |   20.0% |
| wait            |   0.00 |    0.0 |    0.00 |    0.00 |   0.00 |    0.00 |    0.0% |

Verdict: giving the agent more than matched bets did not add value here. The
learned policy used **only matched bets** (zero back/lay exchange, zero book
value) and stayed safe (97.5% up days, worst mean bankroll 995.9), but PPO
under-sampled marginal matches and landed below the matched-only heuristic
(−£15.8/day across the 2 seats, reward 4.28 vs 5.91). Naive book-value and exchange direction bets lost on
risk-adjusted reward; the value heuristic only survived on pnl mean because of
right-tail days. Caveat: simulated prices/noise, no bookmaker account limits or
gubbing, and the bookmaker cap is a stand-in for real stake limits.

## Real-data models + combined MAPPO (EPL + 3 UK/Ireland tracks)

Real data and real forecast models feeding the combined betting layer:

- **Data** (gitignored under `data/real/`): 2,660 EPL matches 2020-21..2025-26
  with results, B365 bookmaker 1X2 and Betfair Exchange (BFE) 1X2 prices
  (football-data.co.uk); **741 horse races / 7,460 runners** at Ascot,
  Newmarket and Leopardstown across May–Sep 2024 and May–Sep 2025 from
  Sporting Life result pages (real finish positions + SP odds). No features use
  future information; jockey/trainer/horse strike rates are causal.
- **Models** (`real_models.py`):
  - EPL: multinomial logistic on pre-match Elo/form/goal features, trained on
    2020-21..2023-24. Holdout logloss/Brier: 2024-25 model 0.995/0.596 vs B365
    0.971/0.579; 2025-26 model 1.036/0.623 vs B365 1.019/0.612 (accuracy 47.9%
    vs 48.9%). The model does **not** beat the market.
  - Horses: one conditional-logit winner model per track (SP, draw, weight,
    age, layoff, form, causal connections), trained on 2024, tested on 2025.
    Test logloss model vs SP-implied market: Ascot 2.017 vs 2.011 (97 races),
    Newmarket 1.790 vs 1.780 (184), Leopardstown 2.002 vs 1.903 (84). Again no
    market beat.
- **Combined env** (`real_market_env.py`): one bankroll per seat (2 seats)
  across both sports. Horse races allow only bookmaker value bets (no exchange
  prices exist for horses); EPL allows matched (B365 back + BFE lay with an
  assumed 2% lay spread), book value, back/lay exchange. Out-of-sample train
  events: 615 (380 EPL 2024-25 + 235 horse early 2025); test: 490 (360 EPL
  2025-26 + 130 horse later 2025). 150 MAPPO updates (~9s CPU), 27 test windows
  of 18 events, per-window values (both seats):

| policy       | reward |    pnl | pnl EPL | pnl racing | bankroll | matched |  book |
| ------------ | -----: | -----: | ------: | ---------: | -------: | ------: | ----: |
| learned      |   0.00 |   0.00 |    0.00 |       0.00 |   1000.0 |    0.00 |  0.00 |
| ev_heuristic |  -8.90 | +18.19 |  +19.24 |      -1.06 |   1009.1 |    0.00 | 22.74 |
| matched_only |   0.00 |   0.00 |    0.00 |       0.00 |   1000.0 |    0.00 |  0.00 |
| book_value   |  -8.90 | +18.19 |  +19.24 |      -1.06 |   1009.1 |    0.00 | 22.74 |
| random       | -75.90 | -251.5 |  -236.5 |     -15.03 |    874.3 |    5.04 | 10.52 |
| wait         |   0.00 |   0.00 |    0.00 |       0.00 |   1000.0 |    0.00 |  0.00 |

MAPPO learns **wait / abstain** (0 PnL, 0 reward) — on this real data the
model-EV heuristic loses risk-adjusted reward (train reward −14.82, pnl −32.0),
and no EPL matched arb exists at B365 vs BFE-lay (max matched ROI is negative
in both seasons). The heuristic's positive test pnl comes from EPL 2025-26
value bets and is not consistent with 2024-25 training. Verdict: real models
and real prices give no stable risk-adjusted edge; the policy correctly sits
out. Caveats: no bookmaker promos/free bets or stake restrictions, EPL lay
odds are approximated (BFE back × 1.02), EPL exchange liquidity assumed
£300/outcome, horse fields truncated to 8 shortest-SP runners, and the horse
models are small-sample (84–184 test races/track).

## Real-market backtest (free data)

Yahoo Finance rate-limits the local IP, so `casa/backtest_market.py` uses Binance
public daily klines (no API key): BTC, ETH, BNB, XRP, ADA and LTC, equal-weight
daily-rebalanced portfolio, 2019-01-01 to 2026-12-23, 10 bps/side cost, 40%
target vol, 1x max leverage. Signals are formed at close t and applied to day
t+1. Trend is a 20/100 SMA crossover; mean reversion is a 20-day price z-score
(contrarian). Short borrow/funding is not modelled.

| policy         |    CAGR |    Vol | Sharpe |   MaxDD |    Total |
| -------------- | ------: | -----: | -----: | ------: | -------: |
| buy & hold     |  40.66% | 71.67% |   0.84 | -75.67% | 1420.98% |
| vol target 40% |  21.60% | 39.67% |   0.69 | -58.71% |  375.85% |
| trend 20/100   |   6.56% | 32.94% |   0.36 | -60.82% |   66.05% |
| mean reversion | -26.82% | 23.83% |  -1.19 | -92.45% |  -91.72% |
| 50/50 combo    |  -9.00% | 17.56% |  -0.45 | -60.46% |  -52.87% |

Trend helped in down years (2022 -14.7% vs -62.0%; 2026 +22.7% vs -50.3%;
2025 +7.3% vs -12.9%) but gave up too much in bull years and was whipsawed; a
50/200 variant was worse (-12.73% CAGR). Mean reversion lost mostly to
shorting sustained trends and 49x/year turnover. So the simple rule teachers do
not yet justify a trading use case; next is a walk-forward RL allocator that
can choose regime/teacher and size with drawdown control.

## Commodity data (automatic)

No manual download is needed. `--source fred` pulls daily energy from FRED
(WTI, Brent, natural gas); `--source fred-monthly` pulls 14 IMF commodity
series (metals, grains, softs) through FRED. Both use public CSVs with no API
key and cache under `data/market/fred*`.

```sh
python3 casa/backtest_market.py --source fred --strategy systematic --eval-start 2001-01-01
python3 casa/backtest_market.py --source fred-monthly --strategy systematic --eval-start 1995-01-01
python3 casa/backtest_market.py --source fred-monthly --strategy walk-forward --eval-start 1997-01-01
python3 casa/backtest_market.py --source fred-index --symbols NASDAQCOM \
  --strategy walk-forward --long-only --eval-start 1975-01-01
python3 casa/train_market_ppo.py
```

### Systematic risk-parity trend + walk-forward

`--strategy systematic` is the portfolio method: multi-horizon trend ensemble
(3/6/12-month signs), inverse-volatility risk-parity weights, rolling 36-month
covariance forecast scaling the book to a **10% portfolio vol target**, gross
leverage cap 2x, and turnover costs. It is not an equal-weight sleeve test.
`--strategy walk-forward` chooses among lookback sets using only returns up to
each annual selection date, then scores the next unseen year.

Broad commodities (14 FRED/IMF series), 10 bps/side:

| system                              |   CAGR |    Vol | Sharpe |   MaxDD |    Total |
| ----------------------------------- | -----: | -----: | -----: | ------: | -------: |
| systematic fixed 3/6/12 (1995-2026) | 11.01% | 10.09% |   1.09 | -28.67% | 2705.76% |
| walk-forward selected (1997-2026)   | 10.79% | 10.02% |   1.08 | -24.29% | 2044.89% |
| teacher equal-weight baseline       |  4.76% |  6.69% |   0.73 | -23.38% |  340.90% |

Walk-forward selected `(3,12)` 25 times and `(3,6,12)` 6 times; it was not
tuned on the evaluation window. Other universes under the same walk-forward:

| universe                        | period    |   CAGR |    Vol | Sharpe |   MaxDD |
| ------------------------------- | --------- | -----: | -----: | -----: | ------: |
| all commodities                 | 1997-2026 | 10.79% | 10.02% |   1.08 |  -24.3% |
| softs                           | 1997-2026 | 10.87% | 10.10% |   1.08 |  -30.9% |
| metals                          | 1997-2026 |  6.88% | 10.12% |   0.71 |  -19.9% |
| grains                          | 1997-2026 |  1.31% | 10.63% |   0.18 |  -54.0% |
| daily energy (WTI/Brent/NatGas) | 2007-2026 | -1.15% | 10.51% |  -0.06 |  -47.7% |
| NASDAQCOM long-only             | 1975-2026 |  6.89% |  8.17% |   0.86 | -19.96% |
| 3 stock indexes long-only       | 2020-2026 |  0.68% |  9.06% |   0.12 |  -21.9% |

Stock index context: NASDAQCOM buy-hold over 1975-2026 is 12.28% CAGR / 20.70%
vol / 0.66 Sharpe / -77.9% maxDD, so long-only trend cuts drawdown sharply and
raises risk-adjusted return; the combined SP500/DJIA/NASDAQCOM sample starts in
2017 and the 2020-2026 walk-forward window was choppy (buy-hold 12.33% / 20.82%
/ 0.66 / -33.6%), so recent index trend performance is weaker. Crypto daily
walk-forward over 2020-2026 also worked (11.62% CAGR, 15.30% vol, 0.80 Sharpe,
-30.8% maxDD) but is not the primary universe.

### RL training (after walk-forward passed)

`train_market_ppo.py` trains on 1992-2011, selects checkpoints on 2012-2016
validation portfolio Sharpe, and evaluates the frozen best policy once on
2017-2026. It behavior-clones the systematic trend-ensemble teacher into five
position buckets `[-1, -0.5, 0, 0.5, 1]`, then fine-tunes with PPO on the
risk-aware `MarketEnv` reward, and evaluates with the same risk-parity
vol-target overlay. Saved artifact: `weights/market_ppo.json`.

| test 2017-2026                           |   CAGR |    Vol | Sharpe |   MaxDD |
| ---------------------------------------- | -----: | -----: | -----: | ------: |
| PPO seed 0 (selected iter 50, val 1.252) | 10.75% |  9.74% |   1.10 | -19.92% |
| PPO seed 1 (selected iter 35, val 1.102) |  9.52% |  9.83% |   0.98 | -20.50% |
| walk-forward systematic baseline         |  6.12% |  9.52% |   0.67 |  -24.3% |
| fixed 3/6/12 systematic baseline         |  5.03% | 10.02% |   0.54 |  -28.7% |

### CAGR research: long/flat breakout is the better commodity strategy

A wider research grid (breakout, cross-sectional momentum, MA crossovers,
breakout horizons/ensembles, target-vol leverage) showed **long-only monthly
breakout — hold while price is at a new high — clearly beats the trend ensemble
on CAGR**. Dev = FRED 14 commodities 1995-2014, OOS = 2015-2026, ETF = 17
commodity ETFs 2020-2026 next-open 25 bps; target vol 20%, max gross 2:

| system                    | FRED dev CAGR / DD | FRED OOS CAGR / Sharpe / DD | ETF CAGR / Sharpe / DD |
| ------------------------- | -----------------: | --------------------------: | ---------------------: |
| trend ensemble L/flat     |     18.3% / -46.9% |       12.5% / 0.60 / -57.1% |  22.0% / 0.93 / -27.4% |
| breakout 24m L/flat       |     26.0% / -29.6% |       26.9% / 1.08 / -27.4% |  29.4% / 1.22 / -22.6% |
| breakout 6/12/24 ensemble |     27.2% / -29.6% |       25.1% / 1.03 / -27.6% |  29.1% / 1.17 / -23.0% |

Breakout random stress on 100 random commodity ETF subsets/windows: median
CAGR 13.4% vs buy-hold 9.5%, beats buy-hold CAGR 69% / Sharpe 70%, median maxDD
-12.1% vs -15.7%. It fails on commodity-producer equity ETFs and stock ETFs
(5-8% CAGR vs 13% buy-hold), so use it on pure commodity universes, not equity
proxies. Optimising purely for CAGR with leverage: target vol 25% max gross 2
gives FRED OOS 30.9% CAGR / -34.0% DD and ETF 34.8% / -27.3%; target vol 30%
max gross 3 gives 39.8% / -40.4% DD and ETF 44.3% / -32.6%. Those are leverage
choices, not extra edge; the default 20% vol is the safer research baseline.

Run: `python3 casa/backtest_market.py --source fred-monthly --strategy breakout
--eval-start 2015-01-01` or `bun run rps:breakout`.

### Stage 0 tradable ETF test

`stage0_tradable.py` pulls 10 years of monthly ETF OHLC from stockanalysis.com
and tests the same fixed systematic method (17 commodity ETFs: DBC, GSG, GLD,
SLV, USO, BNO, UNG, DBA, CORN, WEAT, CANE, PPLT, PALL, DBB, DBO, DBE, DBP; 4
stock ETFs: SPY, QQQ, DIA, IWM). `next_open` fills at the following month's
open and holds to the next open (no same-close fill); costs are 10/25/50 bps
per side. Evaluation 2020-01 to 2026-11 after the 36-month covariance warmup.

| universe / mode                |   cost |       CAGR |        Vol |   Sharpe |      MaxDD |
| ------------------------------ | -----: | ---------: | ---------: | -------: | ---------: |
| commodity buy&hold EW          |      0 |      8.94% |     17.27% |     0.58 |     -25.5% |
| commodity L/S next_open        |     10 |      7.64% |     11.57% |     0.69 |     -16.1% |
| commodity L/S next_open        |     25 |      6.51% |     11.55% |     0.60 |     -19.4% |
| **commodity L/flat next_open** | **10** | **11.99%** | **12.41%** | **0.98** | **-14.1%** |
| **commodity L/flat next_open** | **25** | **11.19%** | **12.41%** | **0.92** | **-14.6%** |
| **commodity L/flat next_open** | **50** |  **9.87%** | **12.42%** | **0.82** | **-15.4%** |
| stock ETFs buy&hold EW         |      0 |     13.11% |     17.81% |     0.78 |     -25.4% |
| stock ETFs L/flat next_open    |     10 |      6.52% |      9.57% |     0.71 |     -10.5% |
| stock ETFs L/flat next_open    |     25 |      6.10% |      9.58% |     0.67 |     -11.1% |

Stage 0 verdict: **commodity ETFs pass** with the long/flat variant after
next-open execution and 50 bps stress (Sharpe 0.82, maxDD -15.4%), while
long/short fails the 0.7 Sharpe gate at 25 bps. Stock ETFs cut drawdown but do
not beat buy-hold on Sharpe over this 2020-2026 sample. This uses 10 years of
free ETF history rather than rolled futures, so roll yield/carry is still not
modelled.

Random stress test (`random_stress_test.py`) checks whether a full-set result
is broad or a lucky slice. Seed-7 run (100 samples each, 25 bps next-open):
commodity long/flat median Sharpe 0.67 vs buy-hold 0.60, maxDD -12.6% vs
-16.3%; stock long/flat median Sharpe 0.67 vs 0.70. Fresh seed-2027 run (150
samples) held the same picture: commodity long/flat 0.63 vs 0.59, beats
buy-hold Sharpe 53%, maxDD -12.6% vs -16.8%; stock long/flat 0.81 vs 0.81,
beats buy-hold Sharpe only 19%. New unseen commodity-producer ETFs (seed 2029,
150 samples): long/flat Sharpe 0.46 vs buy-hold 0.67, beats only 18%, while
maxDD is -8.6% vs -19.8%. So the robust finding is drawdown/risk control, not
standalone return alpha; long/short is weak across every test. Adjusting
parameters repeatedly on these same samples would overfit.

### Stage 1 paper ledger (switched to breakout)

`paper_rebalance.py` now defaults to long/flat **24-month breakout**, 20% target
vol, max gross 2, 25 bps/side, monthly signal and next-open fills. The previous
trend paper ledger is archived under `data/market/paper/ledger_trend_*.json`.
First breakout signal (Nov 2026) has 0/17 ETFs at a new 24-month high, so the
paper book is 100% cash, equity/nav 1.0000, with one zero-turnover fill recorded
at Dec 2026 open. Run monthly with `bun run rps:paper`; `--strategy trend`
keeps the old ensemble available for comparison.

### Research: volatility and fundamental stock trading

**Volatility:** tested VIX/VIX3M contango and VIX ETPs (SVXY/VIXY/VIXM/UVXY,
2020-2026 next-open 25 bps). SVXY buy-hold 8.36% CAGR / -41.8% DD; SVXY only in
contango 1.75% / -46.5%; long VIXY in backwardation -14.15%; UVXY -21.38%; SPY
with contango filter 11.68% vs SPY 14.42%; SPY 25% vol target 17.72% / -36.8%
DD (leverage, not edge). No robust standalone CAGR win.

**Fundamentals/P/E + indicators:** 25 large-cap stocks, as-filed annual EPS
from SEC XBRL (split-adjusted), SEC filing-date lag, 25 bps, next-open fills,
2020-2026 (36m covariance warmup; 22/25 had usable P/E, XOM missing). Baselines:
SPY 14.91% CAGR / Sharpe 0.74 / -25.9% DD; equal-weight 25-stock universe
17.19% / 1.05 / -22.3%. Best P/E+indicator variants at 20% target vol: rank
PE+mom12+rsi50 top10 16.84% / 0.82 / -34.1%; cheap10+px>ma12 14.50% / 0.81 /
-22.3%; cheap10+rsi<50 16.57% / 0.81 / -33.6%; P/E cheapest only 10.64% /
0.58 / -36.4%. None beats the equal-weight universe; 2020-2022 vs 2023-2026
is unstable (rank PE+mom12+rsi50: 5.5% CAGR then 26.6%). Raising target vol to
30% gives 21.6% CAGR but -47.8% DD. Verdict: no validated fundamental-stock
edge on this survivor-biased mega-cap universe; do not promote to paper/live.
Need delisted-inclusive universe, longer history, quarterly TTM EPS.

**Smart-rebalance expanded universe:** added 8 gold/silver miners (NEM, GOLD,
AEM, KGC, FNV, WPM, RGLD, PAAS) and 17 resource/defensive names to the core 25
(50 stocks, 25 bps, next-open, 2020-2026). Equal-weight expanded buy-and-hold:
21.16% CAGR / Sharpe 1.15 / -20.2% DD vs core 17.19% / 1.05 / -22.3%; gold 20%
sleeve 21.45% / 1.14 / -20.7%. Smart rebalancing improves it:

| rebalance rule            |       CAGR |   Sharpe |      MaxDD |
| ------------------------- | ---------: | -------: | ---------: |
| EW expanded 50            |     21.16% |     1.15 |     -20.2% |
| EW + 12m momentum > 0     |     22.11% |     1.23 |     -16.3% |
| EW top 20 by 12m momentum |     23.48% |     1.19 |     -17.5% |
| EW top 30 by 12m momentum |     23.04% | **1.27** |     -18.9% |
| EW top 12 by 12m momentum | **30.08%** |     1.25 | **-13.9%** |
| EW top 10 by 12m momentum |     27.87% |     1.13 |     -18.6% |

At 50 bps/side, top 12/20/30 momentum still 21-26% CAGR. Top-20/30 subperiods
hold (20.9-26.8% CAGR in 2020-2022 and 2023-2026); P/E overlay still lags the
momentum rebalance. This is a survivor-biased expanded stock universe, not live
proof; do not switch paper from commodity breakout without a pre-registered
forward test.

Paper stock ledger (`data/market/paper/stock_momentum_ledger.json`) initialized
on the expanded 50-stock top-12 12m momentum equal-weight strategy: signal Nov
2026 filled at Dec 2026 open, 25 bps, target 12 names, paper equity 0.9975 and
nav 0.9652 as of 2026-12-24. Kept separate from the commodity breakout ledger;
run monthly with `python3 casa/paper_stock_rebalance.py`.

**Pair trading:** daily adjusted prices on the expanded 50 stocks, ~5 years
available, rolling formation 126/252 trading days, monthly rebalance, top 5/10/20
unique pairs by spread z-score, beta-neutral, next-open fills, 25 bps/side.
Original grid: all 24 variants **negative**; best was f252 K10 z1.5 at -2.50%
CAGR / -22.0% maxDD (turnover 18.3x/y).

Revised v2 (same-sector filter, holds 21/63/126 days, half-life<=60, gross vs
net, direction +1=reversion / -1=momentum): best same-sector **spread
reversion** (formation 252, hold 63 days, top-K 10, entry |z|>=2.5) is **+5.82%
net CAGR / Sharpe 0.69 / -12.6% maxDD / 4.2x turnover**, gross +6.95% (25 bps
costs). Best reversion at 126-day hold is +2.68% net; momentum is weaker. Still
far below the stock momentum/EW strategies (20-30% CAGR), so pair trading
remains research-only, not promoted to paper.

### Good-strategy teacher training

**Expanded panel retrain (100 stocks monthly + daily cache, 17 commodities including WTI/Brent/NatGas):**

- Commodity PPO breakout (`weights/market_breakout_ppo_wide.json`, 17 series,
  train 1997-2011, val 2012-2016, test 2017-2026, 20% target vol): test **26.82%
  CAGR / 27.14% vol / Sharpe 1.01 / -37.7% DD** vs breakout baseline 26.32% /
  27.05% / 1.00 / -36.9%. Unseen 17 commodity ETFs (2020-2026 next-open, 25 bps):
  breakout rule **29.40% CAGR / 23.57% vol / Sharpe 1.22 / -22.6% DD**.
- Stock momentum ranker on wider 100 stocks (`weights/stock_momentum_policy_wide.json`,
  train 2018-2021, val 2022-2023, test 2024-2026): val Sharpe 1.026; test **35.35%
  CAGR / 23.41% vol / Sharpe 1.42 / -13.9% DD** vs exact top-12 teacher 35.58% /
  23.24% / 1.44 / -12.9%. Base ranker on the 50 unseen names (2024-2026): **24.12%
  CAGR / 15.28% vol / Sharpe 1.50 / -8.6% DD**, exactly matching unseen top-12
  teacher 24.12%.

Retrained with the earlier validated strategies as teachers:

- Commodity PPO (`train_market_ppo.py --teacher breakout --target-vol 0.20`,
  artifact `weights/market_breakout_ppo.json`): BC + PPO on 14 FRED commodity
  series, train 1992-2011, val 2012-2016, test 2017-2026. Test: **31.79% CAGR /
  26.85% vol / Sharpe 1.17 / -27.4% maxDD**, matching the breakout 24m baseline
  31.80% (BC learned the breakout rule; validation selected iteration 35).
- Stock ranker (`train_stock_momentum.py`, artifact
  `weights/stock_momentum_policy.json`): MLP ranker trained on expanded
  50-stock top-12 12m momentum teacher, train 2018-2021, val 2022-2023, test
  2024-2026. Validation Sharpe 0.840; test **31.49% CAGR / 21.57% vol / Sharpe
  1.39 / -13.9% maxDD**, identical to exact top-12 momentum teacher 31.49% on
  test. Cross-sectional ranker learns the teacher; no extra alpha yet.

**Meta-allocator over good strategies:** `train_meta_allocator.py` trains a
linear softmax policy on commodity breakout (FRED 14) + expanded 50-stock top-12
momentum + cash using prior-month sleeve features (mom spreads, vol spread,
correlation), train 2018-09..2021-12, val 2022-2023, test 2024-2026, 10 bps
meta turnover. Including cash selected l2=0.01/epoch25: test 32.31% CAGR /
17.21% vol / Sharpe 1.73 / -7.8% DD (underperforms 50/50: 47.48% / 1.83 /
-7.9% and inverse-vol: 40.58% / 1.94 / -7.3%). Changing to `--no-cash`
improved test to 44.64% / 23.11% / 1.73 / -9.1% (val 31.31% / 1.58), still
behind 50/50 CAGR and inverse-vol Sharpe. Verdict: trained meta-allocator did
not beat simple blends; keep static inverse-vol or 50/50 as benchmark, do not
promote the meta model to paper.

Keys are read from `ai/.env` (`TWELVEDATA_API_KEY`, `EODHD_API_KEY`,
`ALPHAVANTAGE_API_KEY`, `FINNHUB_API_KEY`, `TIINGO_API_KEY`).

- Tiingo: **US only** (UK `.LON`/`.LSE` symbols not found); key verified with
  full daily history (`AAPL` 2015-2026). Hourly free quota stopped after 42
  US daily-symbol downloads; report in `data/market/panel/tiingo_fetch_report.json`.
- Twelve Data: US symbols work; UK symbols require paid tier.
- Alpha Vantage: UK `.LON` works; first run fetched 20 FTSE100 monthly histories
  (`data/market/stocks_global/`) before daily quota; report in
  `data/market/panel/uk_fetch_report.json`.
- EODHD: UK `.LSE` worked in test but free quota exhausted quickly; daily quota
  can resume next window.
- Finnhub/Tiingo issue: Finnhub key returned invalid-token; Tiingo is valid.
- US monthly panel expanded to **300 long-history S&P 500 constituents**
  (`data/market/panel/us300_tickers.json`); remaining names exceed 10y history
  were skipped (219 candidates tried after existing 100).
- Run `bun run rps:fetch:global` / `python3 casa/fetch_global_panel.py` to resume
  UK quota-dependent fills.

### Wider market evaluation (US300 + UK partial)

US 300 long-history S&P 500 names, monthly 2018-08..2026-12 (25 bps next-open):

| strategy                    |  full CAGR | full vol | full Sharpe | full maxDD | 2024-26 CAGR | 2024-26 maxDD |
| --------------------------- | ---------: | -------: | ----------: | ---------: | -----------: | ------------: |
| EW buyhold                  |     15.75% |   17.98% |        0.91 |     -25.9% |       18.53% |         -7.6% |
| top12 12m momentum          | **27.61%** |   30.96% |        0.95 |     -31.4% |       34.60% |        -31.4% |
| top20 12m momentum          |     25.92% |   26.33% |        1.01 |     -25.3% |   **37.31%** |        -20.6% |
| top30 12m momentum          |     22.69% |   22.58% |        1.03 |     -23.2% |       33.41% |        -15.1% |
| ranker trained on 100 → 300 |     19.47% |   24.06% |        0.86 |     -27.7% |       36.33% |        -21.9% |

Rules transfer to 300 names (top20/30 improve Sharpe/DD vs top12); the 100-stock
ranker degraded on the wider universe (19.47% full vs 27.61% teacher), so it was
retrained on 300.

**Retrained on 300 names** (`weights/stock_momentum_policy_us300.json`,
`--universe us300 --top-n 12`, train 2019-2021, val 2022-2023, test 2024-2026):
validation best epoch 20 Sharpe 1.079 / CAGR 29.34% / -20.3% DD; test **36.12%
CAGR / 30.60% vol / Sharpe 1.17 / -24.6% DD** vs exact top-12 teacher 30.60%
CAGR / 31.78% vol / 1.01 Sharpe / -31.8% DD. **Caveat:** this is a
current-constituent universe; the point-in-time survivorship check below shows
the edge largely disappears once historical membership is enforced.

**Later months + unseen names (Dec 2026 check):**

- US300 ranker 2025-2026: 19.93% CAGR / 31.21% vol / 0.74 Sharpe / -24.6% DD;
  2026 alone: -0.80% CAGR / 44.16% vol / 0.18 Sharpe / -24.6% DD — weak 2026,
  so the 2024-26 test result is carried by 2024-2025.
- US 80 unseen S&P 400 midcaps (2024-2026): EW **18.14% CAGR / 1.28 Sharpe /
  -13.9% DD**; top12 momentum 16.43% / 0.80 / -17.4%; top20 momentum 7.72% /
  0.50 / -16.3%; ranker top12 13.01% / 0.65 / -20.2%. Momentum/ranker do **not**
  beat EW on unseen midcaps in this window — do not assume the 300-name edge is
  size-agnostic.
- UK partial panel now 21 usable FTSE100 names (22/100 fetched; 2019-07..2026-11,
  recent 2024-2026): EW 20.42% CAGR / 1.76 Sharpe / -5.0% DD; top3 momentum
  34.06% / 1.57 / -16.5%; ranker top3 34.77% / 1.60 / -16.0%; top8 momentum
  23.73% / 1.65 / -12.6%. Still small-sample/quota-limited but the ranker
  transfers to unseen UK large caps.

**Other asset classes (2018-08..2026-12 unless noted, 25 bps next-open):**

- Broad/sector/commodity ETFs (34 symbols): EW 11.40% CAGR / 0.66 Sharpe /
  -32.2% DD; top3 momentum 19.19% / 0.75 / -40.6%; top5 18.47% / 0.74 / -39.2%.
  Recent 2024-26 EW 17.05% / 1.07 / -12.8% vs top5 20.85% / 0.74 / -39.2% —
  momentum raises return but much worse drawdown/Sharpe.
- Volatility ETPs (SVXY, VIXY, VIXM, UVXY): all negative over full period
  (EW -24.47% CAGR / -0.45 Sharpe / -95.0% DD; best top2 -8.20% / -0.18 /
  -66.6%). Do not trade this basket with these rules.
- Crypto monthly (6 majors, 2018-05..2026-12): EW 46.54% CAGR / 0.77 Sharpe /
  -69.4% DD; top2 momentum 30.51% / 0.64 / -81.9%. Recent 2024-26 EW 6.68% /
  0.38 / -61.7%; top2 -5.29% / 0.16 / -64.9%. Momentum does not beat EW and
  drawdowns are extreme.

**Trending micro-cap crypto (Phantom-style feed):**

Phantom's trending feed is live-only; there is no free historical "what was
trending on date X" dataset. `casa/fetch_trending_microcaps.py` archives
GeckoTerminal's free Solana trending pools forward under
`data/market/trending/` (filtered FDV `$100k-$50M`, liquidity at least `$30k`,
24h volume at least `$100k`, age at least `6h`, max 10). First snapshot
2026-12-24 picked 10 micro-caps (e.g. QAVVI $0.36M FDV / -44% 24h, PLAY $0.29M
/ +2678% 24h, CLAUDIA $7.9M). Any backtest of today's trending names would be
survivorship-biased; this archive is the honest starting point for forward paper
evaluation, with fees, slippage and rug risk still unmodeled.

**Stock momentum stress tests (US300, 2018-08..2026-12, 25 bps):**

| variant             |   CAGR |    vol | Sharpe |  maxDD |   CVaR5 | turn/y |
| ------------------- | -----: | -----: | -----: | -----: | ------: | -----: |
| top12 EW            | 27.61% | 30.96% |   0.95 | -31.4% | -19.40% |    6.4 |
| top20 EW            | 25.92% | 26.33% |   1.01 | -25.3% | -16.01% |    6.5 |
| top30 EW            | 22.69% | 22.58% |   1.03 | -23.2% | -13.80% |    6.0 |
| top20 inverse-vol   | 21.01% | 24.19% |   0.91 | -22.3% | -14.22% |    7.9 |
| top20 regime filter | 21.43% | 23.85% |   0.94 | -31.4% | -14.63% |    6.2 |
| top20 sector cap3   | 20.04% | 22.46% |   0.93 | -25.0% | -13.91% |    7.1 |
| top30 sector cap3   | 19.86% | 19.48% |   1.03 | -20.3% | -11.81% |    6.7 |
| top20 quarterly     | 27.29% | 26.61% |   1.05 | -23.8% | -15.66% |    3.5 |

Bootstrap 90% intervals are wide (top20 EW CAGR `[9.8%, 42.9%]`, Sharpe
`[0.49, 1.60]`). Costs at 100 bps still leave top20 at 20.07% CAGR / 0.83
Sharpe. Inverse-vol, SPY 12m regime and sector caps cut return without improving
full-period Sharpe; quarterly rebalance is the cleanest improvement (higher
Shaper, half the turnover). Recent 2024-26 top20 37.31% / 1.31; top30 sector
cap3 28.44% / 1.67 / -11.2% DD.

**Commodity breakout robustness (17 ETFs, 2020-01..2026-12, 25 bps):**

`casa/research_commodity_robustness.py` result:

| variant              |       CAGR |    vol | Sharpe |  maxDD |   CVaR5 | turn/y |
| -------------------- | ---------: | -----: | -----: | -----: | ------: | -----: |
| baseline 24m 20% vol | **29.40%** | 23.57% |   1.22 | -22.6% | -10.38% |   13.0 |
| lookback 12m         |     27.52% | 24.52% |   1.12 | -22.5% | -11.07% |   14.8 |
| lookback 18m         |     27.93% | 23.83% |   1.16 | -22.7% | -10.38% |   13.4 |
| lookback 36m         |     27.57% | 22.95% |   1.18 | -19.6% | -10.32% |   11.7 |
| target vol 15%       |     22.14% | 17.82% |   1.22 | -17.3% |  -7.79% |    9.8 |
| target vol 25%       |     34.83% | 28.27% |   1.20 | -27.3% | -12.87% |   15.8 |
| max gross 1.0x       |     17.93% | 16.99% |   1.06 | -16.9% |  -9.35% |    9.4 |
| equal-weight 24m     |     30.54% | 23.99% |   1.24 | -22.2% | -10.23% |   12.4 |

Costs matter: 25/50/100/150 bps gives 29.40%/25.31%/17.47%/10.05% CAGR
(Sh 1.22/1.08/0.79/0.51). Recent 2024-26 baseline 52.35% CAGR / 1.78 Sharpe /
-22.6% DD. Random subset + random 2/3/4y window (80 sims): median CAGR 20.1%
(p10 8.2%, p90 45.7%), median Sharpe 1.02, median maxDD -11.6%, 99% positive
CAGR and 80% beat buy-hold Sharpe. ETF basket check: 4/17 had negative total
return 2020-26 (UNG -93%, WEAT -41%, CANE -17%, CORN -9%); basket only includes
current ETFs, so closed/merged commodity ETFs are still a residual survivorship
gap. Long-history FRED/IMF 17-series close-to-close: full 1997-2026 22.07% CAGR
/ 0.96 Sharpe / -38.1% DD; OOS 2015+ 20.70% / 0.88 / -38.1% (24m
lookback), similar for 18m/36m, weaker for 12m. Robust edge, but realistic ETF
costs and the ETF/roll-survivorship caveat must stay explicit.

**Breakout upgrade + futures test (`casa/research_breakout_upgrade.py`):**

Tested 12 variants across 17 ETFs (next-open), 20 continuous CME futures
(monthly first-open -> next-open; CL/BZ/NG/GC/SI/PL/PA/HG/ZC/ZS/ZW/KC/SB/CT/
LE/HE/ZL/ZM/RB/HO, 10y Yahoo bars), and 17 FRED/IMF series (1998-2026). Design
2020-23 vs holdout 2024-26 kept separate:

| variant              |   ETF 2020-23 |   ETF 2024-26 | Futures 2020-23 | Futures 2024-26 | FRED OOS 2015+ |
| -------------------- | ------------: | ------------: | --------------: | --------------: | -------------: |
| baseline 24m monthly | 15.27% / 0.77 | 52.35% / 1.78 |   27.89% / 1.13 |   34.76% / 1.21 |  20.70% / 0.88 |
| equal-weight 24m     | 15.43% / 0.77 | 55.29% / 1.81 |   27.11% / 1.08 |   25.47% / 0.96 |  14.73% / 0.67 |
| quarterly rebalance  |  8.47% / 0.48 | 24.49% / 1.04 |   18.48% / 0.81 |   26.92% / 1.09 |   7.41% / 0.39 |
| hysteresis 24m/12MA  | 15.67% / 0.73 | 55.08% / 1.77 |   12.19% / 0.56 |   31.08% / 1.09 |  13.26% / 0.59 |
| trade band 2%        | 15.61% / 0.78 | 52.35% / 1.78 |   27.88% / 1.13 |   35.08% / 1.22 |  20.82% / 0.88 |
| lookback 36m         | 13.67% / 0.69 | 50.13% / 1.85 |   21.77% / 0.90 |   24.36% / 1.05 |  18.14% / 0.80 |
| cov window 24m       | 14.17% / 0.75 | 55.38% / 1.81 |   28.22% / 1.13 |   33.56% / 1.17 |  18.27% / 0.81 |

(Each cell CAGR / Sharpe.) **No variant consistently beats the 24m monthly
baseline across all three panels**: quarterly rebalance and hysteresis cut
turnover (~13/y -> 4-6/y) but lose too much return, especially on futures and
FRED; equal-weight helps ETFs but hurts futures; trade bands barely change
turnover because risk-parity weights move often; 24m cov/vol is noise-level.
Futures independently confirm the baseline edge (27.89% CAGR / 1.13 Sharpe
design, 34.76% / 1.21 holdout), though continuous futures have roll gaps and
no contract-multiplier/commission modeling. Cost sensitivity on futures:
baseline 25/50/100 bps = 27.9/24.1/16.7% design, 34.8/29.7/20.1% holdout.
Verdict: keep baseline 24m risk-parity 20% vol monthly in paper; do not switch
to lower-turnover variants. Added `casa/fetch_futures_daily.py` fetches for 11
more contracts (CL/BZ/NG/GC/SI/PL/PA/HG/ZC/ZS/ZW/KC/SB/CT/LE/HE/ZL/ZM/RB/HO).

**Researchable 10Y SQLite export (`reports/commodity_breakout_10y.sqlite`):**

`casa/export_research_sqlite.py` builds a ~2MB SQLite database (plus
`commodity_breakout_10y.md` query guide) from the same model:

- **futures** (20 continuous CME futures, 20Y daily resampled monthly, next-open):
  trailing 10Y active window `2016-11..2026-10`: 20.15% CAGR / 23.57% vol /
  0.90 Sharpe / -22.9% maxDD / 12.6x turnover; active_all 2011-07..2026-10:
  11.19% CAGR / 0.60 Sharpe / -34.2% DD.
- **etf** (17 ETFs, 10Y dataset; 36m warmup -> active 2020-01): trailing 10Y
  dataset `2016-12..2026-10` 19.44% CAGR / 0.99 Sharpe / -22.6% DD (119
  months incl cash warmup); active_all 2020-01..2026-10 29.40% / 1.22 / -22.6%.
- **fred_spot** (17 FRED/IMF series, close-to-close): trailing 10Y
  `2016-12..2026-11` 24.17% CAGR / 0.94 Sharpe / -38.1% DD; full 2000-03..2026-11
  24.07% / 1.00 / -38.1%.
- Tables: `performance`, `monthly_portfolio`, `monthly_asset_weights`, `trades`,
  `yearly_returns`, `drawdown_episodes`, `asset_summary`, `cost_sensitivity`,
  `variant_results`, `panels`, `assets`, `parameters`, `meta`.
- Example SQL queries are in the README section of `commodity_breakout_10y.md`;
  regenerate with `bun run rps:research:sqlite`.

**RPS pretraining -> unified market model (2026-12-24):**

`casa/experiment_rps_pretrain_market.py` collected 30 RPS expert episodes (2,415
steps), behavior-cloned a 657-dim RPS actor with a shared tanh trunk (train/val
op accuracy 0.82/0.80, val CE 1.575), then compared that trunk initialization
against random init for an identical pooled commodity-futures market gate
(3,940 asset-months; train 2007-17, val 2018-21, test 2022-26, external ETF
2020-26; 5 seeds each).

| init          | val AUC | futures test AUC | ETF AUC | futures CAGR | futures Sharpe | futures DD | ETF CAGR | ETF Sharpe | ETF DD |
| ------------- | ------: | ---------------: | ------: | -----------: | -------------: | ---------: | -------: | ---------: | -----: |
| random        |   0.586 |            0.541 |   0.536 |       20.88% |           1.02 |     -17.8% |   27.99% |       1.28 | -19.7% |
| RPS trunk     |   0.585 |            0.551 |   0.548 |       22.24% |           1.08 |     -16.7% |   27.04% |       1.24 | -20.3% |
| rule baseline |       — |                — |       — |       20.81% |           0.91 |     -22.9% |   29.40% |       1.22 | -22.6% |

RPS pretraining gives a small futures OOS AUC/Sharpe lift but fails the ETF
AUC >= 0.55 gate (0.548) and does not beat random init on ETF risk-adjusted
return (1.24 vs 1.28); random-init gate also fails both AUC >= 0.55 gates.
`casa/unify_market_model.py` therefore promotes neither gate and writes one
canonical artifact `weights/unified_market_model.json` with **only commodity
breakout active**; RPS trunk preserved at `weights/rps_pretrained_trunk.json`,
RPS policy kept as separate game task, old market weights marked retired
research/benchmarks, and `reports/unified_market_model.md` records gates.
Inference wrapper `casa/unified_market_model.py` matches baseline rule positions.
Commands: `bun run rps:research:rps-pretrain`, `bun run rps:unify:market`.

**Joint multi-task unified v0 (`weights/unified_model_v0.json`):** Rather than
only transferring a frozen trunk, `casa/train_unified_model.py` jointly trains one
shared tanh trunk on RPS expert BC and pooled commodity-futures market gate
data (task-specific input projections + heads). 30 RPS episodes / 2,415 steps;
market 3,940 asset-months; 3 seeds, 60 epochs; old weights untouched. Results
mean over seeds: RPS val op accuracy 0.749; market val/test/ETF AUC
0.589/0.542/0.547; futures test CAGR 20.22% / Sharpe 1.00 / DD vs baseline 20.81%
/ 0.91 / -22.9%; ETF CAGR 28.17% / Sharpe 1.25 vs baseline 29.40% / 1.22 /
-22.6%. Fails OOS AUC >= 0.55 gates, so status research-only and active false;
old 19 weights preserved; active inference remains rule commodity breakout.
Candidate metrics in `data/market/panel/unified_model_v0_results.json`.

**Pooled unified v1 (failed gates):** `casa/train_unified_model_v1.py` expanded
training to 55,145 rows: RPS 2,415 + 20y futures 3,940 + FRED long commodities
5,661 + PIT S&P 500 stock-months 45,544; train <=2021 (24,773), val 2022-23
(12,407), test 2024-26 (17,965); 3 seeds x 30 epochs. Mean RPS val op accuracy
0.680; test AUC all 0.532 (futures 0.499, FRED 0.529, stocks 0.534, external
ETF 0.550); gated futures test mean CAGR 3.52% / Sharpe 0.16, ETF 12.96% /
0.72. All four promotion gates failed, so `weights/unified_model_v1.json` is
research-only and inactive; active inference remains rule commodity breakout.
Command: `bun run rps:train:unified:v1`.

**RPS personality + skills (`weights/rps_personality_skills.json`):**
`casa/train_rps_personality.py` collected 3 personas (conservative/balanced/
aggressive, stake-extreme remapping within legal masks) x 3 skills (easy/
medium/hard) x 4 episodes = 3,107 steps. Conditioned actor uses shared trunk +
persona embedding + skill embedding + factorized op/contract/stake heads.
Validation op accuracy **0.824**, best val CE 1.001; per-cell op accuracy
0.76-0.90, conservative/aggressive stake accuracy ~1.0. Exported embeddings and
actor weights for RPS game; separate from market v2 (no forced transfer).
**RL fine-tune (`casa/train_rps_personality_rl.py`):** loaded the BC actor into a
conditioned PPO agent and ran 3 updates x 128 steps on actual RPS arena reward.
Before vs after 2-seed eval means: conservative/easy -520→-658, balanced/easy
511→942, balanced/medium 5230→5052, aggressive/easy 16156→14183, aggressive/
medium -374→-2140; many cells unchanged/noisy. RL did not consistently improve
personas/skills — keep BC artifact as reference, RL artifact research-only.

**MAPPO market v2 residual allocator (`weights/mappo_market_allocator_v2.json`):**
`casa/train_mappo_allocator_v2.py` implements the core redesign: base capped
inverse-vol 15% teacher; 3 agents output residual weight deltas
`[-10%,-5%,0,+5%,+10%]` via shared GRU over a 6-month window; deterministic
projection enforces non-negative, crypto <=10%, gross <=100%; central critic
predicts per-agent values and each agent gets shared utility plus leave-one-out
difference reward. Walk-forward train 2019-02..2021-12, val 2022-23, test
2024-26. Default 20-update run: val 12.65% CAGR / 0.92 Sharpe / -7.9% DD vs
teacher 14.17% / 0.99 / -7.9%; test 32.27% / 1.51 / -18.6% (identical to
teacher; 60-update run reached 34.92% / 1.51 / -21.0% but worse val). Policy
collapses close to zero residual; still research-only, not promoted.
Command: `bun run rps:train:mappo:allocator:v2`.

**Rule-based multi-asset trend (2020-02..2026-10, 25 bps):**

| portfolio                              |   CAGR |    vol |   Sharpe |  maxDD |   CVaR5 |
| -------------------------------------- | -----: | -----: | -------: | -----: | ------: |
| SPY buyhold                            | 15.89% | 17.25% |     0.95 | -23.3% |  -9.97% |
| 50/50 commodity+stocks                 | 25.40% | 21.03% |     1.19 | -22.6% | -11.27% |
| 50/50 commodity+bonds                  | 13.29% | 12.25% |     1.08 | -14.5% |  -4.98% |
| 1/3 commodity/stocks/crypto            | 34.30% | 26.90% |     1.24 | -16.6% | -11.20% |
| 1/3 commodity/bonds/crypto             | 26.13% | 20.84% |     1.22 | -13.5% |  -8.42% |
| 1/4 each all sleeves                   | 24.97% | 19.92% |     1.23 | -12.9% |  -8.17% |
| 3-sleeve inverse-vol 15% vol target    | 24.38% | 18.29% | **1.29** | -13.7% |  -8.66% |
| 4-sleeve inverse-vol 12/15% vol target | 10.56% | 11.45% |     0.94 |  -9.6% |  -6.39% |

Sleeves: 17 commodity ETFs 24m breakout 20% vol, **point-in-time S&P 500 top20
12m momentum** (629 fetched histories -> updated 648 and 94.8% member-month
coverage), BTC/ETH 12m time-series trend, and TLT/IEF 12m trend as bonds.
Allocation uses only trailing sleeve returns (6-12m, walk-forward). Evaluation
starts 2020-02 because commodity breakout needs its 36m covariance warmup;
sleeve returns before that are flat. Bonds did not help: TLT/IEF trend sleeve
returned -2.50% CAGR / -0.44 Sharpe / -21.4% DD over the window; 4-sleeve
inverse-vol overcrowded low-vol bonds and collapsed to ~10.5% CAGR. Static 1/3
commodity/bonds/crypto and 1/4 all sleeves cut maxDD to -13.5%/-12.9% but return
less than 3-sleeve inverse-vol 15% or static commodity+stocks 50/50. Recent
2024-26: 3-sleeve inverse-vol 15% 33.47% CAGR / 1.57 Sharpe; 50/50
commodity+stocks 39.97% / 1.62; 50/50 commodity+bonds 21.94% / 1.51. Keep the
3-sleeve 15% target or simple 50/50 as benchmark; do not use 4-sleeve
inverse-vol.

**First market MAPPO allocator (`weights/mappo_market_allocator.json`):**

Default crypto cap is **10%** (`--crypto-cap 0.10`): any crypto weight above the
cap is redistributed proportionally to commodity/stocks (if both zero, split
evenly). Three cooperative sleeve agents (commodity, PIT stocks, crypto) share
an actor over 11 weight buckets; a central critic sees all three observations.
Each agent sees own 1/3/12m returns, 12m vol/drawdown plus shared trend breadth,
average correlation and equal-weight portfolio stats. Reward = log return minus
downside penalty and 25 bps turnover cost. Warm-started by BC to the capped
inverse-vol 15% teacher, then MAPPO (25 updates, LR 1e-3, BC-KL 0.1, 24
episodes/update, 18-month random windows). Train 2019-02..2021-12, validation
2022-23, test 2024-26 scored once:

| strategy                  | period                |   CAGR |    vol | Sharpe |  maxDD |   CVaR5 | turn/y |
| ------------------------- | --------------------- | -----: | -----: | -----: | -----: | ------: | -----: |
| MAPPO allocator (10% cap) | full 2019-02..2026-10 | 13.42% | 15.87% |   0.88 | -13.3% |  -8.84% |    3.2 |
| inverse-vol 15% + cap     | full                  | 17.44% | 18.62% |   0.96 | -18.6% | -11.00% |    1.1 |
| MAPPO allocator (10% cap) | test 2024-26          | 19.45% | 16.60% |   1.16 | -10.9% |  -6.00% |    2.8 |
| inverse-vol 15% + cap     | test 2024-26          | 32.27% | 19.97% |   1.51 | -18.6% |  -7.55% |    0.7 |

MAPPO validation best update 5 Sharpe 1.036 (BC checkpoint 0.726). With the
10% cap, it still lowers drawdown vs teacher but earns less CAGR and gives up
much of the bull-test upside; latest 2026-10 explanation: `mixed` regime,
weights commodity 0.10 / stocks 0.10 / crypto 0.10 / cash 0.70 (trend breadth
0.67, avg corr 0.05, equal-weight 12m +18.2%). Outputs:
`data/market/panel/mappo_allocator_results.json`,
`mappo_allocator_weights.csv`; research only, not promoted to paper. Prior
uncapped run for comparison: full 23.39% CAGR / 1.46 Sharpe / -9.1% DD, test
20.22% / 1.50 Sharpe / -4.8% DD.

**Risk engine with visible guardrails:**

`casa/risk_engine.py` enforces liquidity/concentration cap (max 40% per sleeve and
ADV participation cap at $100M capital), 10% crypto cap, drawdown budget /
circuit breaker (-10% halves book, -20% goes flat), ex-ante vol target (15%),
historical CVaR cap (-8% monthly) and max gross 100%. `casa/research_risk_engine.py`
applies it walk-forward to raw MAPPO and teacher weights:

| book / period             |   CAGR |    vol |   Sharpe |     maxDD |      CVaR5 | turn/y |
| ------------------------- | -----: | -----: | -------: | --------: | ---------: | -----: |
| MAPPO raw full            | 13.42% | 15.87% |     0.88 |    -13.3% |     -8.84% |    3.2 |
| MAPPO risk-managed full   | 11.81% | 12.04% | **0.99** | **-8.7%** | **-5.56%** |    2.1 |
| MAPPO raw test 2024-26    | 19.45% | 16.60% |     1.16 |    -10.9% |     -6.00% |    2.8 |
| MAPPO risk-managed test   | 17.75% | 12.99% | **1.33** | **-6.3%** | **-3.47%** |    2.1 |
| teacher raw test 2024-26  | 33.70% | 19.77% |     1.58 |    -13.7% |     -5.83% |    0.7 |
| teacher risk-managed test | 32.91% | 18.79% | **1.62** |    -15.4% |     -6.38% |    0.9 |

Guardrail interventions in the MAPPO full backtest: position_cap 44,
drawdown_budget 10, vol_target 25, cvar_cap 12. Latest raw/managed book both
0.10/0.10/0.10 + 70% cash (no current breach). Every changed sleeve gets a
plain-English reason saved in `risk_engine_results.json`, e.g. 2026-04:
"stocks added +20% to 25%: 12m trend +70% supportive; vol 28%; risk_on regime";
2026-06: "commodity trimmed -35% to 5%: 12m trend still +90% (trim); vol rose
19%→25%; mixed regime". Latest reason rows are in the analyst brief.

**Self-audit point-in-time core + strategy graveyard:**

`build_dashboard.py` now emits `reports/audit.json` and
`reports/strategy_graveyard.md` with explicit acceptance gates:

- **Point-in-time universe: FAIL** — current S&P 500 top20 36.5% CAGR vs 13.0%
  point-in-time (23.5pp gap); current-constituent momentum rejected.
- **Cost stress 100 bps: PASS** — commodity 17.47% CAGR / 0.79 Sharpe.
- **Random subset/window stress: PASS** — 80 sims median 20.1% CAGR, 99%
  positive, 80% beat buy-hold Sharpe.
- **Unseen names/time: FAIL** — PIT ranker 7.5% vs EW 18.1% on US80 midcaps.
- **Forward paper: PENDING** — commodity active/empty, MAPPO research-only,
  equity paused.
  It auto-detects `survivorship_bias_detected=true` from the PIT vs survivor gap;
  6 rejected strategies sit in the graveyard with failure/evidence/badges.

**Analyst agent + dashboard + daily brief:**

`casa/analyst_agent.py` is a deterministic analyst layer (no network/LLM calls):
it narrates regime/model book, compares latest weights with prior month to
explain additions/trims with 12m trend/vol/drawdown context, surfaces recent
guardrail-managed trade reasons, detects anomalies (crypto cap at 10%, 70%
cash defensive, low regime confidence, 2-month stale weight row, model trailing
teacher, survivorship bias, paper reconciliation), and writes the brief.
Current anomalies flagged: crypto at cap, cash 70%, regime confidence 0.50,
signal row 2026-10 is 2 months behind, MAPPO test CAGR trails capped teacher,
survivorship bias detected. Dashboard/artifacts: `reports/dashboard.json`,
`reports/daily_brief.md`, `reports/analyst_brief.json`,
`reports/audit.json`, `reports/strategy_graveyard.md`. Current risk overlay:
**OK** (crypto 10%, gross 30%, test DD -10.9%, all paper recon OK). Run:
`bun run rps:dashboard`; rebuild risk overlay with `bun run rps:risk`.

**Survivorship bias check (point-in-time S&P 500, 2018-08..2026-12, 25 bps):**

Fetched 648 monthly ticker histories (19 added via Tiingo fallback; removed
tickers 153/239 fetched); true member-month coverage is **94.8%**
(`data/market/panel/sp500_historical_components.csv`). Removed-ticker prices
are cut after their last index interval to suppress ticker-reuse glitches.

| universe / strategy               |       CAGR |    vol | Sharpe |  maxDD |
| --------------------------------- | ---------: | -----: | -----: | -----: |
| current S&P 500 top20 (survivors) | **36.50%** | 34.56% |   1.08 | -35.6% |
| point-in-time S&P 500 top20       | **13.04%** | 27.89% |   0.58 | -35.5% |
| point-in-time top20 missing=-100% |     12.23% | 28.28% |   0.55 | -35.5% |
| current S&P 500 top30 (survivors) |     32.43% | 29.83% |   1.10 | -28.6% |
| point-in-time S&P 500 top30       |     11.65% | 25.24% |   0.56 | -30.5% |

This is the biggest warning in the project: the US300 / current-constituent
momentum edge is largely universe-selection bias (future winners and excluded
delistings). Under actual historical membership, top20/30 momentum drops to
~12-13% CAGR / 0.58 Sharpe and underperforms SPY. Missing ~5% of member-months
are mostly removed names (Tiingo hourly quota stopped further fills), so the
point-in-time number may still be optimistic; ticker-reuse glitches are trimmed
by interval cutoffs.

**Point-in-time ranker retrain:** `casa/train_stock_momentum_pit.py` trained the
same ranker on PIT membership only (train 2019-21, val 22-23, test 24-26,
top20, 25 bps): validation best epoch 40 Sharpe 0.654 / CAGR 13.95% / -14.2% DD;
test **23.85% CAGR / 31.55% vol / 0.84 Sharpe / -31.1% DD** vs PIT teacher
22.23% / 33.76% / 0.77 / -35.5%. It still underperforms the old biased US300
ranker test (36.12%) and fails unseen US80 midcaps (7.46% CAGR / 0.48 Sharpe vs
EW 18.14% / 1.28); on UK21 unseen top8 it gets 23.62% / 1.65 Sharpe vs EW
20.42% / 1.76. Keep as research artifact `weights/stock_momentum_policy_pit.json`;
do not promote to paper/live yet.

**Forward paper ledgers + daily marks (updated 2026-12-24):**

- `data/market/paper/ledger.json` — commodity breakout: no positions (Nov signal
  flat), equity/nav 1.0000.
- `data/market/paper/stock_momentum_ledger.json` — existing 50-stock top12 rule:
  12 positions, equity 0.9975, nav 0.9652, -3.24% vs SPY since fill.
- `data/market/paper/stock_momentum_us300_ranker_ledger.json` — paused/empty;
  do not fund. The PIT retrained artifact exists but is research-only.
- `data/market/paper/stock_momentum_us300_top20_ledger.json` — paused/empty;
  same warning.
- `data/market/paper/pit_static50_ledger.json` — initialized empty forward-only:
  PIT S&P500 top12 momentum EW + commodity ETF breakout (50/50 blended holdings),
  25 bps, first fill Jan 2027 open after Dec-completed signal.
- `data/market/paper/pit_inverse_vol_ledger.json` — initialized empty
  forward-only: same sleeves, inverse 6m trailing vol sleeve weights using only
  months before signal. Uses tradable ETF commodity sleeve (research blend used
  FRED close-to-close proxy). First fill Jan 2027 open.
- `data/market/paper/daily_marks.csv` + `daily_marks.json` — daily NAV marks and
  SPY benchmark for every ledger; `casa/paper_daily_marks.py` reconciles fill
  turnover, equity and cost arithmetic (currently all recon=OK).
- `data/market/paper/last_monthly_run.json` — latest result of
  `casa/paper_monthly_run.py` (commodity rebalance + daily marks).

Dec 2026 is partial, so existing ledgers stay on the Nov signal; new equity
ledgers stay empty. The commodity paper book is the only active Stage 1
strategy; the monthly routine is scheduled for the 5th at 09:00 Europe/London
(cron `0 9 5 * *`) via automation.

**Monthly paper run checklist:**

1. Run `python3 casa/paper_monthly_run.py` (or let the monthly automation run it):
   it rebalances commodity breakout plus the PIT static-50/50 and inverse-vol
   blend paper ledgers, then runs daily marks/reconciliation.
2. Require `recon=OK` for every ledger; inspect nav vs SPY and cost charged bps.
3. Verify pending fills show the expected next-month execution; never edit a
   ledger by hand or backdate a signal/fill.
4. Keep equity rebalances paused until a PIT paper model is explicitly approved.
5. Record the result in README; do not promote a strategy to live capital until
   point-in-time validation and several forward months agree.

### Toolset + reward model

- `market_teacher.py` computes returns (1/3/5/6/12/20), realized vol, SMA
  distances, z-score, Kaufman efficiency, trend ensemble, regime positions and
  bounded long/flat teacher target.
- `market_env.py` exposes `MarketEnv` (single asset, next-close transition,
  action = target position in `[-1, 1]`) and `RewardConfig`:
  log utility of net return minus downside penalty, drawdown-worsening penalty
  and terminal ruin penalty (`ruin_wealth`, `ruin_penalty`), with turnover cost
  in bps. This is the reward model for RL training, not an investment strategy.

Local CSVs are still supported for Yahoo daily futures/ETFs (for example
`GC=F.csv`, `CL=F.csv`, `HG=F.csv`, `ZC=F.csv` from
`https://finance.yahoo.com/quote/GC=F/history/`; loader accepts
`Date,...,Close` or FRED `observation_date,SERIES`) via
`--source local --data-dir data/market/commodities`. The loader drops
non-positive settlements (e.g. WTI Apr 2020) and missing rows.

The output includes `buy_hold`, `vol_target`, `trend`, `mean_reversion`,
`combo` and `teacher`. The teacher is a **long/flat, volatility-targeted trend
follower** (20/100 SMA daily, 3/12 monthly), not the earlier shorting
mean-reversion blend: shorting trends and forcing mean reversion lost in crypto
and energy tests, so efficiency, z-score, trend and MR positions are exposed as
features for the RL policy instead of baked into the teacher.

## Polymarket prediction-market MAPPO (spike)

A second domain test for the MAPPO recipe (`casa/polymarket_env.py`,
`casa/train_polymarket_mappo.py`, `casa/fetch_polymarket.py`). Data: resolved
binary Polymarket markets found through Gamma keyset pagination, capped at 2
markets per event: **1,507 markets, 1,111 distinct event slugs, 138,264 daily
YES-price snapshots** (May 2023 → Dec 2026), cached under
`data/market/polymarket/` (gitignored). The earlier top-671 offset-paged pull was
70% of market-days under price 0.10 because multi-candidate event lists
dominated it; the keyset + per-event cap fixed that (price buckets are now
roughly balanced 5–14% of market-days each). Fetch uses `curl` like
`market_data.py` because this pyenv's ssl module is broken.

- **Env:** episode = a batch of 6 markets sharing each seat's bankroll.
  `seats=2` traders share one factorized actor (`op 5 × stake 8`: wait, buy YES,
  buy NO, sell YES, sell NO; stake fractions `2/5/10/20/35/50/75/100%`); each
  mark-to-market step uses `MarketReward` with log utility, drawdown and ruin
  penalties. Seats trade sequentially in a step against a temporary quote that
  the next seat pays (`half_spread=0.01`, `impact_coef=0.01`). Observation is 12
  price-history + portfolio features; no lookahead (tested).
- **Teacher (v2):** horizon-bucketed **isotonic** recalibration (weighted PAVA
  on `logit(price)` for ≤7d / 8–30d / >30d, 50% blended with pooled curve and
  50% shrunk back toward the market price), fitted market-equal-weighted on the
  training split only. Trades when the **net-of-spread** calibrated edge clears
  0.09; one entry per market with half-Kelly capped at 30% of wealth; exits when
  the fair edge against the held side passes 2c. The old logistic
  `sigmoid(a + b·logit(p) + c·log1p(days))` teacher is still selectable with
  `--teacher logistic` (val mean log +0.015, test +0.007).
- **Trainer:** shared actor + centralised critic, per-agent GAE, clipped PPO,
  factor KL anchor, 12 in-process vector envs, chronological 60/20/20 split
  (train ends 2026-04-12, val ends 2026-06-27, test ends 2026-12-21; 904/301/302
  markets). Checkpoints selected on validation mean log terminal wealth; test
  scored once. Stability fixes: reward/value clipping (`--reward-clip 5`,
  `--value-clip 20`); BC trade weighting (`--bc-trade-weight 50`) plus label
  smoothing distributed only over valid actions (masked `-1e9` logits +
  smoothing had produced a 20M cross-entropy); linearly annealed entropy and
  anchor coefficients.
- **Commands:** `python3 LAS_STACK/casa/fetch_polymarket.py --limit 1500 --max-per-event 2`,
  then `python3 LAS_STACK/casa/train_polymarket_mappo.py`.

Result of the default 120-update run (`weights/polymarket_mappo.json`; 100 eval
episodes × 2 seats = 200 samples; returns are per seat per 6-market episode;
validation baseline teacher mean log +0.0953, BC actor +0.0657):

| policy (test)          | median |    mean |    p10 |  cvar5 |    mean log |
| ---------------------- | -----: | ------: | -----: | -----: | ----------: |
| MAPPO (BC init, upd 0) | -10.0% |  +4.04% | -19.0% | -19.0% | **+0.0056** |
| teacher (v2 isotonic)  |  0.00% | +10.25% | -19.0% | -20.6% | **+0.0652** |
| no trade               |  0.00% |   0.00% |   0.0% |   0.0% |      0.0000 |
| hold YES every market  |  -100% |   -100% |  -100% |  -100% |      -13.82 |

Validation: isotonic teacher +0.0953 mean log, BC actor +0.0657, best PPO
checkpoint +0.0634 (none beat the BC init, so the saved policy is the BC actor
at update 0). The teacher is now positive on train, validation and test (test
mean +10.25%, p10 −19%, cvar5 −20.6%); the actor is now positive out of sample
too (+0.0056 vs −0.0098 before) but far behind the teacher. PPO's value loss and
entropy stayed sane (no critic explosion, no collapse to all-WAIT) yet 120
updates did not improve on BC — the next lever is policy learning (e.g. more
PPO signal on trade states, teacher-as-regulariser, better features), not the
teacher. Limitations: daily price-only features, one 6-month test window, 1c
half-spread + 1c/100% impact costs only (no fee stress, no order-book depth),
and the teacher's edge is concentrated in the cheap-YES 0.08–0.2 zone with
35–42% win rate and a fat left tail — research only, not trading advice.

### Validation battery (`casa/validate_polymarket.py`, 63s)

`bun run rps:validate:polymarket` runs per-market episodes (one market per
episode, seat-averaged log return) with event-cluster bootstrap, cost stress,
edge-threshold sweep and walk-forward quarterly refits; report JSON saved under
`data/market/polymarket/validation_report.json` (gitignored). Findings:

- **Cluster-aware per-market stats (base 1c spread, 0 fee):** val teacher
  mean log +0.0127 (CI95 [+0.0003, +0.0258], cluster t=1.96), test +0.0136
  ([+0.0017, +0.0259], t=2.22), 21–24% of markets traded. Test actor (BC init)
  +0.0107 ([-0.0043, +0.0267], t=1.35) — positive but indistinguishable from 0.
- **Cost stress:** survives 1c spread (+0.0136, t=2.31) and 50–100 bps fees
  (negligible: fees only apply to the small traded notional). At **1.5c** the
  teacher's net edge drops to +0.0072 ([-0.0009, +0.0164], t=1.59, 12% traded);
  at **≥2c no trades clear the 0.09 net-edge threshold at all**. Break-even
  spread is ~1.0–1.5c, exactly the range where real 10–20c books can sit.
- **Edge sweep:** mean log is positive at every threshold 0.05–0.09 on both val
  and test (rising from +0.0029/+0.0080 at 0.05 to +0.0127/+0.0136 at 0.09);
  ≥0.10 gets zero trades. Not a spike below 0.09, but the calibration never
  yields a signal above ~0.099 net, so it is always trading the model's top
  tail.
- **Walk-forward (expanding train, isotonic refit each quarter):** 8 quarters
  (2025Q1–2026Q4), **3/8 positive**, pooled OOS mean log **+0.0020**
  (CI95 [-0.0018, +0.0061], cluster t=0.98). The positive test result is
  effectively one quarter — 2026Q2 (+0.0117, t=2.23); 2025Q1/Q3 negative,
  several quarters trade nothing.
- **Entry breakdown on test:** only 63/302 markets traded (2 seats → 126 buy
  actions + 6 sells; **zero NO entries**): 118 entries YES at cost 0.170
  (bucket 0.1–0.2), realized YES rate 0.32 → raw edge +0.152 before costs;
  8 entries YES at cost 0.204, win 0.50. The whole result is one cheap-YES
  bucket.

Verdict: not robust enough to build on yet. Positive under the assumed 1c
spread and cluster-corrected, but it fails walk-forward consistency, dies at
1.5–2c spread, and comes from a single price bucket. Before extending MAPPO,
the cheap missing measurements are real historical bid/ask by price bucket and a
wider/multi-year market sample; event-level multi-market tests are the next
strategy candidate.

## Phidias Premium 150K futures swing eval (research)

`casa/fetch_futures_daily.py` + `casa/phidias_eval.py` test trend, mean-reversion
and VSTOXX-filtered futures swing strategies against the Phidias Premium 150K
evaluation rules (public rules as of 2026-12-23): start $150,000, profit target
+$9,000, EOD trailing drawdown -$4,500, no daily loss limit, max 170 micros,
overnight/weekend holds allowed, 30% best-day consistency on funded CASH only,
no fully automated bots (semi-automated signals only). Fees: $329/mo or $723
one-time for Premium 50K–150K (verify current pricing).

- **Data:** 10y Yahoo daily OHLC for continuous front-month CME futures
  (ES, NQ, YM, RTY, GC, CL, 6E, NG) + STOXX VSTOXX (`V2TX`, 1999–2026) + VIX,
  cached under `data/market/futures_daily/` (gitignored). Common bars
  2017-07-10 → 2026-12-24 (2,381); dev 2018-07 → 2022-12, OOS 2023-01 →
  2026-12. Caveats: Yahoo continuous series are not roll-adjusted (small for
  index/FX, larger for CL/NG/GC); mean reversion is restricted to the four
  equity-index futures for that reason; no order-book/intraday data (EOD
  trailing rule means only EOD equity matters).
- **Engine:** SMA200 trend long/flat and long/short, Donchian 100/50 breakout,
  RSI(2)<10 dip buying above SMA200 (exit RSI>60, 5 days, or trend loss), and
  VSTOXX filters (entry only when V2TX is in its top 30% of trailing 1y;
  falling-V2TX variant; risk halved above 80th percentile). Signals at close t
  execute at next open; vol-targeted risk parity across active signals
  (20d realized vol, $0.50/micro/side commission + 1 tick slippage per side,
  integer micros, 170-micro cap). Rolling eval attempts start at each month
  open, horizon 252 trading days, stop on pass/breach.

| strategy (20% vol)     | dev Sharpe / CAGR / DD% | dev pass | OOS Sharpe / CAGR / DD% | OOS pass | OOS med days | funded 30% violation |
| ---------------------- | ----------------------- | -------: | ----------------------- | -------: | -----------: | -------------------: |
| trend_lf (SMA200)      | +0.46 / +10.2% / 39%    |    23/54 | +0.93 / +29.4% / 24%    |    12/48 |            7 |                 100% |
| trend_ls               | +0.25 / +2.5% / 51%     |    20/54 | +0.35 / +6.3% / 27%     |     8/48 |          6.5 |                 100% |
| trend_bo (Donchian)    | +0.45 / +9.5% / 40%     |    18/54 | +0.52 / +12.4% / 28%    |    12/48 |            7 |                 100% |
| mr_none (RSI2)         | -0.16 / -6.5% / 53%     |    10/54 | +0.93 / +20.0% / 20%    |    18/48 |           16 |                  94% |
| mr_high (V2TX top 30%) | -0.66 / -12.2% / 50%    |    14/54 | +1.03 / +14.5% / 14%    |    19/48 |           24 |                  84% |
| mr_falling             | -0.40 / -5.1% / 33%     |     2/54 | +0.42 / +3.7% / 13%     |    12/48 |         66.5 |                 100% |
| ensemble_high          | +0.05 / -1.5% / 41%     |    13/54 | +1.13 / +23.3% / 16%    |    15/48 |           11 |                  73% |
| ensemble_high_risk     | +0.06 / -0.8% / 31%     |    14/54 | +1.04 / +18.7% / 14%    |    16/48 |         14.5 |                  69% |

Target-vol sensitivity (ensemble_high_risk): dev pass 8/54 at 10% vol → 23/54
at 40%; OOS pass 12/48 at 10%, 17/48 at 15%, 16/48 at 20%, 12/48 at 30%,
14/48 at 40% — no stable optimum; 15–20% is the least bad OOS choice.

Verdict: the 6%-target vs 3%-EOD-trailing-drawdown barrier is the binding
constraint, not the signal. The strategies are regime-dependent: 2023–2026
OOS is strong for both trend and mean reversion (Sharpe 0.9–1.1), while
2018–2022 dev is weak for mean reversion and choppy for trend; monthly-start
pass rates are 17–43% (most failed attempts breach before reaching +$9k, often
within days). VSTOXX filtering helps OOS drawdown (mr_high 14% vs 20%; OOS
Sharpe 1.03 vs 0.93) and risk scaling halves ensemble dev DD, but neither fixes
the weak dev period. 69–100% of passing paths already exceed the funded 30%
best-day consistency ratio at the moment of passing (would need more funded
days to dilute). Fees make expected value marginal; treat this as a sizing/risk
study, not a pass recipe. Better next inputs: actual broker commission
schedule, roll-adjusted futures, intraday stop management, and a funded-phase
simulation (5-day payouts, 30% consistency).

**Funded 150K phase — realistic 0.75–1% per month goal** (`simulate_funded_monthly`,
21 trading days = 0.75%/1% of 150K = $1,125/$1,500; EOD floor locks at
$150,100; payouts checked every 5 days on profit since last payout, min $500,
30% best-day consistency; 252-day rolling monthly-start windows):

| strategy / vol            | dev bust | dev good month | OOS bust | OOS good month | OOS payout attempts | OOS mean payout/attempt |
| ------------------------- | -------: | -------------: | -------: | -------------: | ------------------: | ----------------------: |
| trend_lf / 5%             |      74% |            12% |      65% |            11% |                 44% |                  $2,521 |
| trend_lf / 10%            |      81% |            17% |      83% |             6% |                 31% |                  $1,490 |
| mr_high / 5%              |      44% |             0% |      19% |             1% |                 40% |                  $1,146 |
| ensemble_high_risk / 5%   |      81% |             9% |      23% |             3% |                 62% |                  $2,378 |
| ensemble_high_risk / 7.5% |      83% |             8% |      42% |             6% |                 44% |                  $1,833 |
| ensemble_high_risk / 10%  |      80% |             9% |      56% |             4% |                 35% |                  $1,754 |

"Good month" = profit ≥ $1,125 (or $1,500; rounded rates were identical) AND
best day ≤30% of that month's profit. Busts come from the initial 3% EOD
trailing floor before profit reaches ~$4.6k and locks at $150,100. A 5-day
cycle target of $1,125–$1,500 was also stress-tested and is unrealistic as
expected: cycle hit ~0–1%, positive cycles fail 30% consistency ~99–100%.

Run: `bun run rps:fetch:futures`, then `bun run rps:phidias` (report JSON at
`data/market/futures_daily/phidias_report.json`).

**Strategy adjustments (fixed portfolio cap, 12m momentum, monthly breakout,
drawdown throttle):** replacing 1-per-instrument with a fixed portfolio cap of
the strongest N signals and adding a drawdown throttle (scale risk down as
drawdown approaches $2.5k) improves some OOS numbers but not robustness.
OOS (dev) at 4-contract cap: comm SMA200 trend Sharpe +0.36 (dev +0.18),
pass 17/48 (10/54); 12m momentum +0.41 (dev −0.08), pass 15/48 (12/54);
monthly 252/126 Donchian breakout +0.51 (dev −0.13), pass 19/48 (11/54),
funded monthly good-month 11%, bust 73%; breakout + drawdown throttle OOS
Sharpe +0.65, DD 21%, pass 16/48, funded bust 62%, good-month 5%. Funded
monthly (0.75%/1% goal) busts remain 60–88% across all fixed-cap variants.
Daily price-only trend/MR signals have hit their limit; the remaining lever is
better inputs (roll-adjusted series, carry/roll yield, COT, OVX/GVZ, seasonality)
rather than more sizing tweaks.

**Commodity universe, fixed contracts, no VSTOXX/vol targeting** (9 commodities:
GC, SI, HG, PL, CL, NG, ZC, ZS, ZW + 4 index + 6E; 1 micro/contract per signal,
max 1 per instrument, weekends held by default): worse than the vol-targeted
index/ensemble runs. OOS Sharpe: comm trend_lf +0.26, comm trend_bo +0.18,
comm MR +0.18, all_ens +0.45; eval passes 7–16/48 (dev 8–12/54); monthly
funded busts 74–96%, good-month 0–22%. Weekend gap P&L is positive for
commodity trend (wkShare +31% comm_trend_lf, +225% breakout, +28% MR) and
weekend-flat is not better (OOS pass 14 vs 13) — holding weekends is fine, but
fixed 1-contract sizing makes positions lumpy and 1 contract on grains/metals
is too coarse for a 3% trailing floor. `comm_ens` with cap 1 equals trend-only
because MR only adds longs where trend is already long.
