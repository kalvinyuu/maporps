# RPS Market Lab — Analyst Brief (2026-12-29)

> Research and paper only. No live capital. Advisory narrative only.

## TL;DR
- mixed regime at 0.50 confidence; book commodity 10% / stocks 10% / crypto 10% / cash 70%.
- No sleeve weight changed this month.
- Risk overlay OK; guardrail interventions {'position_cap': 44, 'drawdown_budget': 10, 'vol_target': 25, 'cvar_cap': 12}.
- Self-audit caught survivorship bias: Current S&P 500 top20 36.5% CAGR collapses to 13.0% point-in-time (23.5pp gap); the oversized equity momentum result is rejected.

## Regime & model book
- Regime: **mixed** (confidence 0.5, breadth 0.667, avg corr 0.047)
- Book: commodity 10% / stocks 10% / crypto 10% / cash 70%
- Reason: mixed (confidence 0.50): trend breadth 0.67, avg corr 0.05, equal-weight 12m return +18.2%, vol 21.5%

## Position changes & plain-English reasons
- No sleeve weight changed this month.

Recent guardrail-managed trades:
- 2026-04 · stocks added +20% to 25%: 12m trend +70% supportive; vol 28%; risk_on regime
- 2026-05 · commodity added +35% to 40%: 12m trend +147% supportive; vol 19%; mixed regime
- 2026-05 · stocks trimmed -15% to 10%: 12m trend still +85% (trim); vol rose 28%→30%; mixed regime
- 2026-06 · commodity trimmed -35% to 5%: 12m trend still +90% (trim); vol rose 19%→25%; mixed regime
- 2026-06 · stocks trimmed -5% to 5%: 12m trend still +96% (trim); vol rose 30%→30%; mixed regime
- 2026-07 · commodity added +23% to 28%: 12m trend +89% supportive; vol 25%; mixed regime
- 2026-07 · stocks added +23% to 28%: 12m trend +47% supportive; vol 43%; mixed regime
- 2026-07 · crypto trimmed -1% to 9%: 12m trend -24% weak; vol 25%; 12m drawdown -28%; mixed regime
- 2026-08 · commodity trimmed -18% to 10%: 12m trend still +81% (trim); vol rose 25%→26%; mixed regime
- 2026-08 · stocks trimmed -18% to 10%: 12m trend still +61% (trim); vol 43%; 12m drawdown -21%; mixed regime
- 2026-08 · crypto added +1% to 10%: 12m trend -28% weak but raw model added; vol fell 25%→24%; mixed regime

## Risk guardrails
- Overlay status: **OK**
- PASS · Crypto sleeve cap ≤ 10%: 10.0% (limit 10.0%)
- PASS · Gross exposure ≤ 100%: 30.0% (limit 100%)
- PASS · Model test drawdown budget: -10.9% (limit ≥ -20.0%)
- PASS · Paper ledger reconciliation: all OK (limit 0 errors)
- PASS · Paper kill-switch (nav ≥ 0.85): no breach (limit nav ≥ 0.85)
- Guardrail intervention counts: {"position_cap": 44, "drawdown_budget": 10, "vol_target": 25, "cvar_cap": 12}
- mappo_full: raw CAGR 13.4% / Sharpe 0.88 / DD -13.3% → risk-managed 11.8% / 0.99 / -8.7%
- mappo_test: raw CAGR 19.4% / Sharpe 1.16 / DD -10.9% → risk-managed 17.8% / 1.33 / -6.3%
- No allocation change: guardrails and signals unchanged

## Anomalies & attention
- [INFO] Crypto is at the 10% guardrail cap; further crypto signal is blocked/redistributed.
- [WARN] Cash is 70% — the model is defensive; check whether that matches the regime.
- [INFO] Regime confidence is low (0.50); allocations are mixed/defensive.
- [WARN] Latest evaluated weight row is 2026-10 (2 months behind current month); refresh caches/monthly run.
- [INFO] MAPPO test CAGR 19.4% trails capped teacher 32.3%; keep research-only.
- [INFO] Current S&P 500 top20 36.5% CAGR collapses to 13.0% point-in-time (23.5pp gap); the oversized equity momentum result is rejected.

## Self-audit core
- Survivorship bias detected: **True** (gap 23.5 pp CAGR)
- Member-month coverage: 94.81%
- Rejected/graveyard strategies: 6
- Current S&P 500 top20 36.5% CAGR collapses to 13.0% point-in-time (23.5pp gap); the oversized equity momentum result is rejected.
- Gate Point-in-time universe: **FAIL** — survivor top20 36.5% → PIT 13.0% (23.5pp gap); current-constituent momentum rejected
- Gate Cost stress (100 bps): **PASS** — commodity 17.47% CAGR / 0.79 Sharpe; allocator includes 25 bps
- Gate Random subset/window stress: **PASS** — 80 sims: median 20.1% CAGR, 99% positive, 80% beat buy-hold Sharpe
- Gate Unseen names/time: **FAIL** — PIT ranker fails US80 midcaps (7.5% vs EW 18.1%); UK21 only partial pass
- Gate Forward paper: **PENDING** — commodity active/empty, MAPPO research-only, equity paused

## Paper ledgers
- `ledger`: nav 1.0000, positions 0, recon OK
- `pit_inverse_vol_ledger`: nav 1.0000, positions 0, recon OK
- `pit_static50_ledger`: nav 1.0000, positions 0, recon OK
- `stock_momentum_ledger`: nav 0.9652, positions 12, recon OK
- `stock_momentum_us300_ranker_ledger`: nav 1.0000, positions 0, recon OK
- `stock_momentum_us300_top20_ledger`: nav 1.0000, positions 0, recon OK

## Strategy graveyard / audit
- **Commodity breakout 24m** [active_paper] — CAGR 29.4% · Sharpe 1.22 · DD -22.6%. 17 ETFs, next-open, 25 bps; 20-futures panel confirms edge; unified artifact active; residual ETF/roll risk.
- **PIT S&P 500 momentum top20** [rejected] — survivor 36.5% vs PIT 13.0% · PIT Sharpe 0.58. Current-constituent edge collapses under historical membership; paused.
- **MAPPO market allocator (10% crypto cap)** [research] — full 13.4% / Sh 0.88; test 19.4% / Sh 1.16. BC+MAPPO; teacher test 32.3% / Sh 1.51. Not promoted yet.
- **Inverse-vol 15% 3-sleeve + 10% crypto cap** [research] — teacher test 32.3% / Sh 1.51. Simple benchmark remains competitive; default crypto capped at 10%.
- **US300 stock momentum / ranker** [rejected] — old US300 ranker test 36% CAGR but biased universe. Do not promote; PIT retrain did not beat simple EW on unseen midcaps.
- **Meta allocator (learned blend)** [rejected] — test 32% CAGR vs 50/50 47%. Did not beat simple static blends; removed from paper.
- **Volatility ETPs** [rejected] — EW -24% CAGR / -95% DD. Structural decay; do not trade with momentum rules.
- **Crypto monthly momentum / 12m trend** [rejected] — 6-major EW Sharpe 0.77 / -69% DD. Not a core return engine; capped at 10% inside allocator by default.
- **Bonds 4-sleeve inverse-vol** [rejected] — 4-sleeve inverse-vol ~10.5% CAGR / 0.94 Sharpe. Low-vol bonds dominated inverse-vol weights; static mix only.
- **Trending microcaps (Phantom-style)** [research] — 1 snapshot captured · top 10 tokens. Snapshot collector running; paper-only after archive grows.
