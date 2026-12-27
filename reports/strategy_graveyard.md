# Strategy Graveyard

> Rejected / failed ideas and why.

## PIT S&P 500 momentum top20
- **Evidence:** survivor 36.5% vs PIT 13.0% · PIT Sharpe 0.58
- **Why rejected:** Current-constituent edge collapses under historical membership; paused.
- **Audit badges:** survivorship bias caught, PIT tested

## US300 stock momentum / ranker
- **Evidence:** old US300 ranker test 36% CAGR but biased universe
- **Why rejected:** Do not promote; PIT retrain did not beat simple EW on unseen midcaps.
- **Audit badges:** survivorship bias, PIT failed

## Meta allocator (learned blend)
- **Evidence:** test 32% CAGR vs 50/50 47%
- **Why rejected:** Did not beat simple static blends; removed from paper.
- **Audit badges:** cost tested, failed baseline

## Volatility ETPs
- **Evidence:** EW -24% CAGR / -95% DD
- **Why rejected:** Structural decay; do not trade with momentum rules.
- **Audit badges:** negative carry, extreme DD

## Crypto monthly momentum / 12m trend
- **Evidence:** 6-major EW Sharpe 0.77 / -69% DD
- **Why rejected:** Not a core return engine; capped at 10% inside allocator by default.
- **Audit badges:** high volatility, cap 10%

## Bonds 4-sleeve inverse-vol
- **Evidence:** 4-sleeve inverse-vol ~10.5% CAGR / 0.94 Sharpe
- **Why rejected:** Low-vol bonds dominated inverse-vol weights; static mix only.
- **Audit badges:** crowding, low return

## MAPPO scheduler advantage over ev_aware (Simulations branch)
- **Evidence:** 5 seeds = 7.07 / 7.58 / 7.86 / 8.72 / 8.73 vs ev_aware 8.26; only 2/5 beat baseline.
- **Why rejected:** Previously reported 8.54 was a favourable single seed; the claimed advantage is seed-dependent. See `experiments/rps-to-simulations/report.md`.
- **Audit badges:** multi-seed verification, single-seed reporting caught
