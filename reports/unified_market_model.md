# Unified Market Model

Generated: 2026-12-24T21:47:47+00:00

## Active inference
- Signal: **commodity_breakout_24m** (24m long/flat breakout, inverse-vol/risk parity, 20% vol target, max gross 2.0, monthly, 25 bps/side).
- Learned gate: **disabled** — no gate passed all OOS promotion gates.
- RPS trunk: **not promoted** into the market signal; retained at `weights/rps_pretrained_trunk.json` and `weights/rps_policy` as a separate game task.

## RPS pretraining experiment
| init | val AUC | futures test AUC | ETF AUC | futures test CAGR | futures Sharpe | futures DD | ETF CAGR | ETF Sharpe | ETF DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.586 | 0.541 | 0.536 | 20.88% | 1.02 | -17.8% | 27.99% | 1.28 | -19.7% |
| RPS trunk | 0.585 | 0.551 | 0.548 | 22.24% | 1.08 | -16.7% | 27.04% | 1.24 | -20.3% |
| rule baseline | — | — | — | 20.81% | 0.91 | -22.9% | 29.40% | 1.22 | -22.6% |

RPS pretrain: trunk behavior-cloned from 30 RPS expert episodes (2,415 steps); train/val op accuracy 0.82/0.80, val CE 1.575. Market gate trained walk-forward on 20y futures (train 2007-2017, val 2018-2021, test 2022-2026) and external ETFs. 5 seeds per init.

## Promotion gates
```json
{
  "thresholds": {
    "min_oos_auc": 0.55,
    "must_beat_random_init_on_both_panels": true,
    "must_beat_rule_baseline_sharpe": true
  },
  "gates": {
    "rps_futures_auc_ge_0.55": true,
    "rps_etf_auc_ge_0.55": false,
    "rps_beats_random_futures_sharpe": true,
    "rps_beats_random_etf_sharpe": false,
    "random_futures_auc_ge_0.55": false,
    "random_etf_auc_ge_0.55": false,
    "rps_beats_baseline_futures_sharpe": true,
    "rps_beats_baseline_etf_sharpe": true
  },
  "rps_gate_promoted": false,
  "market_gate_random_promoted": false
}
```
- RPS gate promoted: `False`
- Random-init market gate promoted: `False`
- Conclusion: RPS pretraining gives a small futures OOS lift but fails ETF AUC and does not beat random init on ETF risk-adjusted return; keep rule breakout active and both learned gates research-only.
- Old market weight artifacts are treated as retired research/benchmarks, not unified active components.
