# RPS → Simulations Method Transfer: Verification Report

**Publisher** (`balanced` × `medium`) · **Date:** 2026-12-27
**Status:** Partially accepted. Pacing claim stands; scheduling claim rejected.

## Summary

We tested whether the RPS branch's factorized `op × stake` MAPPO actor
transfers to two Simulations branch control problems without task-specific
architecture changes. Under independent multi-seed reproduction:

- **Pacing: accepted.** Learned policy beats the heuristic on 5/5 seeds
  (reward -0.09 to 4.04 vs heuristic -7.19). Variance across seeds is large.
- **Scheduling: rejected.** Learned policy beats `ev_aware` (8.26) on only
  2/5 seeds (7.07, 7.58, 7.86, 8.72, 8.73). The previously reported 8.54 was
  a favourable seed, not a stable result.

## Why this matters

This is the first run of the full Researcher → Teacher → Verifier → Auditor →
Publisher loop in maporps. It caught an over-optimistic single-seed claim in
`README.md` — the exact failure mode the Auditor role exists to prevent.
The method itself is not disproven; its *reported advantage* on scheduling is.

## Limitations

- 5 training seeds per environment; no paired confidence intervals.
- Fixed eval seed (`20261224`), 30 episodes; no cross-seed evaluation.
- Simulated environments only; no real-world deployment or cost calibration.
- No hyperparameter search was run; seeds test training variance at fixed
  defaults rather than best achievable performance.

## Follow-up

1. Correct the scheduling result in `README.md` to report the seed spread and
   the failure against `ev_aware`.
2. Record the rejection in `reports/strategy_graveyard.md` and update
   `transfer-ledger.json` to `partial` for the RPS → Simulations entry.
3. Before further branch expansion, apply the same multi-seed gate to every
   accepted transfer claim.

## Artefacts

- `hypothesis.md` — Researcher
- `transfer.json` — Teacher
- `verifier.md`, `verifier_pacing.txt`, `verifier_scheduler.txt` — Verifier
- `audit.json` — Auditor
- `report.md` — Publisher
