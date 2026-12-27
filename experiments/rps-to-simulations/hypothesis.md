# Hypothesis (Researcher, `aggressive` × `hard`)

**ID:** `rps-to-simulations`
**Date:** 2026-12-27
**Branches:** RPS → Simulations

## Claim

The RPS branch's shared method — a factorized `op × stake` actor with masked
sampling, a centralized critic over all seats, per-seat GAE, and a risk-aware
reward with BC warm start — transfers to non-trading multi-seat control tasks
without task-specific network redesign.

## Targets

- `rl/pacing_env.py` / `rl/train_pacing_mappo.py` (Pigeon send pacing)
- `rl/scheduler_env.py` / `rl/train_scheduler_mappo.py` (shared-budget task scheduling)

## Acceptance condition

Out-of-sample mean reward over held-out eval episodes beats each receiving
branch's own best baseline, **and** survives independent reproduction across
multiple training seeds (not just the documented seed).

## Prior evidence

`README.md` documented learned pacing 4.04 vs heuristic -7.19, and learned
scheduling 8.54 vs `ev_aware` 8.26. Both were single-seed point estimates.
