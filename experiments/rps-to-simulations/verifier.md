# Independent Verification (Verifier, `balanced` × `hard`)

**Date:** 2026-12-27
**Method:** Fresh seeds, same held-out eval seed (`EVAL_SEED = 20261224`),
30 eval episodes, no changes to environment or trainer code. Raw logs:
`verifier_pacing.txt`, `verifier_scheduler.txt`.

## Pacing (`--updates 150`)

| Seed | Learned reward | Heuristic | Beats baseline? |
| ---: | ---: | ---: | --- |
| 0 | -0.09 | -7.19 | yes |
| 1 | 3.42 | -7.19 | yes |
| 2 | 0.87 | -7.19 | yes |
| 7 (documented) | 4.04 | -7.19 | yes |
| 99 | 3.84 | -7.19 | yes |

**Verdict: REPRODUCED.** 5/5 seeds beat heuristic. High variance across seeds
(-0.09 to 4.04), but direction is stable.

## Scheduler (`--updates 200`)

| Seed | Learned reward | `ev_aware` | Beats baseline? |
| ---: | ---: | ---: | --- |
| 0 | 7.86 | 8.26 | **no** |
| 1 | 8.73 | 8.26 | yes |
| 2 | 7.58 | 8.26 | **no** |
| 7 (documented) | 8.72 | 8.26 | yes |
| 99 | 7.07 | 8.26 | **no** |

**Verdict: NOT REPRODUCED robustly.** 2/5 seeds beat `ev_aware`; 3/5 fail.
The documented 8.54 was a favourable seed, not a stable property of the method.

## Overall

Partial verification. The transfer holds for pacing, fails the acceptance
condition for scheduling. Must be reported as such.
