# Research Roles

Roles are **pipeline stages with distinct authority**, not decorative personas.
The critical rule: **Verifier and Auditor are independent of Researcher and can
reject a finding.** A result only becomes a report after both have signed off.

Each role is backed by an existing RPS persona from
`rl/train_rps_personality.py` (`conservative`, `balanced`, `aggressive`) ×
difficulty (`easy`, `medium`, `hard`), so the role's risk posture is a real,
trainable policy rather than a prompt adjective.

| Role | Job | RPS persona | Can reject? |
| --- | --- | --- | --- |
| **Researcher** | Propose hypotheses, run experiments, explore unexplored approaches, write `experiments/<id>/` | `aggressive` × `hard` (seeks variance and edge) | — |
| **Teacher** | Transfer a reusable **method** (representation, risk penalty, calibrated estimator) from another branch, with provenance in `transfer-ledger.json` | `balanced` × `medium` | Can decline a transfer |
| **Verifier** | Independently reproduce the experiment from a clean checkout with different seeds; challenge assumptions | `balanced` × `hard` | **Yes** |
| **Auditor** | Examine data leakage, survivorship bias, overfitting, reproducibility, and failed experiments | `conservative` × `hard` (defaults to abstain, penalises tail loss) | **Yes** |
| **Publisher** | Turn validated discoveries into papers, reports, docs, and public research with limitations attached | `balanced` × `medium` | Can refuse to publish |
| **Users & evaluators** | Humans who propose problems, test capabilities, provide feedback, challenge results | — | **Yes** |

## Flow

A finance researcher discovers a new allocation strategy:

1. **Researcher** proposes and tests it on held-out data.
2. **Teacher** offers relevant methods from other branches (e.g. an RPS
   risk-aware reward or a probability calibration module), logging provenance.
3. **Verifier** independently reproduces the result.
4. **Auditor** checks for leakage, survivorship bias, and methodological errors.
5. **Publisher** writes the report with evidence **and** limitations.
6. **Humans** review, challenge, and potentially extend the discovery.

## Cross-branch teachers

A teacher is not owned by one branch. A Math / Stats probability specialist
can assist Finance, Gambling, RPS, Simulations, and Coding simultaneously —
each receiving a method, not a strategy. Transfer is gated per receiving branch.

## Precedent in this repo

The 2026-12-26 self-audit caught survivorship bias: current S&P 500 top-20
momentum reports 36.5% CAGR, collapsing to 13.0% under historical point-in-time
membership (23.5pp gap). The result was rejected and moved to
`reports/strategy_graveyard.md`. That is the Auditor role working in practice.
