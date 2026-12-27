# Named Agents

The first named agents in maporps are the five RPS Market bots from
`rps/src/engine/market/bots.ts` (`BOT_NAMES`, `BOT_PERSONAS`, `BOT_PERSONA_LABELS`).
They are already real, distinct decision rules — not character bios — so they
are the natural first core agents for the research roles in [ROLES.md](ROLES.md).

## The five agents and their actual utility functions

From `rps/src/engine/market/bots.ts:308-355` (`chooseBotBet`):

| Agent | Persona label | Decision rule | Research role |
| --- | --- | --- | --- |
| **Ada** | `algorithm` | `score = edge` (EV − effective spot), no variance penalty | **Publisher / Coordination** — picks highest expected-value finding to publish or coordinate |
| **Bayes** | `posterior` | `score = edge * sqrt(edge / spot)` (confidence sharpening) | **Verifier** — demands strong evidence before accepting |
| **Kelly** | `bankroll` | `expectedLogGrowth(...)`; skips non-positive growth | **Teacher** — transfers methods that compound across branches, not one-off edge |
| **Nash** | `equilibrium` | `edge / (1 + 0.35*sqrt(variance))` + stake² × variance risk penalty | **Auditor** — risk-averse, defaults to abstain, catches tail risk |
| **Vega** | `volatility` | `edge * (1 + 0.35*sqrt(variance)*sqrt(maxPayoff))` — seeks variance | **Researcher** — explores high-variance, high-payoff hypotheses |

Vega appears in `rps/src/engine/market/bots.ts:52`; `optionsRooms.ts:43` uses
the same five names in a different order. `BOT_LINEUPS` sets the archetype mix
per difficulty (`easy`: 5 amateurs, `medium`: mixed, `hard`: 5 informed).

## Empirical baseline (100 fixed benchmark seeds)

Measured with `ARENA_BENCHMARK_SEEDS`, seat 0 a seeded random-throw learner,
4 named bot seats, `ArenaMatch` over 10 rounds/game. Full output:
`experiments/named-agents-baseline.txt`.

**Hard (all 5 informed) — 100 games:**

| Agent | Median PnL (c) | Mean (c) | p10 (c) | Positive |
| --- | ---: | ---: | ---: | ---: |
| Bayes | **5,492** | 4,588 | -3,260 | 77/100 |
| Nash | 4,693 | **4,841** | **-1,235** | **81/100** |
| Ada | 3,755 | 3,349 | -4,557 | 66/100 |
| Kelly | 2,422 | 2,690 | -1,518 | 73/100 |

This supports the role mapping from behaviour, not just names: **Nash** has the
best downside and hit rate (Auditor), **Bayes** has the best median but a fat
left tail (Verifier — high-conviction, occasional large miss), **Kelly** is
consistently conservative (Teacher), **Ada** takes pure EV including the worst
tail (Publisher/Coordination).

**Medium (mixed archetypes):** Bayes median 1,752 (p10 -5,071), Nash 1,647
(p10 -2,025, 74/100 positive), Kelly 1,104 (p10 -2,049), Ada -2,764.
**Easy (5 amateurs):** all four bots negative; no persona beats noise when
archetype dominates.

## Per-branch named agents

The Math / Stats branch has its own five core agents — **Ezra, Maya, Milo,
Amina, Zara** — sampled deterministically on 2026-12-27 and bound to the same
five role temperaments with concrete evaluation tools. See
[branches/math-stats.md](../branches/math-stats.md) and `rl/branch_agents.py`.
They are role dispatchers over `stats_methods.py`, not learned policies.

## Scaling: 5 core agents → 50, without 50 networks

You do not need 50 independent neural networks. Start with the **5 core agents
above**, prove collaboration on one branch, then scale using:

- Shared model architectures (`rl/rl_common.py` `FactorActor` / `FactorActorCritic`)
- Distinct specialised policy heads per role and branch
- Independent environment instances (`rl/*_env.py` families)
- Thousands of lightweight simulated organisms for the cellular-automata grid
  described in `docs/homeoSociety.md` (`ai/docs/homeoSociety.md`)
- A smaller number of LLM-based research agents orchestrating the role pipeline

Proposed layer counts (starting hypotheses, **not experimentally established
optima**): central coordination 3–5; research 5–10 per branch; teachers 3–5;
verifiers/auditors 3–5; publishers 2–3; simulation organisms 100–10,000+.
One starting configuration is 40–60 core specialised agents excluding
simulated organisms (research 15, teaching 5, verification 5, auditing 5,
publishing 3, coordination 5, world building 5).

## Relation to homeoSociety

`ai/docs/homeoSociety.md` sets the bar: individuality through measurable
behaviour, no emotions inside the policy, no LLM inner monologues, no runtime
weight mutation mid-episode. These five agents satisfy that bar today — each has
a distinct, ablatable decision rule. The next step is the 8-agent social-act
test (`lie`, `study`) with traits `{honesty, curiosity, risk, sociability}` and
homeo drives `{pain, boredom, usefulness, love}` as the outer scheduler.

## Limitations

- The baseline uses a seeded random-throw learner in seat 0, not a trained MAPPO
  policy; persona rankings may shift against a stronger opponent.
- 100 seeds, one eval configuration; no paired confidence intervals.
- Easy/medium/hard lineups change archetypes as well as personas, so persona
  effects are not isolated from archetype effects.
