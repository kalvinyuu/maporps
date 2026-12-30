// Benchmarks a learned policy on the benchmark seeds with median-first stats.
// Usage: bun ai/las/scripts/benchmark-rl.ts [easy|medium|hard] [games] [policy.json]
import { ARENA_BENCHMARK_SEEDS } from "../../../rps/src/engine/market/agent"
import { formatPnlBreakdown, summarizePnl } from "../../../rps/src/engine/market/eval"
import { bcAgentRun, rlAgentRun } from "../../../rps/src/rl/policy"
import { MarketRlEnv } from "../../../rps/src/engine/market/rlEnv"
import { policyAction, type PolicyWeights } from "../../../rps/src/engine/market/policy"
import type { MarketDifficulty } from "../../../rps/src/engine/market/types"

const difficulty = (Bun.argv[2] ?? "easy") as MarketDifficulty
if (difficulty !== "easy" && difficulty !== "medium" && difficulty !== "hard") {
  console.error("Usage: bun scripts/benchmark-rl.ts [easy|medium|hard] [games] [policy.json]")
  process.exit(1)
}
const requested = Number(Bun.argv[3] ?? ARENA_BENCHMARK_SEEDS.length)
const games = Math.max(
  1,
  Math.min(
    ARENA_BENCHMARK_SEEDS.length,
    Number.isFinite(requested) ? Math.floor(requested) : ARENA_BENCHMARK_SEEDS.length,
  ),
)
const customPath = Bun.argv[4]
let run: (seed: string, diff?: MarketDifficulty) => { pnlCents: number } = rlAgentRun
let label = difficulty === "easy" ? "mappo_policy.json" : "policy_hard.json"
if (customPath === "bc") {
  run = bcAgentRun
  label = "bc policy.json"
} else if (customPath) {
  const weights = (await Bun.file(customPath).json()) as PolicyWeights
  label = customPath
  run = (seed, diff = difficulty) => {
    const env = new MarketRlEnv({ difficulty: diff })
    let step = env.reset(seed, diff)
    while (!step.done) step = env.step(policyAction(weights, step))
    return { pnlCents: env.pnlCents }
  }
}

const started = performance.now()
const pnls = ARENA_BENCHMARK_SEEDS.slice(0, games).map((seed) => run(seed, difficulty).pnlCents)
const summary = summarizePnl(pnls)
console.log(
  formatPnlBreakdown(
    `RL ${label} ${difficulty} x10-round (${Math.round(performance.now() - started)}ms)`,
    summary,
  ),
)
