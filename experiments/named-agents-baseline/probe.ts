// Reference probe: run from the parent `attempts/ai/rps-market` workspace with
// `bun experiments/named-agents-baseline/probe.ts` and the imports below pointing
// at `../../../../rps/src/engine/market/`.
import { ARENA_BENCHMARK_SEEDS } from "../../../../rps/src/engine/market/agent"
import { ArenaMatch, seededRng } from "../../../../rps/src/engine/market/arena"

type Difficulty = "easy" | "medium" | "hard"

function run(seed: string, difficulty: Difficulty) {
  const match = new ArenaMatch({ seed, difficulty })
  const rng = seededRng(`${seed}:throw`)
  let obs = match.observe()
  let guard = 0
  while (!obs.done && guard++ < 200) {
    if (obs.status === "commit") {
      const throws = ["R", "P", "S"]
      const throwSym = throws[Math.floor(rng() * 3)]!
      obs = match.step({ type: "commit", throw: throwSym }).observation
    } else if (obs.status === "trade") {
      obs = match.step({ type: "wait" }).observation
    } else if (obs.status === "reveal") {
      obs = match.step({ type: "nextRound" }).observation
    } else {
      obs = match.step({ type: "wait" }).observation
    }
  }
  return { standings: obs.players, done: obs.done, status: obs.status, guard }
}

for (const diff of ["easy", "medium", "hard"] as Difficulty[]) {
  const totals: Record<string, number[]> = {}
  let completed = 0
  for (const seed of ARENA_BENCHMARK_SEEDS) {
    const { standings, done } = run(seed, diff)
    if (done) completed++
    for (const row of standings) (totals[row.name] ??= []).push(row.totalPnlCents)
  }
  console.log(`\n== ${diff} (${completed}/${ARENA_BENCHMARK_SEEDS.length} completed)`)
  for (const [name, vals] of Object.entries(totals)) {
    const sorted = vals.slice().sort((a, b) => a - b)
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length
    const median = sorted[Math.floor(sorted.length / 2)]!
    const p10 = sorted[Math.floor(sorted.length * 0.1)]!
    const wins = vals.filter((v) => v > 0).length
    console.log(`${name.padEnd(8)} median=${String(median).padStart(7)} mean=${mean.toFixed(1).padStart(8)} p10=${String(p10).padStart(7)} pos=${wins}/${vals.length}`)
  }
}
