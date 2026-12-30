// Head-to-head evaluation: two policies on the same MapoEnv, one learner seat
// and one external policy seat, against the scripted bots.
// Usage: bun las/scripts/head-to-head.ts [--games 20] [--difficulty medium]
//   [--policy-a las/weights/mappo_policy.json] [--policy-b las/weights/policy.json]
import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { MapoEnv } from "../../../rps/src/engine/market/mapoEnv"
import { policyAction, type PolicyWeights } from "../../../rps/src/engine/market/policy"

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`)
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1]! : fallback
}

const root = resolve(import.meta.dir, "../..")
const policyA = JSON.parse(
  readFileSync(resolve(root, arg("policy-a", "las/weights/mappo_policy.json")), "utf8"),
) as PolicyWeights
const policyB = JSON.parse(
  readFileSync(resolve(root, arg("policy-b", "las/weights/policy.json")), "utf8"),
) as PolicyWeights
const games = Number(arg("games", "20"))
const difficulty = arg("difficulty", "easy") as "easy" | "medium" | "hard"
const prefix = arg("seed-prefix", "h2h")
const env = new MapoEnv()
const pnlsA: number[] = []
const pnlsB: number[] = []
const seat0 = { a: [] as number[], b: [] as number[] }
const seat1 = { a: [] as number[], b: [] as number[] }
for (let game = 0; game < games; game++) {
  const seed = `${prefix}-${game + 1}`
  for (const swap of [false, true]) {
    const learnerWeights = swap ? policyB : policyA
    const externalWeights = swap ? policyA : policyB
    let step = env.reset(seed, { difficulty, learners: 1, teachers: 0, external: 1 })
    while (!step.done) {
      const [seatA, seatB] = step.agents
      if (!seatA || !seatB) throw new Error("expected two controlled seats")
      step = env.step([
        policyAction(learnerWeights, { ...seatA, phase: step.phase }),
        policyAction(externalWeights, { ...seatB, phase: step.phase }),
      ])
    }
    const [learnerPnl, externalPnl] = env.pnlCents
    const a = (swap ? externalPnl : learnerPnl) ?? 0
    const b = (swap ? learnerPnl : externalPnl) ?? 0
    pnlsA.push(a)
    pnlsB.push(b)
    if (swap) {
      seat1.a.push(a)
      seat0.b.push(b)
    } else {
      seat0.a.push(a)
      seat1.b.push(b)
    }
  }
}

function summary(values: number[]) {
  const ordered = [...values].sort((x, y) => x - y)
  const median = ordered[Math.floor(ordered.length / 2)] ?? 0
  return {
    mean: Math.round(values.reduce((n, v) => n + v, 0) / Math.max(1, values.length)),
    median: Math.round(median),
    wins: values.filter((v) => v > 0).length,
  }
}

const total = pnlsA.length
const winsA = pnlsA.filter((a, i) => a > (pnlsB[i] ?? 0)).length
const winsB = pnlsA.filter((a, i) => a < (pnlsB[i] ?? 0)).length
const sweep = (values: number[]) => Math.round(values.reduce((n, v) => n + v, 0) / Math.max(1, values.length))
console.log(
  JSON.stringify(
    {
      seeds: games,
      gamesPerPolicy: total,
      difficulty,
      paired: true,
      policyA: summary(pnlsA),
      policyB: summary(pnlsB),
      seatCheck: {
        aAsLearnerMean: sweep(seat0.a),
        aAsExternalMean: sweep(seat1.a),
        bAsLearnerMean: sweep(seat0.b),
        bAsExternalMean: sweep(seat1.b),
      },
      aBeatsB: winsA,
      bBeatsA: winsB,
      ties: total - winsA - winsB,
      meanAdvantageCentsAOverB: sweep(pnlsA) - sweep(pnlsB),
    },
    null,
    2,
  ),
)
