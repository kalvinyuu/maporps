// Confidence-calibration probe + gate test for the MAPPO actor on the RPS arena.
// Usage: bun ai/las/scripts/research_gate.ts stats [easy|medium|hard] [games]
//        bun ai/las/scripts/research_gate.ts gate [easy|medium|hard] [games]
import mappoRaw from "../weights/mappo_policy.json"
import hardRaw from "../weights/policy_hard.json"
import { MarketRlEnv } from "../../../rps/src/engine/market/rlEnv"
import {
  policyDecision,
  policyForward,
  type PolicyWeights,
} from "../../../rps/src/engine/market/policy"
import { RL_OP_BUY, RL_OP_CLOSE, RL_OP_SHORT, RL_PHASE_COMMIT, RL_PHASE_TRADE } from "../../../rps/src/engine/market/rlSchema"
import type { MarketDifficulty } from "../../../rps/src/engine/market/types"

const mappo = mappoRaw as unknown as PolicyWeights
const hard = hardRaw as unknown as PolicyWeights

function softmaxStats(logits: readonly number[], mask: readonly number[]) {
  let max = -Infinity
  for (let i = 0; i < logits.length; i++) if (mask[i] === 1 && logits[i]! > max) max = logits[i]!
  let sum = 0
  let best = -1
  let bestScore = -Infinity
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] !== 1) continue
    sum += Math.exp(logits[i]! - max)
    if (logits[i]! > bestScore) {
      bestScore = logits[i]!
      best = i
    }
  }
  let maxP = 0
  let entropy = 0
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] !== 1) continue
    const p = Math.exp(logits[i]! - max) / sum
    if (p > maxP) maxP = p
    if (p > 0) entropy -= p * Math.log(p)
  }
  const legal = mask.reduce((s, v) => s + (v === 1 ? 1 : 0), 0)
  return { best, maxP, entropy, normalized: legal > 1 ? entropy / Math.log(legal) : 0, legal }
}

function probe(env: MarketRlEnv, step: any) {
  const logits = policyForward(mappo, step.vector)
  const op = softmaxStats(logits.op, step.opMask)
  let c = { maxP: 1, entropy: 0, normalized: 0, legal: 1 }
  let s = { maxP: 1, entropy: 0, normalized: 0, legal: 1 }
  if (step.phase === RL_PHASE_TRADE) {
    if (op.best === RL_OP_BUY || op.best === RL_OP_SHORT) {
      c = softmaxStats(logits.contract, step.contractTradeMask)
      s = softmaxStats(logits.stake, step.stakeMask)
    } else if (op.best === RL_OP_CLOSE) {
      c = softmaxStats(logits.contract, step.contractCloseMask)
    }
  }
  // Probability mass on trading ops (buy/short/close) under the masked op distribution.
  let opSum = 0
  for (let i = 0; i < logits.op.length; i++) if (step.opMask[i] === 1) opSum += Math.exp(logits.op[i]! - Math.max(...logits.op.filter((_, k) => step.opMask[k] === 1)))
  let tradeMass = 0
  for (const i of [RL_OP_BUY, RL_OP_SHORT, RL_OP_CLOSE]) {
    if (step.opMask[i] === 1) {
      const m = Math.max(...logits.op.filter((_, k) => step.opMask[k] === 1))
      tradeMass += Math.exp(logits.op[i]! - m) / opSum
    }
  }
  return { op, c, s, tradeMass }
}

function quantile(values: number[], q: number) {
  const s = [...values].sort((a, b) => a - b)
  if (!s.length) return 0
  const pos = (s.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.min(lo + 1, s.length - 1)
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo)
}

function corr(xs: number[], ys: number[]) {
  const n = xs.length
  const mx = xs.reduce((a, b) => a + b, 0) / n
  const my = ys.reduce((a, b) => a + b, 0) / n
  let num = 0
  let dx = 0
  let dy = 0
  for (let i = 0; i < n; i++) {
    num += (xs[i]! - mx) * (ys[i]! - my)
    dx += (xs[i]! - mx) ** 2
    dy += (ys[i]! - my) ** 2
  }
  return num / Math.sqrt(dx * dy || 1)
}

function summary(pnls: number[]) {
  const mean = pnls.reduce((a, b) => a + b, 0) / pnls.length
  const sorted = [...pnls].sort((a, b) => a - b)
  const cvar5 = sorted.slice(0, Math.max(1, Math.ceil(sorted.length * 0.05))).reduce((a, b) => a + b, 0) / Math.max(1, Math.ceil(sorted.length * 0.05))
  return {
    n: pnls.length,
    median: quantile(pnls, 0.5),
    mean,
    p10: quantile(pnls, 0.1),
    p90: quantile(pnls, 0.9),
    cvar5,
    positive: pnls.filter((v) => v > 0).length,
  }
}

function run(seed: string, difficulty: MarketDifficulty, gate: null | { policy: PolicyWeights | "teacher" | "wait"; maxOpEntropy?: number; minOpMaxP?: number; minContractMaxP?: number; minCommitMaxP?: number }) {
  const env = new MarketRlEnv({ difficulty })
  let step = env.reset(seed, difficulty)
  let gated = 0
  let steps = 0
  let entropySum = 0
  let opMaxPSum = 0
  let contractMaxPSum = 0
  let tradeMassSum = 0
  let lowConfTrades = 0
  let tradeSteps = 0
  let tradeEntropySum = 0
  let tradeOpMaxPSum = 0
  while (!step.done) {
    steps++
    const p = probe(env, step)
    entropySum += p.op.normalized
    opMaxPSum += p.op.maxP
    contractMaxPSum += p.c.maxP
    tradeMassSum += p.tradeMass
    const isTrade = step.phase === RL_PHASE_TRADE
    if (isTrade) {
      tradeSteps++
      tradeEntropySum += p.op.normalized
      tradeOpMaxPSum += p.op.maxP
      if (p.op.normalized > 0.45 || p.c.maxP < 0.8) lowConfTrades++
    }
    let action: number
    if (gate) {
      const uncertainCommit =
        step.phase === RL_PHASE_COMMIT &&
        gate.minCommitMaxP !== undefined &&
        p.op.maxP < gate.minCommitMaxP
      const uncertainTrade =
        isTrade &&
        ((gate.maxOpEntropy !== undefined && p.op.normalized > gate.maxOpEntropy) ||
          (gate.minOpMaxP !== undefined && p.op.maxP < gate.minOpMaxP) ||
          (gate.minContractMaxP !== undefined && p.c.maxP < gate.minContractMaxP))
      const uncertain = uncertainCommit || uncertainTrade
      if (uncertain) {
        gated++
        if (gate.policy === "wait") {
          action = step.phase === RL_PHASE_TRADE ? 0 : policyDecision(mappo, step).flatAction
        } else if (gate.policy === "teacher") action = env.expertAction()
        else action = policyDecision(gate.policy, step).flatAction
      } else {
        action = policyDecision(mappo, step).flatAction
      }
    } else {
      action = policyDecision(mappo, step).flatAction
    }
    step = env.step(action)
  }
  return {
    pnl: env.pnlCents,
    gated,
    steps,
    avgOpEntropy: entropySum / steps,
    avgOpMaxP: opMaxPSum / steps,
    avgContractMaxP: contractMaxPSum / steps,
    avgTradeMass: tradeMassSum / steps,
    avgTradeOpEntropy: tradeSteps ? tradeEntropySum / tradeSteps : 0,
    avgTradeOpMaxP: tradeSteps ? tradeOpMaxPSum / tradeSteps : 0,
    lowConfTradeFrac: tradeSteps ? lowConfTrades / tradeSteps : 0,
  }
}

const mode = Bun.argv[2] ?? "stats"
const difficulty = (Bun.argv[3] ?? "hard") as MarketDifficulty
const games = Number(Bun.argv[4] ?? 100)
const policy = (Bun.argv[5] ?? "teacher") as "teacher" | "hard" | "wait"
const seedStart = Number(Bun.argv[6] ?? 1)
const seeds = Array.from({ length: games }, (_, i) => `arena-${i + seedStart}`)
const fallback: PolicyWeights | "teacher" | "wait" =
  policy === "teacher" ? "teacher" : policy === "wait" ? "wait" : (hard as PolicyWeights)

if (mode === "stats") {
  const rows = seeds.map((s) => ({ seed: s, ...run(s, difficulty, null) }))
  const pnls = rows.map((r) => r.pnl)
  console.log(`stats ${difficulty} n=${games}`, summary(pnls))
  console.log(
    "corr pnl vs:",
    {
      avgOpEntropy: corr(rows.map((r) => r.avgOpEntropy), pnls).toFixed(3),
      avgOpMaxP: corr(rows.map((r) => r.avgOpMaxP), pnls).toFixed(3),
      avgTradeOpEntropy: corr(rows.map((r) => r.avgTradeOpEntropy), pnls).toFixed(3),
      avgTradeOpMaxP: corr(rows.map((r) => r.avgTradeOpMaxP), pnls).toFixed(3),
      avgContractMaxP: corr(rows.map((r) => r.avgContractMaxP), pnls).toFixed(3),
      avgTradeMass: corr(rows.map((r) => r.avgTradeMass), pnls).toFixed(3),
      lowConfTradeFrac: corr(rows.map((r) => r.lowConfTradeFrac), pnls).toFixed(3),
    },
  )
  // Quartile mean PnL by avg op entropy.
  const sorted = [...rows].sort((a, b) => a.avgTradeOpEntropy - b.avgTradeOpEntropy)
  const q = Math.floor(sorted.length / 4)
  for (let i = 0; i < 4; i++) {
    const slice = sorted.slice(i * q, i === 3 ? sorted.length : (i + 1) * q)
    const mean = slice.reduce((a, b) => a + b.pnl, 0) / slice.length
    console.log(`entropyQ${i + 1} meanPnl=${mean.toFixed(0)} median=${quantile(slice.map((r) => r.pnl), 0.5).toFixed(0)}`)
  }
} else if (mode === "gate") {
  const base = seeds.map((s) => run(s, difficulty, null))
  console.log(`baseline ${difficulty}`, summary(base.map((r) => r.pnl)))
  const configs: Array<[string, any]> = [
    ["tradeOpMax<0.55", { minOpMaxP: 0.55 }],
    ["tradeOpMax<0.7", { minOpMaxP: 0.7 }],
    ["tradeOpMax<0.8", { minOpMaxP: 0.8 }],
    ["tradeCMax<0.8", { minContractMaxP: 0.8 }],
  ]
  for (const [name, cfg] of configs) {
    const rows = seeds.map((s) => run(s, difficulty, { policy: fallback, ...cfg }))
    const pnls = rows.map((r) => r.pnl)
    const gated = rows.reduce((a, r) => a + r.gated, 0)
    const steps = rows.reduce((a, r) => a + r.steps, 0)
    console.log(name, summary(pnls), `gated=${gated}/${steps}`)
  }
}
