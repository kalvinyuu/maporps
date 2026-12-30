// JSON-lines bridge for the Python MAPPO (multi-agent) trainer.
//   in:  {"cmd":"reset","seed":"..."}           out: {agents:[{vector,mask}],rewards,done,phase,round}
//   in:  {"cmd":"step","actions":[a0..a4]}      out: same shape
// Optional opponent seat: reset with {"learners":1,"teachers":0,"external":1,
// "victimPolicy":"path.json"} — the server auto-plays external seats with that
// policy and exposes only learner seats to the Python trainer.
// Usage: bun ai/las/scripts/mapo-env-server.ts
import { readFileSync } from "node:fs"
import { MapoEnv } from "../../../rps/src/engine/market/mapoEnv"
import { policyAction, type PolicyWeights } from "../../../rps/src/engine/market/policy"

const env = new MapoEnv()
const decoder = new TextDecoder()
let buffer = ""
let learnerCount = 5
let externalCount = 0
let victim: PolicyWeights | null = null
let fullStep: Record<string, unknown> | null = null

function respond(message: unknown): void {
  process.stdout.write(`${JSON.stringify(message)}\n`)
}

function slimLearner(s: Record<string, unknown>): Record<string, unknown> {
  const agents = (s.agents as Record<string, unknown>[] | undefined) ?? []
  const rewards = (s.rewards as number[] | undefined) ?? []
  const { mask: _mask, ...rest0 } = (agents[0] ?? {}) as Record<string, unknown>
  const learnerAgents = agents.slice(0, learnerCount).map((agent, index) => {
    if (index === 0) return rest0
    const { mask: _m, ...rest } = agent
    return rest
  })
  return {
    ...s,
    agents: learnerAgents,
    rewards: rewards.slice(0, learnerCount),
    pnls: env.pnlCents,
  }
}

function fullAgents(): Record<string, unknown>[] {
  return ((fullStep?.agents as Record<string, unknown>[] | undefined) ?? []).slice()
}

function victimActions(learnerActions: number[]): number[] {
  if (!victim || externalCount < 1 || !fullStep) return learnerActions
  const agents = fullAgents()
  const phase = Number(fullStep.phase ?? 0)
  const actions = [...learnerActions]
  for (let i = learnerCount; i < learnerCount + externalCount; i++) {
    const agent = agents[i]
    if (!agent) throw new Error("missing external agent observation")
    actions.push(policyAction(victim, { ...(agent as never), phase }))
  }
  return actions
}

for await (const chunk of Bun.stdin.stream()) {
  buffer += decoder.decode(chunk, { stream: true })
  let breakIndex = buffer.indexOf("\n")
  while (breakIndex >= 0) {
    const line = buffer.slice(0, breakIndex).trim()
    buffer = buffer.slice(breakIndex + 1)
    breakIndex = buffer.indexOf("\n")
    if (!line) continue
    try {
      const message = JSON.parse(line) as {
        cmd?: string
        seed?: string
        difficulty?: "easy" | "medium" | "hard"
        learners?: number
        teachers?: number
        external?: number
        victimPolicy?: string
        actions?: number[]
      }
      if (message.cmd === "reset") {
        learnerCount = typeof message.learners === "number" ? message.learners : 5
        externalCount = typeof message.external === "number" ? message.external : 0
        victim =
          message.victimPolicy && message.victimPolicy.length > 0
            ? (JSON.parse(readFileSync(message.victimPolicy, "utf8")) as PolicyWeights)
            : null
        const step = env.reset(String(message.seed ?? "mapo"), {
          difficulty: message.difficulty,
          learners: learnerCount,
          teachers: typeof message.teachers === "number" ? message.teachers : undefined,
          external: externalCount,
        }) as unknown as Record<string, unknown>
        fullStep = step
        respond(slimLearner(step))
      } else if (message.cmd === "step") {
        const learnerActions = Array.isArray(message.actions) ? message.actions : []
        const actions = victimActions(learnerActions)
        const step = env.step(actions) as unknown as Record<string, unknown>
        fullStep = step
        respond(slimLearner(step))
      } else if (message.cmd === "quit") {
        process.exit(0)
      } else {
        respond({ error: "unknown command" })
      }
    } catch (error) {
      respond({ error: error instanceof Error ? error.message : "bad request" })
    }
  }
}
