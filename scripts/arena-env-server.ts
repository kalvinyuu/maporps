// JSON-lines bridge for the Python PPO trainer:
//   in:  {"cmd":"reset","seed":"..."}            out: {vector,mask,reward,done,phase}
//   in:  {"cmd":"step","action":12}              out: {vector,mask,reward,done,phase}
// Usage: bun ai/las/scripts/arena-env-server.ts
import { MarketRlEnv } from "../../../rps/src/engine/market/rlEnv"

const env = new MarketRlEnv()
const decoder = new TextDecoder()
let buffer = ""

function respond(message: unknown): void {
  process.stdout.write(`${JSON.stringify(message)}\n`)
}

function slim(step: Record<string, unknown>): Record<string, unknown> {
  const { mask: _mask, ...rest } = step
  return rest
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
        action?: number
      }
      if (message.cmd === "reset") {
        respond(
          slim(
            env.reset(String(message.seed ?? "rl"), message.difficulty) as unknown as Record<
              string,
              unknown
            >,
          ),
        )
      } else if (message.cmd === "step") {
        respond(slim(env.step(Number(message.action)) as unknown as Record<string, unknown>))
      } else if (message.cmd === "expert") {
        respond({ action: env.expertAction() })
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
