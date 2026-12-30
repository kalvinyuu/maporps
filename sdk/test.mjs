import assert from "node:assert/strict"
import http from "node:http"
import { after, before, test } from "node:test"
import { LasClient, LasError } from "./index.js"

const calls = []
let server
let client

before(async () => {
  server = http.createServer((req, res) => {
    let raw = ""
    req.on("data", (chunk) => (raw += chunk))
    req.on("end", () => {
      const payload = raw ? JSON.parse(raw) : null
      calls.push({ method: req.method, url: req.url, payload })
      const send = (status, body) => {
        res.writeHead(status, { "content-type": "application/json" })
        res.end(JSON.stringify(body))
      }
      if (req.url === "/api/work/executors") return send(200, { executors: ["code.fill", "code.assess"] })
      if (req.url === "/api/work" && req.method === "POST") return send(201, { id: "w1", outcome: payload.outcome })
      if (req.url === "/api/work/w1/log") return send(200, "log text")
      if (req.url === "/api/work/w1/apply") return send(409, { error: "work order is not verified" })
      return send(404, { error: "not found" })
    })
  })
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve))
  client = new LasClient(`http://127.0.0.1:${server.address().port}`, 5000)
})

after(() => {
  server.close()
})

test("executors and createWork send expected request", async () => {
  calls.length = 0
  const executors = await client.executors()
  assert.equal(executors.executors[0], "code.fill")
  const work = await client.createWork("add a test", "code.fill", { file: "a.ts", symbol: "f" })
  assert.equal(work.id, "w1")
  assert.deepEqual(calls.at(-1), {
    method: "POST",
    url: "/api/work",
    payload: { outcome: "add a test", task: "code.fill", params: { file: "a.ts", symbol: "f" } },
  })
})

test("HTTP errors raise LasError with status and body", async () => {
  await assert.rejects(() => client.applyWork("w1"), (error) => {
    assert.ok(error instanceof LasError)
    assert.equal(error.status, 409)
    assert.match(error.body, /not verified/)
    return true
  })
})

test("log returns plain text", async () => {
  assert.equal(await client.log("w1"), "log text")
})
