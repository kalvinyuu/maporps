/** Client for the LAS harness work-loop API (MIT). Zero dependencies. */

export const DEFAULT_BASE_URL = "http://127.0.0.1:8787"

export class LasError extends Error {
  constructor(message, status = null, body = "") {
    super(message)
    this.name = "LasError"
    this.status = status
    this.body = body
  }
}

export class LasClient {
  constructor(baseUrl = process.env.LAS_URL || DEFAULT_BASE_URL, timeoutMs = 60000) {
    this.baseUrl = String(baseUrl).replace(/\/+$/, "")
    this.timeoutMs = timeoutMs
  }

  async request(method, path, body) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), this.timeoutMs)
    let response
    try {
      const init = {
        method,
        headers: { accept: "application/json", "content-type": "application/json" },
        signal: controller.signal,
      }
      if (body !== undefined) init.body = JSON.stringify(body)
      response = await fetch(this.baseUrl + path, init)
    } catch (error) {
      throw new LasError(`cannot reach LAS at ${this.baseUrl}: ${error.message}`)
    } finally {
      clearTimeout(timer)
    }
    const raw = await response.text()
    if (!response.ok) {
      throw new LasError(`${method} ${path} failed (${response.status}): ${raw.slice(0, 300)}`, response.status, raw)
    }
    if (!raw) return null
    try {
      return JSON.parse(raw)
    } catch {
      return raw
    }
  }

  executors() {
    return this.request("GET", "/api/work/executors")
  }
  listWork() {
    return this.request("GET", "/api/work")
  }
  createWork(outcome, task = "code.fill", params = {}) {
    return this.request("POST", "/api/work", { outcome, task, params })
  }
  getWork(id) {
    return this.request("GET", `/api/work/${encodeURIComponent(id)}`)
  }
  log(id) {
    return this.request("GET", `/api/work/${encodeURIComponent(id)}/log`)
  }
  runWork(id) {
    return this.request("POST", `/api/work/${encodeURIComponent(id)}/run`)
  }
  applyWork(id) {
    return this.request("POST", `/api/work/${encodeURIComponent(id)}/apply`)
  }
}
