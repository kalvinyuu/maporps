export declare const DEFAULT_BASE_URL: string

export declare class LasError extends Error {
  status: number | null
  body: string
  constructor(message: string, status?: number | null, body?: string)
}

export interface WorkOrder {
  id: string
  outcome: string
  task: string
  status: "queued" | "running" | "verified" | "blocked" | "failed" | "applied" | string
  [key: string]: unknown
}

export declare class LasClient {
  baseUrl: string
  timeoutMs: number
  constructor(baseUrl?: string, timeoutMs?: number)
  request(method: string, path: string, body?: unknown): Promise<unknown>
  executors(): Promise<unknown>
  listWork(): Promise<WorkOrder[] | unknown>
  createWork(outcome: string, task?: string, params?: Record<string, unknown>): Promise<WorkOrder>
  getWork(id: string): Promise<WorkOrder>
  log(id: string): Promise<string>
  runWork(id: string): Promise<WorkOrder>
  applyWork(id: string): Promise<WorkOrder>
}
