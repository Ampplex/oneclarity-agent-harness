import type {
  AppConfig,
  BenchmarkResponse,
  CostEstimate,
  MemoryListResponse,
  RunRecord,
  TraceEvent,
} from './types'

const TERMINAL_STATUSES = new Set([
  'COMPLETED',
  'STOPPED_BUDGET',
  'STOPPED_LOOP',
  'STOPPED_USER',
  'FAILED',
])

export function isTerminalStatus(status: string | undefined): boolean {
  return Boolean(status && TERMINAL_STATUSES.has(status))
}

export function parsePayload<T = Record<string, unknown>>(raw: string): T {
  try {
    return JSON.parse(raw) as T
  } catch {
    return {} as T
  }
}

export function formatCost(usd: number | null | undefined, digits = 4): string {
  if (usd == null || Number.isNaN(usd)) return '—'
  return `$${usd.toFixed(digits)}`
}

export function formatTokens(n: number | null | undefined): string {
  if (n == null) return '0'
  return n.toLocaleString()
}

export function formatErrorDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === 'string') return item
        if (item && typeof item === 'object') {
          const rec = item as { loc?: unknown[]; msg?: string }
          const loc = Array.isArray(rec.loc)
            ? rec.loc.filter((p) => p !== 'body').join('.')
            : ''
          return loc ? `${loc}: ${rec.msg ?? 'invalid'}` : (rec.msg ?? 'invalid')
        }
        return String(item)
      })
      .join('; ')
  }
  return 'Request failed.'
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (!(init?.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const res = await fetch(url, {
    ...init,
    headers,
  })
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`
    try {
      const body = (await res.json()) as { detail?: unknown }
      if (body.detail !== undefined) {
        message = formatErrorDetail(body.detail)
      }
    } catch {
      // keep default status text
    }
    throw new Error(message)
  }
  return (await res.json()) as T
}

export const api = {
  getConfig: () => requestJson<AppConfig>('/api/config'),
  estimateCost: (payload: { model: string; max_steps: number; max_cost_usd: number }) =>
    requestJson<CostEstimate>('/api/runs/estimate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  importZip: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return requestJson<{ repo_path: string; repo_name: string }>('/api/repositories/import/zip', {
      method: 'POST',
      body,
    })
  },
  importGitHub: (url: string) =>
    requestJson<{ repo_path: string; repo_name: string }>('/api/repositories/import/github', {
      method: 'POST',
      body: JSON.stringify({ url }),
    }),
  listMemories: (params?: { repo_key?: string; repo_path?: string; limit?: number }) => {
    const search = new URLSearchParams()
    if (params?.repo_key) search.set('repo_key', params.repo_key)
    if (params?.repo_path) search.set('repo_path', params.repo_path)
    if (params?.limit) search.set('limit', String(params.limit))
    const qs = search.toString()
    return requestJson<MemoryListResponse>(`/api/memories${qs ? `?${qs}` : ''}`)
  },
  deleteMemory: (memoryId: string) =>
    requestJson<{ memory_id: string; deleted: boolean }>(
      `/api/memories/${encodeURIComponent(memoryId)}`,
      { method: 'DELETE' },
    ),
  clearRepoMemories: (repoKey: string) =>
    requestJson<{ repo_key: string; deleted: number }>(
      `/api/memories?repo_key=${encodeURIComponent(repoKey)}`,
      { method: 'DELETE' },
    ),
  createRun: (payload: {
    task: string
    repo_path: string
    provider: string
    model: string
    test_command: string | null
    max_steps: number
    max_cost_usd: number
    max_seconds: number
    permission_mode: 'interactive' | 'autonomous'
    enable_memory?: boolean
  }) =>
    requestJson<{ run_id: string; status: string }>('/api/runs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listRuns: (limit = 50) => requestJson<RunRecord[]>(`/api/runs?limit=${limit}`),
  getRun: (runId: string) => requestJson<RunRecord>(`/api/runs/${encodeURIComponent(runId)}`),
  getEvents: (runId: string, afterEventId = 0) =>
    requestJson<TraceEvent[]>(
      `/api/runs/${encodeURIComponent(runId)}/events?after_event_id=${afterEventId}`,
    ),
  getDiff: (runId: string) =>
    requestJson<{ run_id: string; diff: string }>(`/api/runs/${encodeURIComponent(runId)}/diff`),
  pauseRun: (runId: string) =>
    requestJson<{ run_id: string; status: string }>(`/api/runs/${encodeURIComponent(runId)}/pause`, {
      method: 'POST',
    }),
  resumeRun: (runId: string) =>
    requestJson<{ run_id: string; status: string }>(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: 'POST',
    }),
  stopRun: (runId: string) =>
    requestJson<{ run_id: string; status: string }>(`/api/runs/${encodeURIComponent(runId)}/stop`, {
      method: 'POST',
    }),
  patchBudget: (
    runId: string,
    payload: { max_steps?: number; max_cost_usd?: number; max_seconds?: number },
  ) =>
    requestJson<RunRecord>(`/api/runs/${encodeURIComponent(runId)}/budget`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  decideApproval: (approvalId: string, decision: 'approved' | 'rejected', note = '') =>
    requestJson<{ approval_id: string; decision: string; note: string }>(
      `/api/approvals/${encodeURIComponent(approvalId)}/decide`,
      {
        method: 'POST',
        body: JSON.stringify({ decision, note }),
      },
    ),
  getBenchmarks: (batchId?: string) => {
    const qs = batchId ? `?batch_id=${encodeURIComponent(batchId)}` : ''
    return requestJson<BenchmarkResponse>(`/api/benchmarks${qs}`)
  },
}
