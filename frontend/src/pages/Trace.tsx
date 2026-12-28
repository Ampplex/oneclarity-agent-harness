import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, formatCost, formatTokens, parsePayload } from '../api'
import { StatusBadge } from '../components/StatusBadge'
import type { RunRecord, TraceEvent } from '../types'

interface FailureHint {
  step: number
  summary: string
}

function detectFailure(run: RunRecord | null, events: TraceEvent[]): FailureHint | null {
  const stoppedStatuses = ['STOPPED_LOOP', 'STOPPED_BUDGET', 'STOPPED_USER']

  if (run && stoppedStatuses.includes(run.status)) {
    const terminalEvent = [...events]
      .reverse()
      .find((ev) => {
        if (ev.event_type !== 'status_change') return false
        const p = parsePayload<{ status?: string }>(ev.payload_json)
        return p.status === run.status
      })
    const terminalPayload = terminalEvent
      ? parsePayload<{ reason?: string }>(terminalEvent.payload_json)
      : null
    const reason = run.stop_reason?.trim() || terminalPayload?.reason?.trim()
    const latestStep = events.reduce((max, ev) => Math.max(max, ev.step_number || 0), 0)

    return {
      step: terminalEvent?.step_number || latestStep || 1,
      summary: reason ? `${run.status}: ${reason}` : `${run.status}: Run stopped before completion.`,
    }
  }

  for (const ev of events) {
    if (ev.event_type === 'verification') {
      const p = parsePayload<{ passed?: boolean; command?: string; exit_code?: number }>(ev.payload_json)
      if (!p.passed) {
        return {
          step: ev.step_number || 1,
          summary: `Verification failed (${p.command ?? 'tests'} exited with ${p.exit_code ?? 'non-zero'}).`,
        }
      }
    }
    if (ev.event_type === 'error') {
      const p = parsePayload<{ error?: string }>(ev.payload_json)
      return { step: ev.step_number || 1, summary: `Runtime error: ${p.error ?? 'unknown error'}` }
    }
    if (ev.event_type === 'status_change') {
      const p = parsePayload<{ status?: string; reason?: string }>(ev.payload_json)
      if (p.status && ['STOPPED_LOOP', 'STOPPED_BUDGET', 'STOPPED_USER'].includes(p.status)) {
        return {
          step: ev.step_number || 1,
          summary: `${p.status}: ${p.reason ?? 'Run stopped before completion.'}`,
        }
      }
    }
    if (ev.event_type === 'tool_result') {
      const p = parsePayload<{ rejected?: boolean; name?: string }>(ev.payload_json)
      if (p.rejected) {
        return {
          step: ev.step_number || 1,
          summary: `Tool call '${p.name ?? 'tool'}' was rejected by user.`,
        }
      }
    }
  }
  if (run?.status === 'FAILED') {
    const failedEvent = [...events].reverse().find((ev) =>
      ev.event_type === 'error' ||
      (ev.event_type === 'status_change' &&
        parsePayload<{ status?: string }>(ev.payload_json).status === 'FAILED')
    )
    const failedPayload = failedEvent?.event_type === 'status_change'
      ? parsePayload<{ reason?: string }>(failedEvent.payload_json)
      : null
    const reason = run.stop_reason?.trim() || failedPayload?.reason?.trim()
    return {
      step: failedEvent?.step_number || 1,
      summary: reason ? `Runtime error: ${reason}` : 'Runtime error: Run failed before completion.',
    }
  }
  if (run && stoppedStatuses.includes(run.status)) {
    return { step: 1, summary: `Run finished with status ${run.status}.` }
  }
  return null
}

export function Trace() {
  const { runId } = useParams()
  const navigate = useNavigate()

  const [runs, setRuns] = useState<RunRecord[]>([])
  const [selectedRun, setSelectedRun] = useState<RunRecord | null>(null)
  const [events, setEvents] = useState<TraceEvent[]>([])
  const [selectedStep, setSelectedStep] = useState<number>(1)
  const [showModelInput, setShowModelInput] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .listRuns(100)
      .then((list) => {
        setRuns(list)
        if (!runId && list.length > 0) {
          navigate(`/trace/${list[0].run_id}`, { replace: true })
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to list runs.'))
  }, [runId, navigate])

  useEffect(() => {
    if (!runId) {
      setSelectedRun(null)
      setEvents([])
      return
    }
    Promise.all([api.getRun(runId), api.getEvents(runId, 0)])
      .then(([r, evs]) => {
        setSelectedRun(r)
        setEvents(evs)
        const steps = Array.from(new Set(evs.map((e) => e.step_number).filter((s) => s > 0))).sort((a, b) => a - b)
        setSelectedStep(steps[0] ?? 1)
        setError(null)
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load trace.'))
  }, [runId])

  const stepNumbers = useMemo(() => {
    const uniq = Array.from(new Set(events.map((e) => e.step_number).filter((s) => s > 0))).sort((a, b) => a - b)
    return uniq
  }, [events])

  const failure = useMemo(() => detectFailure(selectedRun, events), [selectedRun, events])

  const memoryRecall = useMemo(() => {
    const ev = events.find((e) => e.event_type === 'memory_recall')
    if (!ev) return null
    return parsePayload<{
      repo_key?: string
      count?: number
      injected_chars?: number
      memories?: Array<{
        memory_id: string
        run_id: string
        outcome: string
        test_command?: string | null
        files_touched?: string[]
        summary: string
        signals?: string[]
        score?: number
      }>
    }>(ev.payload_json)
  }, [events])

  const stepEvents = useMemo(
    () => events.filter((e) => e.step_number === selectedStep && e.event_type !== 'diff_update'),
    [events, selectedStep],
  )

  const stepMeta = useMemo(() => {
    const mc = stepEvents.find((e) => e.event_type === 'model_call')
    return {
      inputTokens: mc?.input_tokens ?? 0,
      cachedTokens: mc?.cached_tokens ?? 0,
      outputTokens: mc?.output_tokens ?? 0,
      costUsd: mc?.cost_usd ?? 0,
      latencyMs: mc?.latency_ms ?? 0,
    }
  }, [stepEvents])

  const modelCall = stepEvents.find((e) => e.event_type === 'model_call')
  const modelPayload = modelCall
    ? parsePayload<{
        model_input?: { system_prompt?: string; messages?: unknown[] }
        text?: string | null
        tool_calls?: Array<{ id: string; name: string; arguments: unknown }>
      }>(modelCall.payload_json)
    : null

  const stepIdx = stepNumbers.indexOf(selectedStep)

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_1fr]">
      <aside className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
        <h1 className="px-1 text-sm font-semibold text-slate-200">Past Runs</h1>
        <div className="mt-3 max-h-[75vh] space-y-1.5 overflow-auto">
          {runs.length === 0 ? (
            <p className="px-1 text-xs text-slate-400">No runs recorded yet.</p>
          ) : (
            runs.map((r) => (
              <Link
                key={r.run_id}
                to={`/trace/${r.run_id}`}
                className={`block rounded-lg border px-2.5 py-2 transition ${
                  r.run_id === runId
                    ? 'border-sky-500/50 bg-sky-500/10'
                    : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs text-slate-300">{r.run_id}</span>
                  <StatusBadge status={r.status} />
                </div>
                <p className="mt-1 line-clamp-2 text-xs text-slate-400">{r.task}</p>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500">
                  <span>{formatCost(r.total_cost_usd, 4)}</span>
                  <span>{new Date(r.created_at).toLocaleTimeString()}</span>
                </div>
              </Link>
            ))
          )}
        </div>
      </aside>

      <section className="space-y-4">
        {error && (
          <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-sm text-rose-200">
            Error: {error}
          </div>
        )}

        {!selectedRun ? (
          <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center text-sm text-slate-400">
            Select a run from the left sidebar to inspect step-by-step traces.
          </div>
        ) : (
          <>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusBadge status={selectedRun.status} />
                    <span className="font-mono text-xs text-slate-400">{selectedRun.run_id}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                      {selectedRun.provider}/{selectedRun.model}
                    </span>
                  </div>
                  <p className="mt-2 text-sm text-slate-200">{selectedRun.task}</p>
                </div>
                <div className="text-right font-mono text-xs text-slate-400">
                  <div className="text-sm font-semibold text-emerald-300">
                    Total: {formatCost(selectedRun.total_cost_usd, 5)}
                  </div>
                  <Link to={`/runs/${selectedRun.run_id}`} className="mt-1 inline-block text-sky-300 hover:underline">
                    Open Live View →
                  </Link>
                </div>
              </div>
            </div>

            {failure && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-950/25 px-4 py-3 text-sm text-rose-200">
                <div>
                  <span className="font-semibold">Failure / Stop Root Cause (step {failure.step}):</span>{' '}
                  {failure.summary}
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedStep(failure.step)}
                  className="rounded border border-rose-400/50 bg-rose-500/20 px-2.5 py-1 text-xs font-medium text-rose-100 hover:bg-rose-500/30"
                >
                  Jump to step {failure.step}
                </button>
              </div>
            )}

            {memoryRecall && (memoryRecall.memories?.length ?? 0) > 0 && (
              <div className="rounded-xl border border-teal-500/40 bg-teal-950/20 p-4 text-xs text-teal-100">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-teal-300">
                    Cross-Run Memory Injected at Step 0 ({memoryRecall.count ?? memoryRecall.memories?.length}{' '}
                    notes · {memoryRecall.injected_chars ?? 0} chars)
                  </span>
                  {memoryRecall.repo_key && (
                    <span className="font-mono text-slate-400">{memoryRecall.repo_key}</span>
                  )}
                </div>
                <div className="mt-2.5 space-y-2">
                  {(memoryRecall.memories ?? []).map((m) => (
                    <div key={m.memory_id} className="rounded-lg border border-teal-500/25 bg-slate-950/80 p-2.5">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                        <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-teal-200">{m.outcome}</span>
                        {m.signals && m.signals.length > 0 && (
                          <span className="text-slate-400">via {m.signals.join(' + ')}</span>
                        )}
                        {m.test_command && <span className="text-emerald-300">{m.test_command}</span>}
                        {m.files_touched && m.files_touched.length > 0 && (
                          <span className="text-slate-400">files: {m.files_touched.join(', ')}</span>
                        )}
                      </div>
                      <p className="mt-1 text-slate-200">{m.summary}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {stepNumbers.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    disabled={stepIdx <= 0}
                    onClick={() => setSelectedStep(stepNumbers[Math.max(0, stepIdx - 1)])}
                    className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs disabled:opacity-40"
                  >
                    ← Prev
                  </button>
                  <div className="flex flex-1 flex-wrap gap-1.5">
                    {stepNumbers.map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => setSelectedStep(s)}
                        className={`rounded px-2.5 py-1 font-mono text-xs transition ${
                          s === selectedStep
                            ? 'bg-sky-500 font-semibold text-slate-950'
                            : failure?.step === s
                              ? 'border border-rose-500/50 bg-rose-950/40 text-rose-200'
                              : 'border border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    disabled={stepIdx < 0 || stepIdx >= stepNumbers.length - 1}
                    onClick={() => setSelectedStep(stepNumbers[Math.min(stepNumbers.length - 1, stepIdx + 1)])}
                    className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs disabled:opacity-40"
                  >
                    Next →
                  </button>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-2 text-xs sm:grid-cols-5">
                  <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                    <div className="text-slate-400">Input Tokens</div>
                    <div className="mt-0.5 font-mono text-sm text-slate-100">{formatTokens(stepMeta.inputTokens)}</div>
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                    <div className="text-slate-400">Cached Tokens</div>
                    <div className="mt-0.5 font-mono text-sm text-sky-300">{formatTokens(stepMeta.cachedTokens)}</div>
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                    <div className="text-slate-400">Output Tokens</div>
                    <div className="mt-0.5 font-mono text-sm text-slate-100">{formatTokens(stepMeta.outputTokens)}</div>
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                    <div className="text-slate-400">Step Cost</div>
                    <div className="mt-0.5 font-mono text-sm text-emerald-300">{formatCost(stepMeta.costUsd, 5)}</div>
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                    <div className="text-slate-400">Latency</div>
                    <div className="mt-0.5 font-mono text-sm text-slate-100">{stepMeta.latencyMs} ms</div>
                  </div>
                </div>
              </div>
            )}

            {modelPayload && (
              <div className="grid gap-4 lg:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-slate-200">Model Input</h2>
                    <button
                      type="button"
                      onClick={() => setShowModelInput((v) => !v)}
                      className="text-xs text-sky-300 hover:underline"
                    >
                      {showModelInput ? 'Collapse' : 'Expand'}
                    </button>
                  </div>
                  {showModelInput && (
                    <div className="mt-3 space-y-2">
                      {modelPayload.model_input ? (
                        <>
                          <details className="rounded border border-slate-800 bg-slate-950 p-2">
                            <summary className="cursor-pointer text-xs font-medium text-slate-300">
                              System prompt
                            </summary>
                            <pre className="mt-2 whitespace-pre-wrap font-mono text-xs text-slate-400">
                              {modelPayload.model_input.system_prompt}
                            </pre>
                          </details>
                          <pre className="max-h-96 overflow-auto rounded border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-300">
                            {JSON.stringify(modelPayload.model_input.messages, null, 2)}
                          </pre>
                        </>
                      ) : (
                        <p className="text-xs text-slate-400">
                          No model_input snapshot stored on this historical step.
                        </p>
                      )}
                    </div>
                  )}
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                  <h2 className="text-sm font-semibold text-slate-200">Model Output & Tool Calls</h2>
                  <div className="mt-3 space-y-2">
                    {modelPayload.text && (
                      <pre className="whitespace-pre-wrap rounded border border-slate-800 bg-slate-950 p-3 text-xs text-slate-200">
                        {modelPayload.text}
                      </pre>
                    )}
                    {modelPayload.tool_calls && modelPayload.tool_calls.length > 0 ? (
                      modelPayload.tool_calls.map((tc) => (
                        <pre key={tc.id} className="overflow-auto rounded border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-amber-200">
                          {tc.name}({JSON.stringify(tc.arguments, null, 2)})
                        </pre>
                      ))
                    ) : (
                      <p className="text-xs text-slate-400">No tool calls emitted (model attempted to finish).</p>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <h2 className="text-sm font-semibold text-slate-200">Events in Step {selectedStep}</h2>
              {stepEvents.filter((e) => e.event_type !== 'model_call').length === 0 ? (
                <p className="text-xs text-slate-400">No tool, verification, or control events in this step.</p>
              ) : (
                stepEvents
                  .filter((e) => e.event_type !== 'model_call')
                  .map((ev) => (
                    <div key={ev.event_id} className="rounded-lg border border-slate-800 bg-slate-950 p-3">
                      <div className="text-xs font-semibold text-sky-300">{ev.event_type}</div>
                      <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-300">
                        {JSON.stringify(parsePayload(ev.payload_json), null, 2)}
                      </pre>
                    </div>
                  ))
              )}
            </div>
          </>
        )}
      </section>
    </div>
  )
}
