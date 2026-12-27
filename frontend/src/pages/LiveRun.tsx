import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api, formatCost, formatTokens, isTerminalStatus, parsePayload } from '../api'
import { DiffViewer } from '../components/DiffViewer'
import { StatusBadge } from '../components/StatusBadge'
import { useRunStream } from '../hooks/useRunStream'
import type { TraceEvent } from '../types'

function EventCard({ event }: { event: TraceEvent }) {
  const payload = parsePayload<Record<string, unknown>>(event.payload_json)
  const label = event.event_type

  if (label === 'model_call') {
    const toolCalls = (payload.tool_calls as Array<{ id: string; name: string; arguments: unknown }>) ?? []
    const text = typeof payload.text === 'string' ? payload.text : ''
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-sky-300">Step {event.step_number} · model_call</span>
          <span className="font-mono text-slate-400">
            in {formatTokens(event.input_tokens)} · cached {formatTokens(event.cached_tokens)} · out{' '}
            {formatTokens(event.output_tokens)} · {formatCost(event.cost_usd, 5)} · {event.latency_ms}ms
          </span>
        </div>
        {text && <p className="mt-2 whitespace-pre-wrap text-sm text-slate-200">{text}</p>}
        {toolCalls.length > 0 && (
          <div className="mt-2 space-y-1">
            {toolCalls.map((tc) => (
              <div key={tc.id} className="rounded border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-300">
                <span className="text-amber-300">{tc.name}</span>({JSON.stringify(tc.arguments)})
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }

  if (label === 'tool_result') {
    const ok = Boolean(payload.ok)
    const rejected = Boolean(payload.rejected)
    const output = String(payload.output ?? '')
    return (
      <div className={`rounded-lg border p-3 ${rejected ? 'border-amber-500/40 bg-amber-950/20' : ok ? 'border-slate-800 bg-slate-950/80' : 'border-rose-500/35 bg-rose-950/20'}`}>
        <div className="flex items-center justify-between text-xs">
          <span className={`font-medium ${rejected ? 'text-amber-300' : ok ? 'text-emerald-300' : 'text-rose-300'}`}>
            Step {event.step_number} · tool_result ({String(payload.name ?? '')}) {rejected ? 'REJECTED' : ok ? 'OK' : 'ERR'}
          </span>
        </div>
        <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-300">
          {output.length > 1500 ? `${output.slice(0, 1500)}\n... [view full in Trace]` : output}
        </pre>
      </div>
    )
  }

  if (label === 'verification') {
    const passed = Boolean(payload.passed)
    const skipped = Boolean(payload.skipped)
    return (
      <div className={`rounded-lg border p-3 ${passed ? 'border-emerald-500/40 bg-emerald-950/25' : 'border-rose-500/40 bg-rose-950/25'}`}>
        <div className="text-xs font-semibold">
          Step {event.step_number} · verification{' '}
          <span className={passed ? 'text-emerald-300' : 'text-rose-300'}>
            {skipped ? 'SKIPPED' : passed ? 'PASSED' : `FAILED (exit ${String(payload.exit_code ?? '')})`}
          </span>
          {payload.command ? <span className="ml-2 font-mono font-normal text-slate-400">{String(payload.command)}</span> : null}
        </div>
        {typeof payload.output === 'string' && payload.output.trim() && (
          <pre className="mt-2 max-h-36 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-200">
            {payload.output}
          </pre>
        )}
      </div>
    )
  }

  if (label === 'compaction') {
    return (
      <div className="rounded-lg border border-violet-500/35 bg-violet-950/20 p-3 text-xs text-violet-200">
        Step {event.step_number} · compaction: {String(payload.before_tokens)} → {String(payload.after_tokens)} tokens (
        {String(payload.turns_compacted)} turns compacted)
      </div>
    )
  }

  if (label === 'approval_req' || label === 'approval_res') {
    return (
      <div className="rounded-lg border border-amber-500/40 bg-amber-950/25 p-3 text-xs text-amber-200">
        <span className="font-semibold">Step {event.step_number} · {label}</span> —{' '}
        {label === 'approval_req'
          ? `${String(payload.tool_name)} flagged: ${String(payload.reason)}`
          : `Decision: ${String(payload.decision)}${payload.note ? ` (${String(payload.note)})` : ''}`}
      </div>
    )
  }

  if (label === 'memory_recall') {
    const memories =
      (payload.memories as Array<{
        memory_id: string
        outcome: string
        test_command?: string | null
        files_touched?: string[]
        summary: string
        signals?: string[]
      }>) ?? []
    return (
      <div className="rounded-lg border border-teal-500/40 bg-teal-950/20 p-3 text-xs text-teal-100">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold text-teal-300">
            Step 0 · memory_recall ({String(payload.count ?? memories.length)} prior notes)
          </span>
          <span className="font-mono text-slate-400">
            {String(payload.injected_chars ?? 0)} chars
          </span>
        </div>
        <div className="mt-2 space-y-1.5">
          {memories.map((m) => (
            <div key={m.memory_id} className="rounded border border-teal-500/25 bg-slate-950/80 p-2">
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-teal-200">{m.outcome}</span>
                {m.signals && m.signals.length > 0 && (
                  <span className="text-slate-400">via {m.signals.join(' + ')}</span>
                )}
                {m.test_command && <span className="text-emerald-300">{m.test_command}</span>}
              </div>
              <p className="mt-1 text-slate-200">{m.summary}</p>
            </div>
          ))}
        </div>
      </div>
    )
  }

  if (label === 'memory_saved') {
    const files = (payload.files_touched as string[]) ?? []
    return (
      <div className="rounded-lg border border-teal-500/35 bg-teal-950/15 p-3 text-xs text-teal-100">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold text-teal-300">
            Step {event.step_number} · memory_saved ({String(payload.outcome ?? 'saved')})
          </span>
          {payload.test_command ? (
            <span className="font-mono text-emerald-300">{String(payload.test_command)}</span>
          ) : null}
        </div>
        {files.length > 0 && (
          <div className="mt-1 font-mono text-[11px] text-slate-400">files: {files.join(', ')}</div>
        )}
        <p className="mt-1 text-slate-200">{String(payload.summary ?? '')}</p>
      </div>
    )
  }

  if (label === 'error') {
    return (
      <div className="rounded-lg border border-rose-500/40 bg-rose-950/25 p-3 text-xs text-rose-200">
        <span className="font-semibold">Step {event.step_number} · error:</span>{' '}
        <span className="font-mono">{String(payload.error ?? event.payload_json)}</span>
      </div>
    )
  }

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/40 px-3 py-2 text-xs text-slate-300">
      <span className="font-semibold text-slate-200">Step {event.step_number} · {label}</span>{' '}
      <span className="font-mono text-slate-400">{event.payload_json}</span>
    </div>
  )
}

export function LiveRun() {
  const { runId } = useParams()
  const { run, events, diff, error, streamState, refreshRun } = useRunStream(runId)

  const [showBudgetForm, setShowBudgetForm] = useState(false)
  const [cutSteps, setCutSteps] = useState('')
  const [cutCost, setCutCost] = useState('')
  const [cutSeconds, setCutSeconds] = useState('')
  const [approvalNotes, setApprovalNotes] = useState<Record<string, string>>({})
  const [actionError, setActionError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const visibleEvents = useMemo(
    () => events.filter((e) => e.event_type !== 'diff_update'),
    [events],
  )

  const latestStep = useMemo(
    () => events.reduce((max, e) => Math.max(max, e.step_number), 0),
    [events],
  )

  const latestTestOutput = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i -= 1) {
      const ev = events[i]
      if (ev.event_type === 'verification') {
        const p = parsePayload<{ command?: string; exit_code?: number; output?: string; passed?: boolean; skipped?: boolean }>(ev.payload_json)
        return {
          title: p.skipped ? 'Verification skipped' : `${p.command ?? 'verify'} · exit ${p.exit_code ?? 0} (${p.passed ? 'PASSED' : 'FAILED'})`,
          passed: Boolean(p.passed),
          output: String(p.output ?? ''),
        }
      }
      if (ev.event_type === 'tool_result') {
        const p = parsePayload<{ name?: string; ok?: boolean; output?: string }>(ev.payload_json)
        if (p.name === 'run_command' && typeof p.output === 'string' && /pytest|npm test|passed|failed/i.test(p.output)) {
          return {
            title: `run_command (${p.ok ? 'OK' : 'FAILED'})`,
            passed: Boolean(p.ok),
            output: p.output,
          }
        }
      }
    }
    return null
  }, [events])

  const terminal = isTerminalStatus(run?.status)

  const runAction = async (fn: () => Promise<unknown>) => {
    setActionError(null)
    setBusy(true)
    try {
      await fn()
      await refreshRun()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Action failed.')
    } finally {
      setBusy(false)
    }
  }

  const handleOpenBudget = () => {
    if (!showBudgetForm && run) {
      setCutSteps(String(run.max_steps))
      setCutCost(String(run.max_cost_usd))
      setCutSeconds(String(run.max_seconds))
    }
    setShowBudgetForm((v) => !v)
  }

  const handlePatchBudget = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!runId) return
    await runAction(() =>
      api.patchBudget(runId, {
        max_steps: cutSteps ? Number(cutSteps) : undefined,
        max_cost_usd: cutCost ? Number(cutCost) : undefined,
        max_seconds: cutSeconds ? Number(cutSeconds) : undefined,
      }),
    )
    setShowBudgetForm(false)
  }

  if (error && !run) {
    return (
      <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-4 text-sm text-rose-200">
        Error loading run: {error}
      </div>
    )
  }

  if (!run) {
    return <div className="text-sm text-slate-400">Loading run {runId}...</div>
  }

  const pendingApprovals = run.pending_approvals ?? []

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge status={run.status} />
              <span className="font-mono text-xs text-slate-400">{run.run_id}</span>
              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                {run.provider}/{run.model}
              </span>
              <span className="text-xs text-slate-400">
                stream:{' '}
                <span className={streamState === 'live' ? 'text-emerald-300' : streamState === 'reconnecting' ? 'text-amber-300' : 'text-slate-400'}>
                  {streamState}
                </span>
              </span>
            </div>
            <p className="mt-2 text-sm text-slate-200">{run.task}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5 text-right">
              <div className="text-[11px] text-slate-400">Running cost</div>
              <div className="font-mono text-sm font-semibold text-emerald-300">
                {formatCost(run.total_cost_usd, 4)} <span className="text-slate-500">/ {formatCost(run.max_cost_usd, 4)}</span>
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5 text-right">
              <div className="text-[11px] text-slate-400">Step</div>
              <div className="font-mono text-sm font-semibold text-slate-200">
                {latestStep} <span className="text-slate-500">/ {run.max_steps}</span>
              </div>
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
          {!terminal && run.status !== 'PAUSED' && (
            <button
              type="button"
              disabled={busy}
              onClick={() => runAction(() => api.pauseRun(run.run_id))}
              className="rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
            >
              Pause
            </button>
          )}
          {run.status === 'PAUSED' && (
            <button
              type="button"
              disabled={busy}
              onClick={() => runAction(() => api.resumeRun(run.run_id))}
              className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
            >
              Resume
            </button>
          )}
          {!terminal && (
            <button
              type="button"
              disabled={busy}
              onClick={() => runAction(() => api.stopRun(run.run_id))}
              className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-50"
            >
              Stop
            </button>
          )}
          {!terminal && (
            <button
              type="button"
              onClick={handleOpenBudget}
              className="rounded-lg border border-orange-500/40 bg-orange-500/10 px-3 py-1.5 text-xs font-medium text-orange-200 hover:bg-orange-500/20"
            >
              {showBudgetForm ? 'Hide Budget' : 'Cut Budget'}
            </button>
          )}
          <Link
            to={`/trace/${run.run_id}`}
            className="ml-auto rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            Inspect Trace →
          </Link>
        </div>

        {actionError && (
          <div role="alert" className="mt-3 rounded border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
            Error: {actionError}
          </div>
        )}

        {showBudgetForm && (
          <form onSubmit={handlePatchBudget} className="mt-3 flex flex-wrap items-end gap-3 rounded-lg border border-orange-500/30 bg-orange-950/15 p-3">
            <div>
              <label className="block text-[11px] text-slate-300">max_steps</label>
              <input
                type="number"
                min={1}
                max={500}
                value={cutSteps}
                onChange={(e) => setCutSteps(e.target.value)}
                className="mt-1 w-24 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-300">max_cost_usd</label>
              <input
                type="number"
                min={0.001}
                step={0.001}
                value={cutCost}
                onChange={(e) => setCutCost(e.target.value)}
                className="mt-1 w-28 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-300">max_seconds</label>
              <input
                type="number"
                min={5}
                max={7200}
                value={cutSeconds}
                onChange={(e) => setCutSeconds(e.target.value)}
                className="mt-1 w-24 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
              />
            </div>
            <button
              type="submit"
              disabled={busy}
              className="rounded bg-orange-500 px-3 py-1 text-xs font-semibold text-slate-950 hover:bg-orange-400 disabled:opacity-50"
            >
              Apply Budget
            </button>
          </form>
        )}
      </div>

      {pendingApprovals.map((ap) => (
        <div
          key={ap.approval_id}
          role="alert"
          className="rounded-xl border border-amber-500/50 bg-amber-950/30 p-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <div className="text-sm font-semibold text-amber-200">
                Approval required (step {ap.step_number}) · {ap.reason}
              </div>
              <pre className="rounded border border-amber-500/30 bg-slate-950 px-3 py-2 font-mono text-xs text-amber-100">
                {ap.tool_name}({ap.arguments_json})
              </pre>
            </div>
            <div className="flex flex-col gap-2 sm:min-w-[260px]">
              <input
                type="text"
                placeholder="Optional note for the agent"
                value={approvalNotes[ap.approval_id] ?? ''}
                onChange={(e) => setApprovalNotes((prev) => ({ ...prev, [ap.approval_id]: e.target.value }))}
                className="rounded border border-amber-500/30 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(() =>
                      api.decideApproval(ap.approval_id, 'approved', approvalNotes[ap.approval_id] ?? ''),
                    )
                  }
                  className="flex-1 rounded bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                >
                  Approve
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    runAction(() =>
                      api.decideApproval(ap.approval_id, 'rejected', approvalNotes[ap.approval_id] ?? ''),
                    )
                  }
                  className="flex-1 rounded bg-rose-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-400 disabled:opacity-50"
                >
                  Reject
                </button>
              </div>
            </div>
          </div>
        </div>
      ))}

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-200">Live Step Feed</h2>
            <span className="text-xs text-slate-400">{visibleEvents.length} events</span>
          </div>
          <div className="max-h-[680px] space-y-2.5 overflow-auto pr-1">
            {visibleEvents.length === 0 ? (
              <p className="text-sm text-slate-400">Waiting for first agent step...</p>
            ) : (
              visibleEvents.map((ev) => <EventCard key={ev.event_id} event={ev} />)
            )}
          </div>
        </section>

        <div className="space-y-4">
          <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
            <h2 className="text-sm font-semibold text-slate-200">Current Diff</h2>
            <DiffViewer diff={diff} />
          </section>

          <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-200">Latest Test Output</h2>
              {latestTestOutput && (
                <span className={`text-xs font-medium ${latestTestOutput.passed ? 'text-emerald-300' : 'text-rose-300'}`}>
                  {latestTestOutput.title}
                </span>
              )}
            </div>
            {latestTestOutput ? (
              <pre className="max-h-[260px] overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-200">
                {latestTestOutput.output || '(no output)'}
              </pre>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-800 p-4 text-sm text-slate-400">
                No test or verification output recorded yet.
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
