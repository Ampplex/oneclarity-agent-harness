import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, formatCost, formatTokens } from '../api'
import type { BenchmarkResponse } from '../types'

export function Benchmark() {
  const [data, setData] = useState<BenchmarkResponse | null>(null)
  const [batchId, setBatchId] = useState<string>('')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .getBenchmarks(batchId || undefined)
      .then((res) => {
        setData(res)
        setError(null)
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load benchmark data.'))
  }, [batchId])

  if (error) {
    return (
      <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-4 text-sm text-rose-200">
        Error: {error}
      </div>
    )
  }

  if (!data) {
    return <div className="text-sm text-slate-400">Loading benchmark results...</div>
  }

  const harnessNames = data.harnesses.map((h) => h.harness_name)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Benchmark Comparison</h1>
          <p className="mt-1 text-sm text-slate-400">
            Real Terminal-Bench 2.1 runs stored in SQLite <code className="font-mono text-slate-300">benchmark_runs</code> — zero mocked rows.
          </p>
        </div>

        {data.available_batches.length > 1 && (
          <select
            value={batchId || data.batch_id || ''}
            onChange={(e) => setBatchId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
          >
            {data.available_batches.map((b) => (
              <option key={b} value={b}>
                Batch: {b}
              </option>
            ))}
          </select>
        )}
      </div>

      {data.harnesses.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center">
          <h2 className="text-base font-semibold text-slate-200">No benchmark runs imported yet</h2>
          <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
            This screen intentionally displays zero synthetic or mocked numbers. Once you run Harbor across{' '}
            <span className="font-mono text-slate-300">oneclarity-harness</span>, <span className="font-mono text-slate-300">Pi</span>,{' '}
            <span className="font-mono text-slate-300">mini-swe-agent</span>, and <span className="font-mono text-slate-300">Claude Code / Codex CLI</span>{' '}
            and import their JSON results into <code className="font-mono text-slate-300">benchmark_runs</code>, the summary table and clickable per-task trace grid will populate here automatically.
          </p>
        </div>
      ) : (
        <>
          <section className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60">
            <table className="min-w-full divide-y divide-slate-800 text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400">
                <tr>
                  <th className="px-4 py-3 font-medium">Harness</th>
                  <th className="px-4 py-3 font-medium">Model</th>
                  <th className="px-4 py-3 font-medium">Solve Rate (95% CI)</th>
                  <th className="px-4 py-3 font-medium">Cost / Attempt</th>
                  <th className="px-4 py-3 font-medium">Cost / Solved</th>
                  <th className="px-4 py-3 font-medium">Median Tokens (in / cached / out)</th>
                  <th className="px-4 py-3 font-medium">Median Steps</th>
                  <th className="px-4 py-3 font-medium">Time (med / p90)</th>
                  <th className="px-4 py-3 font-medium">Failure Causes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-200">
                {data.harnesses.map((h) => (
                  <tr key={h.harness_name} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-semibold text-slate-100">{h.harness_name}</td>
                    <td className="px-4 py-3 font-mono text-slate-400">{h.model}</td>
                    <td className="px-4 py-3 font-mono">
                      {h.n_passed}/{h.n_trials} ({(h.solve_rate * 100).toFixed(1)}%){' '}
                      <span className="text-slate-400">
                        [{(h.ci_low * 100).toFixed(1)}–{(h.ci_high * 100).toFixed(1)}%]
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono">{formatCost(h.cost_per_attempt_usd, 4)}</td>
                    <td className="px-4 py-3 font-mono text-emerald-300">
                      {formatCost(h.cost_per_solved_task_usd, 4)}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300">
                      {formatTokens(h.median_input_tokens)} / {formatTokens(h.median_cached_tokens)} /{' '}
                      {formatTokens(h.median_output_tokens)}
                    </td>
                    <td className="px-4 py-3 font-mono">{h.median_steps}</td>
                    <td className="px-4 py-3 font-mono text-slate-300">
                      {h.median_duration_sec}s / {h.p90_duration_sec}s
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-400">
                      {Object.keys(h.failure_causes).length === 0
                        ? '—'
                        : Object.entries(h.failure_causes)
                            .map(([k, v]) => `${k}: ${v}`)
                            .join(', ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60">
            <div className="border-b border-slate-800 px-4 py-3 text-sm font-semibold text-slate-200">
              Per-Task Grid ({data.tasks.length} tasks)
            </div>
            <table className="min-w-full divide-y divide-slate-800 text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Task</th>
                  {harnessNames.map((name) => (
                    <th key={name} className="px-4 py-2.5 font-medium">
                      {name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {data.tasks.map((row) => (
                  <tr key={row.task_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2.5 font-mono text-slate-200">{row.task_id}</td>
                    {harnessNames.map((name) => {
                      const cell = row.results[name]
                      if (!cell) {
                        return (
                          <td key={name} className="px-4 py-2.5 text-slate-600">
                            —
                          </td>
                        )
                      }
                      const badge = (
                        <div
                          className={`inline-flex items-center gap-2 rounded border px-2 py-1 font-mono text-[11px] ${
                            cell.passed
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                              : 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          <span className="font-semibold">{cell.passed ? 'PASS' : 'FAIL'}</span>
                          <span>{formatCost(cell.cost_usd, 4)}</span>
                        </div>
                      )
                      return (
                        <td key={name} className="px-4 py-2.5">
                          {cell.trace_run_id ? (
                            <Link to={`/trace/${cell.trace_run_id}`} className="hover:opacity-80">
                              {badge}
                            </Link>
                          ) : (
                            badge
                          )}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  )
}
