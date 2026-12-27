import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, formatCost } from '../api'
import type { AppConfig, CostEstimate, RepoMemoryRecord } from '../types'

interface FieldErrors {
  task?: string
  repo_path?: string
  model?: string
  max_steps?: string
  max_cost_usd?: string
  max_seconds?: string
}

type RepositorySource = 'path' | 'zip' | 'github'

export function NewRun() {
  const navigate = useNavigate()
  const formRef = useRef<HTMLFormElement>(null)

  const [config, setConfig] = useState<AppConfig | null>(null)
  const [task, setTask] = useState('')
  const [repoPath, setRepoPath] = useState('')
  const [repoSource, setRepoSource] = useState<RepositorySource>('path')
  const [zipFile, setZipFile] = useState<File | null>(null)
  const [githubUrl, setGithubUrl] = useState('')
  const [provider, setProvider] = useState('bedrock')
  const [model, setModel] = useState('')
  const [testCommand, setTestCommand] = useState('')
  const [maxSteps, setMaxSteps] = useState('25')
  const [maxCostUsd, setMaxCostUsd] = useState('0.50')
  const [maxSeconds, setMaxSeconds] = useState('300')
  const [permissionMode, setPermissionMode] = useState<'interactive' | 'autonomous'>('interactive')
  const [enableMemory, setEnableMemory] = useState(true)

  const [repoMemoryKey, setRepoMemoryKey] = useState<string | null>(null)
  const [repoMemories, setRepoMemories] = useState<RepoMemoryRecord[]>([])
  const [clearingMemory, setClearingMemory] = useState(false)
  const [memoryError, setMemoryError] = useState<string | null>(null)

  const [estimate, setEstimate] = useState<CostEstimate | null>(null)
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})
  const [serverError, setServerError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [importing, setImporting] = useState(false)

  useEffect(() => {
    api
      .getConfig()
      .then((cfg) => {
        setConfig(cfg)
        const initialProvider = cfg.providers.includes('bedrock') ? 'bedrock' : cfg.providers[0]
        setProvider(initialProvider)
        const suggested = cfg.suggested_models[initialProvider]
        if (suggested?.length) setModel(suggested[0])
      })
      .catch((err) => {
        setServerError(err instanceof Error ? err.message : 'Failed to load harness config.')
      })
  }, [])

  useEffect(() => {
    const stepsNum = Number(maxSteps)
    const costNum = Number(maxCostUsd)
    if (!model.trim() || !Number.isFinite(stepsNum) || stepsNum < 1 || !Number.isFinite(costNum) || costNum <= 0) {
      setEstimate(null)
      return
    }
    const timer = window.setTimeout(() => {
      api
        .estimateCost({ model: model.trim(), max_steps: Math.round(stepsNum), max_cost_usd: costNum })
        .then(setEstimate)
        .catch(() => setEstimate(null))
    }, 150)
    return () => window.clearTimeout(timer)
  }, [model, maxSteps, maxCostUsd])

  useEffect(() => {
    const trimmed = repoPath.trim()
    if (!trimmed) {
      setRepoMemoryKey(null)
      setRepoMemories([])
      setMemoryError(null)
      return
    }
    const timer = window.setTimeout(() => {
      api
        .listMemories({ repo_path: trimmed, limit: 10 })
        .then((res) => {
          setMemoryError(null)
          setRepoMemoryKey(res.repo_key)
          setRepoMemories(res.memories)
        })
        .catch((err) => {
          setRepoMemoryKey(null)
          setRepoMemories([])
          setMemoryError(err instanceof Error ? err.message : 'Failed to load repository memories.')
        })
    }, 200)
    return () => window.clearTimeout(timer)
  }, [repoPath])

  const handleClearMemories = async () => {
    if (!repoMemoryKey) return
    setClearingMemory(true)
    try {
      await api.clearRepoMemories(repoMemoryKey)
      setRepoMemories([])
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Failed to clear repository memories.')
    } finally {
      setClearingMemory(false)
    }
  }

  const handleProviderChange = (next: string) => {
    setProvider(next)
    const suggested = config?.suggested_models[next]
    if (suggested?.length) {
      setModel(suggested[0])
    }
  }

  const applyDemoRepo = () => {
    const demo = config?.demo_repos[0]
    if (!demo) return
    setRepoPath(demo.path)
    setRepoSource('path')
    setTask(demo.default_task)
    setTestCommand(demo.default_test_command)
    setFieldErrors({})
    setServerError(null)
  }

  const handleImportRepository = async () => {
    setServerError(null)
    if (repoSource === 'zip' && !zipFile) {
      setServerError('Choose a ZIP file to import.')
      return
    }
    if (repoSource === 'github' && !githubUrl.trim()) {
      setServerError('Enter a public GitHub repository URL to import.')
      return
    }

    setImporting(true)
    try {
      const imported =
        repoSource === 'zip'
          ? await api.importZip(zipFile!)
          : await api.importGitHub(githubUrl.trim())
      setRepoPath(imported.repo_path)
      setFieldErrors((current) => ({ ...current, repo_path: undefined }))
      setServerError(null)
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Failed to import repository.')
    } finally {
      setImporting(false)
    }
  }

  const validate = (): FieldErrors => {
    const errs: FieldErrors = {}
    if (!task.trim()) errs.task = 'Enter a task description explaining what the agent should solve.'
    if (!repoPath.trim()) {
      errs.repo_path =
        repoSource === 'path'
          ? 'Enter an absolute path to a local repository directory.'
          : 'Import a repository before starting the run.'
    }
    if (!model.trim()) errs.model = 'Enter a model identifier for the selected provider.'

    const steps = Number(maxSteps)
    if (!Number.isInteger(steps) || steps < 1 || steps > 500) {
      errs.max_steps = 'Enter a whole number of steps between 1 and 500.'
    }
    const cost = Number(maxCostUsd)
    if (!Number.isFinite(cost) || cost <= 0 || cost > 100) {
      errs.max_cost_usd = 'Enter a positive USD cap up to $100.'
    }
    const secs = Number(maxSeconds)
    if (!Number.isInteger(secs) || secs < 5 || secs > 7200) {
      errs.max_seconds = 'Enter a wall-clock timeout between 5 and 7200 seconds.'
    }
    return errs
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setServerError(null)
    const errs = validate()
    setFieldErrors(errs)
    const firstKey = Object.keys(errs)[0] as keyof FieldErrors | undefined
    if (firstKey) {
      const fieldName =
        firstKey === 'repo_path' && repoSource !== 'path'
          ? repoSource === 'zip'
            ? 'repo_zip'
            : 'github_url'
          : firstKey
      const target = formRef.current?.querySelector<HTMLElement>(`[name="${fieldName}"]`)
      target?.focus()
      return
    }

    setSubmitting(true)
    try {
      const res = await api.createRun({
        task: task.trim(),
        repo_path: repoPath.trim(),
        provider,
        model: model.trim(),
        test_command: testCommand.trim() || null,
        max_steps: Number(maxSteps),
        max_cost_usd: Number(maxCostUsd),
        max_seconds: Number(maxSeconds),
        permission_mode: permissionMode,
        enable_memory: enableMemory,
      })
      navigate(`/runs/${res.run_id}`)
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Failed to start run.')
    } finally {
      setSubmitting(false)
    }
  }

  const suggestedModels = config?.suggested_models[provider] ?? []

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">New Agent Run</h1>
          <p className="mt-1 text-sm text-slate-400">
            Launch an isolated Docker sandbox run against a repository with explicit cost, step, and time budgets.
          </p>
        </div>
        {config?.demo_repos?.[0] && (
          <button
            type="button"
            onClick={applyDemoRepo}
            className="rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20"
          >
            Load Demo Repo ({config.demo_repos[0].label})
          </button>
        )}
      </div>

      {serverError && (
        <div
          role="alert"
          className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200"
        >
          <strong className="font-semibold">Error:</strong> {serverError}
        </div>
      )}

      <form ref={formRef} noValidate onSubmit={handleSubmit} className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
          <div>
            <label htmlFor="task" className="block text-sm font-medium text-slate-200">
              Task
            </label>
            <p id="task-hint" className="mt-0.5 text-xs text-slate-400">
              Describe the bug or change in plain English. The original repository is copied before editing.
            </p>
            <textarea
              id="task"
              name="task"
              rows={4}
              required
              aria-invalid={Boolean(fieldErrors.task)}
              aria-describedby={fieldErrors.task ? 'task-hint task-error' : 'task-hint'}
              value={task}
              onChange={(e) => setTask(e.target.value)}
              placeholder="The CSV export drops the last row. Find the bug, fix it, and verify with pytest."
              className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
            {fieldErrors.task && (
              <p id="task-error" className="mt-1 text-xs text-rose-300">
                Error: {fieldErrors.task}
              </p>
            )}
          </div>

          <div>
            <label htmlFor="repo_source" className="block text-sm font-medium text-slate-200">
              Repository source
            </label>
            <select
              id="repo_source"
              name="repo_source"
              value={repoSource}
              onChange={(e) => {
                setRepoSource(e.target.value as RepositorySource)
                setRepoPath('')
                setFieldErrors((current) => ({ ...current, repo_path: undefined }))
                setServerError(null)
              }}
              className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              <option value="path">Repository path</option>
              <option value="zip">Upload ZIP</option>
              <option value="github">Public GitHub repository</option>
            </select>

            {repoSource === 'path' && (
              <>
                <p id="repo-hint" className="mt-1 text-xs text-slate-400">
                  Absolute path visible to the harness backend (e.g. /demo_repos/seeded_repo inside Docker Compose).
                </p>
                <input
                  id="repo_path"
                  name="repo_path"
                  type="text"
                  required
                  aria-invalid={Boolean(fieldErrors.repo_path)}
                  aria-describedby={fieldErrors.repo_path ? 'repo-hint repo-error' : 'repo-hint'}
                  value={repoPath}
                  onChange={(e) => setRepoPath(e.target.value)}
                  placeholder="/path/to/repository"
                  className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                />
              </>
            )}

            {repoSource === 'zip' && (
              <>
                <p id="repo-hint" className="mt-1 text-xs text-slate-400">
                  Upload a ZIP archive up to 50 MB. It will be extracted into the harness workspace.
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <input
                    id="repo_zip"
                    name="repo_zip"
                    type="file"
                    accept=".zip,application/zip"
                    aria-invalid={Boolean(fieldErrors.repo_path)}
                    aria-describedby={fieldErrors.repo_path ? 'repo-hint repo-error' : 'repo-hint'}
                    onChange={(e) => setZipFile(e.target.files?.[0] ?? null)}
                    className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1 file:text-slate-200"
                  />
                  <button
                    type="button"
                    onClick={handleImportRepository}
                    disabled={importing || !zipFile}
                    className="rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-2 text-sm font-medium text-sky-300 transition hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {importing ? 'Importing…' : 'Import ZIP'}
                  </button>
                </div>
              </>
            )}

            {repoSource === 'github' && (
              <>
                <p id="repo-hint" className="mt-1 text-xs text-slate-400">
                  Import a public repository from github.com over HTTPS.
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <input
                    id="github_url"
                    name="github_url"
                    type="url"
                    aria-invalid={Boolean(fieldErrors.repo_path)}
                    aria-describedby={fieldErrors.repo_path ? 'repo-hint repo-error' : 'repo-hint'}
                    value={githubUrl}
                    onChange={(e) => setGithubUrl(e.target.value)}
                    placeholder="https://github.com/owner/repository"
                    className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={handleImportRepository}
                    disabled={importing || !githubUrl.trim()}
                    className="rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-2 text-sm font-medium text-sky-300 transition hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {importing ? 'Importing…' : 'Import from GitHub'}
                  </button>
                </div>
              </>
            )}

            {repoPath && repoSource !== 'path' && (
              <p className="mt-2 break-all text-xs text-emerald-300">
                Imported repository: <span className="font-mono">{repoPath}</span>
              </p>
            )}
            {fieldErrors.repo_path && (
              <p id="repo-error" className="mt-1 text-xs text-rose-300">
                Error: {fieldErrors.repo_path}
              </p>
            )}
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="provider" className="block text-sm font-medium text-slate-200">
                Provider
              </label>
              <select
                id="provider"
                name="provider"
                value={provider}
                onChange={(e) => handleProviderChange(e.target.value)}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
              >
                {(config?.providers ?? ['bedrock', 'anthropic', 'openai', 'mock']).map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="model" className="block text-sm font-medium text-slate-200">
                Model
              </label>
              <input
                id="model"
                name="model"
                type="text"
                list="model-suggestions"
                required
                aria-invalid={Boolean(fieldErrors.model)}
                aria-describedby={fieldErrors.model ? 'model-error' : undefined}
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Model ID"
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
              <datalist id="model-suggestions">
                {suggestedModels.map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>
              {fieldErrors.model && (
                <p id="model-error" className="mt-1 text-xs text-rose-300">
                  Error: {fieldErrors.model}
                </p>
              )}
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="test_command" className="block text-sm font-medium text-slate-200">
                Verification command <span className="text-slate-500">(optional)</span>
              </label>
              <p id="test-hint" className="mt-0.5 text-xs text-slate-400">
                Leave blank to auto-detect pytest or npm test.
              </p>
              <input
                id="test_command"
                name="test_command"
                type="text"
                aria-describedby="test-hint"
                value={testCommand}
                onChange={(e) => setTestCommand(e.target.value)}
                placeholder="pytest -q"
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="permission_mode" className="block text-sm font-medium text-slate-200">
                Permission mode
              </label>
              <p id="perm-hint" className="mt-0.5 text-xs text-slate-400">
                Interactive pauses risky commands for approval.
              </p>
              <select
                id="permission_mode"
                name="permission_mode"
                aria-describedby="perm-hint"
                value={permissionMode}
                onChange={(e) => setPermissionMode(e.target.value as 'interactive' | 'autonomous')}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
              >
                <option value="interactive">interactive (ask before risky commands)</option>
                <option value="autonomous">autonomous (auto-allow with audit log)</option>
              </select>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="enable_memory" className="flex cursor-pointer items-center gap-2.5 text-sm font-medium text-slate-200">
                <input
                  id="enable_memory"
                  name="enable_memory"
                  type="checkbox"
                  checked={enableMemory}
                  onChange={(e) => setEnableMemory(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-sky-500 focus:ring-sky-500"
                />
                Cross-run repository memory
              </label>
              {repoMemoryKey && (
                <div className="flex items-center gap-2 text-xs">
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-teal-300">
                    {repoMemories.length} saved {repoMemories.length === 1 ? 'note' : 'notes'}
                  </span>
                  {repoMemories.length > 0 && (
                    <button
                      type="button"
                      disabled={clearingMemory}
                      onClick={handleClearMemories}
                      className="text-slate-400 hover:text-rose-300 disabled:opacity-50"
                    >
                      {clearingMemory ? 'Clearing...' : 'Clear'}
                    </button>
                  )}
                </div>
              )}
            </div>
            <p className="mt-1 pl-6 text-xs text-slate-400">
              Recalls up to 3 repo-scoped notes once at Step 0 via hybrid FTS5 BM25 + TF-IDF (RRF) and saves a distilled handover note on finish.
            </p>
            {memoryError && (
              <p role="alert" className="mt-2 pl-6 text-xs text-rose-300">
                Could not load repository memories: {memoryError}
              </p>
            )}
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label htmlFor="max_steps" className="block text-sm font-medium text-slate-200">
                Max steps
              </label>
              <input
                id="max_steps"
                name="max_steps"
                type="number"
                min={1}
                max={500}
                step={1}
                required
                aria-invalid={Boolean(fieldErrors.max_steps)}
                aria-describedby={fieldErrors.max_steps ? 'steps-error' : undefined}
                value={maxSteps}
                onChange={(e) => setMaxSteps(e.target.value)}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
              />
              {fieldErrors.max_steps && (
                <p id="steps-error" className="mt-1 text-xs text-rose-300">
                  Error: {fieldErrors.max_steps}
                </p>
              )}
            </div>

            <div>
              <label htmlFor="max_cost_usd" className="block text-sm font-medium text-slate-200">
                Max cost (USD)
              </label>
              <input
                id="max_cost_usd"
                name="max_cost_usd"
                type="number"
                min={0.01}
                max={100}
                step={0.01}
                required
                aria-invalid={Boolean(fieldErrors.max_cost_usd)}
                aria-describedby={fieldErrors.max_cost_usd ? 'cost-error' : undefined}
                value={maxCostUsd}
                onChange={(e) => setMaxCostUsd(e.target.value)}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
              />
              {fieldErrors.max_cost_usd && (
                <p id="cost-error" className="mt-1 text-xs text-rose-300">
                  Error: {fieldErrors.max_cost_usd}
                </p>
              )}
            </div>

            <div>
              <label htmlFor="max_seconds" className="block text-sm font-medium text-slate-200">
                Max time (sec)
              </label>
              <input
                id="max_seconds"
                name="max_seconds"
                type="number"
                min={5}
                max={7200}
                step={5}
                required
                aria-invalid={Boolean(fieldErrors.max_seconds)}
                aria-describedby={fieldErrors.max_seconds ? 'secs-error' : undefined}
                value={maxSeconds}
                onChange={(e) => setMaxSeconds(e.target.value)}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
              />
              {fieldErrors.max_seconds && (
                <p id="secs-error" className="mt-1 text-xs text-rose-300">
                  Error: {fieldErrors.max_seconds}
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center justify-end gap-3 border-t border-slate-800 pt-4">
            <button
              type="submit"
              disabled={submitting || importing}
              className="rounded-lg bg-sky-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? 'Starting Sandbox...' : 'Run Agent'}
            </button>
          </div>
        </div>

        <aside className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-sm font-semibold text-slate-100">Estimated Maximum Cost</h2>
            <p className="mt-1 text-xs text-slate-400">
              Projected from model token rates assuming ~1.5k uncached, ~6k cached, and ~400 output tokens per step.
            </p>

            <div className="mt-4 space-y-3 border-t border-slate-800 pt-4 text-sm">
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Effective max</span>
                <span className="font-mono text-lg font-semibold text-emerald-300">
                  {estimate ? formatCost(estimate.effective_max_cost_usd, 4) : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Est. cost / step</span>
                <span className="font-mono text-slate-200">
                  {estimate ? formatCost(estimate.estimated_step_cost_usd, 5) : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Projected for {maxSteps || 0} steps</span>
                <span className="font-mono text-slate-200">
                  {estimate ? formatCost(estimate.projected_steps_cost_usd, 4) : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Hard USD cap</span>
                <span className="font-mono text-slate-200">
                  {estimate ? formatCost(estimate.hard_cap_usd, 4) : '—'}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-xs leading-5 text-slate-400">
            <h3 className="font-medium text-slate-200">Safety defaults</h3>
            <ul className="mt-2 list-disc space-y-1 pl-4">
              <li>Network disabled inside the Docker sandbox.</li>
              <li>CPU, memory, PID, and per-command timeouts enforced.</li>
              <li>Verification runs before claiming completion.</li>
              <li>Every step persists to SQLite WAL so refresh never loses state.</li>
            </ul>
          </div>
        </aside>
      </form>
    </div>
  )
}
