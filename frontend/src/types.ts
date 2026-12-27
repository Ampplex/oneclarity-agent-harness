export interface PricingRate {
  input_per_m: number
  cached_input_per_m: number
  output_per_m: number
}

export interface DemoRepo {
  label: string
  path: string
  default_task: string
  default_test_command: string
}

export interface AppConfig {
  providers: string[]
  suggested_models: Record<string, string[]>
  pricing: Record<string, PricingRate>
  default_pricing: PricingRate
  demo_repos: DemoRepo[]
  default_region: string
}

export interface CostEstimate {
  estimated_step_cost_usd: number
  projected_steps_cost_usd: number
  effective_max_cost_usd: number
  hard_cap_usd: number
}

export interface PendingApproval {
  approval_id: string
  run_id: string
  step_number: number
  tool_name: string
  arguments_json: string
  reason: string
  decision: string
  note: string
  created_at: string
  decided_at: string | null
}

export interface RunRecord {
  run_id: string
  task: string
  repo_path: string
  repo_key?: string | null
  enable_memory?: number | boolean
  test_command: string | null
  provider: string
  model: string
  permission_mode: string
  container_id: string | null
  status: string
  max_steps: number
  max_cost_usd: number
  max_seconds: number
  total_cost_usd: number
  stop_reason?: string | null
  created_at: string
  updated_at: string
  pending_approvals?: PendingApproval[]
}

export interface RepoMemoryRecord {
  memory_id: string
  repo_key: string
  run_id: string
  task: string
  outcome: 'verified_fix' | 'unverified_completion' | 'failed_attempt' | string
  test_command: string | null
  files_touched: string[]
  summary: string
  created_at: string
}

export interface MemoryListResponse {
  repo_key: string | null
  memories: RepoMemoryRecord[]
}

export interface TraceEvent {
  event_id: number
  run_id: string
  step_number: number
  event_type: string
  payload_json: string
  input_tokens: number
  cached_tokens: number
  output_tokens: number
  cost_usd: number
  latency_ms: number
  created_at: string
}

export interface HarnessSummary {
  harness_name: string
  model: string
  n_trials: number
  n_passed: number
  solve_rate: number
  ci_low: number
  ci_high: number
  cost_per_attempt_usd: number
  cost_per_solved_task_usd: number | null
  median_input_tokens: number
  median_cached_tokens: number
  median_output_tokens: number
  median_steps: number
  median_duration_sec: number
  p90_duration_sec: number
  failure_causes: Record<string, number>
}

export interface BenchmarkTaskCell {
  passed: boolean
  cost_usd: number
  steps: number
  duration_sec: number
  failure_cause: string
  trace_run_id: string | null
  trial_num: number
}

export interface BenchmarkTaskRow {
  task_id: string
  results: Record<string, BenchmarkTaskCell>
}

export interface BenchmarkResponse {
  batch_id: string | null
  available_batches: string[]
  harnesses: HarnessSummary[]
  tasks: BenchmarkTaskRow[]
  total_rows: number
}
