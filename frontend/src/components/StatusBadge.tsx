const STYLES: Record<string, string> = {
  RUNNING: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  WAITING_APPROVAL: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  PAUSED: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  COMPLETED: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  STOPPED_BUDGET: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  STOPPED_LOOP: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  STOPPED_USER: 'bg-slate-500/20 text-slate-300 border-slate-500/30',
  STOP_REQUESTED: 'bg-slate-500/20 text-slate-300 border-slate-500/30',
  FAILED: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
}

const DOT_STYLES: Record<string, string> = {
  RUNNING: 'bg-sky-400 animate-pulse',
  WAITING_APPROVAL: 'bg-amber-400 animate-pulse',
  PAUSED: 'bg-violet-400',
  COMPLETED: 'bg-emerald-400',
  STOPPED_BUDGET: 'bg-orange-400',
  STOPPED_LOOP: 'bg-orange-400',
  STOPPED_USER: 'bg-slate-400',
  STOP_REQUESTED: 'bg-slate-400',
  FAILED: 'bg-rose-400',
}

export function StatusBadge({ status }: { status: string }) {
  const cls = STYLES[status] ?? 'bg-slate-800 text-slate-200 border-slate-700'
  const dot = DOT_STYLES[status] ?? 'bg-slate-400'
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cls}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} aria-hidden="true" />
      {status}
    </span>
  )
}
