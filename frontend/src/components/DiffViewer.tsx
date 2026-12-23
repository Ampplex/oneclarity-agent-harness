export function DiffViewer({ diff }: { diff: string }) {
  if (!diff.trim()) {
    return (
      <div className="rounded-lg border border-dashed border-slate-800 p-4 text-sm text-slate-400">
        No git diff yet. Edits made inside the sandbox container will appear here live.
      </div>
    )
  }

  const lines = diff.split('\n')
  return (
    <pre className="max-h-[420px] overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs leading-5">
      {lines.map((line, idx) => {
        let cls = 'text-slate-300'
        if (line.startsWith('diff --git') || line.startsWith('index ') || line.startsWith('---') || line.startsWith('+++')) {
          cls = 'font-semibold text-slate-200'
        } else if (line.startsWith('@@')) {
          cls = 'text-sky-300 bg-sky-950/40'
        } else if (line.startsWith('+')) {
          cls = 'text-emerald-300 bg-emerald-950/35'
        } else if (line.startsWith('-')) {
          cls = 'text-rose-300 bg-rose-950/35'
        }
        return (
          <div key={idx} className={`whitespace-pre px-1 ${cls}`}>
            {line || ' '}
          </div>
        )
      })}
    </pre>
  )
}
