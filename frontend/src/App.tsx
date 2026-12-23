import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { Benchmark } from './pages/Benchmark'
import { LiveRun } from './pages/LiveRun'
import { NewRun } from './pages/NewRun'
import { Trace } from './pages/Trace'

function navClass({ isActive }: { isActive: boolean }) {
  return `rounded-md px-3 py-1.5 text-sm font-medium transition ${
    isActive
      ? 'bg-sky-500/15 text-sky-300'
      : 'text-slate-300 hover:bg-slate-800 hover:text-slate-100'
  }`
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-slate-950 text-slate-100">
        <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
          <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
            <NavLink to="/" className="flex items-center gap-2.5 text-sm font-semibold text-slate-100">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-sky-400" aria-hidden="true" />
              OneClarity Harness
            </NavLink>
            <nav aria-label="Primary" className="flex items-center gap-1">
              <NavLink to="/" end className={navClass}>
                New Run
              </NavLink>
              <NavLink to="/trace" className={navClass}>
                Trace
              </NavLink>
              <NavLink to="/benchmark" className={navClass}>
                Benchmark
              </NavLink>
            </nav>
          </div>
        </header>

        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
          <Routes>
            <Route path="/" element={<NewRun />} />
            <Route path="/runs/:runId" element={<LiveRun />} />
            <Route path="/trace" element={<Trace />} />
            <Route path="/trace/:runId" element={<Trace />} />
            <Route path="/benchmark" element={<Benchmark />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
