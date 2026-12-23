import { useCallback, useEffect, useRef, useState } from 'react'
import { api, isTerminalStatus, parsePayload } from '../api'
import type { RunRecord, TraceEvent } from '../types'

export type StreamState = 'connecting' | 'live' | 'reconnecting' | 'closed'

export function useRunStream(runId: string | undefined) {
  const [run, setRun] = useState<RunRecord | null>(null)
  const [events, setEvents] = useState<TraceEvent[]>([])
  const [diff, setDiff] = useState<string>('')
  const [error, setError] = useState<string | null>(null)
  const [streamState, setStreamState] = useState<StreamState>('connecting')

  const lastEventIdRef = useRef<number>(0)
  const runStatusRef = useRef<string | undefined>(undefined)

  useEffect(() => {
    runStatusRef.current = run?.status
  }, [run?.status])

  const refreshRun = useCallback(async () => {
    if (!runId) return
    try {
      const data = await api.getRun(runId)
      setRun(data)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load run.')
    }
  }, [runId])

  const refreshDiff = useCallback(async () => {
    if (!runId) return
    try {
      const data = await api.getDiff(runId)
      setDiff(data.diff)
    } catch {
      // ignore transient diff errors during container transitions
    }
  }, [runId])

  useEffect(() => {
    if (!runId) return
    let cancelled = false
    let ws: WebSocket | null = null
    let reconnectTimer: number | null = null
    lastEventIdRef.current = 0
    setEvents([])
    setDiff('')
    setError(null)
    setStreamState('connecting')

    const appendEvent = (ev: TraceEvent) => {
      if (!ev || typeof ev.event_id !== 'number') return
      if (ev.event_id > lastEventIdRef.current) {
        lastEventIdRef.current = ev.event_id
      }
      setEvents((prev) => {
        if (prev.some((p) => p.event_id === ev.event_id)) return prev
        return [...prev, ev]
      })

      if (ev.event_type === 'diff_update') {
        const p = parsePayload<{ diff?: string }>(ev.payload_json)
        if (typeof p.diff === 'string') {
          setDiff(p.diff)
        }
      } else if (ev.event_type === 'tool_result') {
        const p = parsePayload<{ name?: string; ok?: boolean }>(ev.payload_json)
        if (p.ok && (p.name === 'edit_file' || p.name === 'write_file' || p.name === 'run_command')) {
          void refreshDiff()
        }
      }

      if (
        ev.event_type === 'model_call' ||
        ev.event_type === 'approval_req' ||
        ev.event_type === 'approval_res' ||
        ev.event_type === 'status_change' ||
        ev.event_type === 'verification' ||
        ev.event_type === 'error'
      ) {
        void refreshRun()
      }
    }

    const connectWs = () => {
      if (cancelled) return
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const url = `${proto}//${window.location.host}/api/runs/${encodeURIComponent(runId)}/ws?after_event_id=${lastEventIdRef.current}`
      ws = new WebSocket(url)

      ws.onopen = () => {
        if (!cancelled) setStreamState('live')
      }

      ws.onmessage = (msg) => {
        if (cancelled) return
        try {
          const data = JSON.parse(msg.data) as TraceEvent | { event_type: 'heartbeat' }
          if (data.event_type === 'heartbeat') return
          appendEvent(data as TraceEvent)
        } catch {
          // ignore malformed frame
        }
      }

      ws.onclose = () => {
        if (cancelled) return
        if (isTerminalStatus(runStatusRef.current)) {
          setStreamState('closed')
          return
        }
        setStreamState('reconnecting')
        reconnectTimer = window.setTimeout(() => {
          void refreshRun()
          connectWs()
        }, 1500)
      }

      ws.onerror = () => {
        ws?.close()
      }
    }

    const bootstrap = async () => {
      try {
        const [runData, initialEvents, diffData] = await Promise.all([
          api.getRun(runId),
          api.getEvents(runId, 0),
          api.getDiff(runId).catch(() => ({ run_id: runId, diff: '' })),
        ])
        if (cancelled) return
        setRun(runData)
        setDiff(diffData.diff)
        setEvents(initialEvents)
        if (initialEvents.length > 0) {
          lastEventIdRef.current = initialEvents[initialEvents.length - 1].event_id
        }
        connectWs()
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load run.')
          setStreamState('reconnecting')
          reconnectTimer = window.setTimeout(bootstrap, 1500)
        }
      }
    }

    void bootstrap()

    return () => {
      cancelled = true
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer)
      ws?.close()
    }
  }, [runId, refreshDiff, refreshRun])

  return { run, events, diff, error, streamState, refreshRun, refreshDiff }
}
