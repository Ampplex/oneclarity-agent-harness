from __future__ import annotations
import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/api/runs/{run_id}/ws")
async def stream_run_events(websocket: WebSocket, run_id: str, after_event_id: int = 0) -> None:
    await websocket.accept()
    manager = websocket.app.state.run_manager
    store = manager.store
    queue = manager.bus.subscribe(run_id)
    last_sent = after_event_id
    try:
        # 1. Catch up any missed events straight from SQLite
        missed = await store.get_events_after(run_id, after_event_id=last_sent)
        for ev in missed:
            await websocket.send_json(ev)
            last_sent = max(last_sent, int(ev["event_id"]))

        # 2. Stream live events as they happen (<100ms latency)
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                if int(ev["event_id"]) > last_sent:
                    await websocket.send_json(ev)
                    last_sent = int(ev["event_id"])
            except asyncio.TimeoutError:
                await websocket.send_json({"event_type": "heartbeat"})
    except WebSocketDisconnect:
        pass
    finally:
        manager.bus.unsubscribe(run_id, queue)
