from __future__ import annotations
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.benchmarks import router as benchmarks_router
from app.api.runs import router as runs_router
from app.api.stream import router as stream_router
from app.persistence.db import TraceStore
from app.services.run_manager import RunManager

_REPO_ROOT = Path(__file__).resolve().parents[2]


def create_app(
    db_path: str | Path | None = None,
    workspaces_root: str | Path | None = None,
    recover_on_startup: bool = True,
) -> FastAPI:
    resolved_db = db_path or os.environ.get("HARNESS_DB_PATH") or (_REPO_ROOT / "harness.db")
    default_ws = "/workspace" if os.environ.get("HARNESS_WORKSPACE_VOLUME") else (_REPO_ROOT / "workspaces")
    resolved_ws = workspaces_root or os.environ.get("HARNESS_WORKSPACES_ROOT") or default_ws

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = TraceStore(db_path=resolved_db)
        await store.init()
        manager = RunManager(store=store, workspaces_root=resolved_ws)
        app.state.store = store
        app.state.run_manager = manager
        if recover_on_startup:
            await manager.recover_interrupted_runs()
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title="OneClarity Agent Harness API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(runs_router)
    app.include_router(stream_router)
    app.include_router(benchmarks_router)
    return app


app = create_app()
