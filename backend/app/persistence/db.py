from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import aiosqlite


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    repo_path TEXT NOT NULL,
    test_command TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    permission_mode TEXT NOT NULL DEFAULT 'interactive',
    container_id TEXT,
    status TEXT NOT NULL DEFAULT 'CREATED',
    max_steps INTEGER NOT NULL DEFAULT 30,
    max_cost_usd REAL NOT NULL DEFAULT 1.0,
    max_seconds INTEGER NOT NULL DEFAULT 600,
    total_cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_number INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT PRIMARY KEY,
    last_committed_step INTEGER NOT NULL DEFAULT 0,
    messages_json TEXT NOT NULL,
    compaction_cursor INTEGER NOT NULL DEFAULT 0,
    action_hashes_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_number INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    decision TEXT NOT NULL DEFAULT 'pending',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceStore:
    def __init__(self, db_path: str | Path = "harness.db") -> None:
        self.db_path = str(db_path)

    async def init(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            await db.commit()

    async def create_run(
        self,
        run_id: str,
        task: str,
        repo_path: str,
        provider: str,
        model: str,
        test_command: str | None = None,
        max_steps: int = 30,
        max_cost_usd: float = 1.0,
        max_seconds: int = 600,
        permission_mode: str = "interactive",
        container_id: str | None = None,
    ) -> None:
        now = utc_now()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                """
                INSERT INTO runs (
                    run_id, task, repo_path, test_command, provider, model,
                    permission_mode, container_id, status, max_steps, max_cost_usd,
                    max_seconds, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task,
                    repo_path,
                    test_command,
                    provider,
                    model,
                    permission_mode,
                    container_id,
                    max_steps,
                    max_cost_usd,
                    max_seconds,
                    now,
                    now,
                ),
            )
            await db.commit()

    async def update_status(self, run_id: str, status: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                (status, utc_now(), run_id),
            )
            await db.commit()

    async def update_run_progress(
        self,
        run_id: str,
        total_cost_usd: float,
        status: str | None = None,
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            if status is not None:
                await db.execute(
                    "UPDATE runs SET total_cost_usd = ?, status = ?, updated_at = ? WHERE run_id = ?",
                    (total_cost_usd, status, utc_now(), run_id),
                )
            else:
                await db.execute(
                    "UPDATE runs SET total_cost_usd = ?, updated_at = ? WHERE run_id = ?",
                    (total_cost_usd, utc_now(), run_id),
                )
            await db.commit()

    async def append_event(
        self,
        run_id: str,
        step_number: int,
        event_type: str,
        payload: dict[str, Any],
        input_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
    ) -> int:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            cursor = await db.execute(
                """
                INSERT INTO events (
                    run_id, step_number, event_type, payload_json,
                    input_tokens, cached_tokens, output_tokens, cost_usd, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_number,
                    event_type,
                    json.dumps(payload),
                    input_tokens,
                    cached_tokens,
                    output_tokens,
                    cost_usd,
                    latency_ms,
                    utc_now(),
                ),
            )
            await db.commit()
            return int(cursor.lastrowid)

    async def save_checkpoint(
        self,
        run_id: str,
        step_number: int,
        messages: list[dict[str, Any]],
        compaction_cursor: int = 0,
        action_hashes: list[str] | None = None,
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                """
                INSERT INTO checkpoints (
                    run_id, last_committed_step, messages_json,
                    compaction_cursor, action_hashes_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    last_committed_step = excluded.last_committed_step,
                    messages_json = excluded.messages_json,
                    compaction_cursor = excluded.compaction_cursor,
                    action_hashes_json = excluded.action_hashes_json,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    step_number,
                    json.dumps(messages),
                    compaction_cursor,
                    json.dumps(action_hashes or []),
                    utc_now(),
                ),
            )
            await db.commit()

    async def get_events(self, run_id: str) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY event_id ASC",
                (run_id,),
            ) as cursor:
                return [dict(row) for row in await cursor.fetchall()]

    async def set_container_id(self, run_id: str, container_id: str | None) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                "UPDATE runs SET container_id = ?, updated_at = ? WHERE run_id = ?",
                (container_id, utc_now(), run_id),
            )
            await db.commit()

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def get_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def create_approval(
        self,
        approval_id: str,
        run_id: str,
        step_number: int,
        tool_name: str,
        arguments: dict[str, Any],
        reason: str,
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                """
                INSERT INTO approvals (
                    approval_id, run_id, step_number, tool_name,
                    arguments_json, reason, decision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (approval_id, run_id, step_number, tool_name, json.dumps(arguments), reason, utc_now()),
            )
            await db.commit()

    async def decide_approval(self, approval_id: str, decision: str, note: str = "") -> bool:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            cur = await db.execute(
                """
                UPDATE approvals
                SET decision = ?, note = ?, decided_at = ?
                WHERE approval_id = ? AND decision = 'pending'
                """,
                (decision, note, utc_now(), approval_id),
            )
            await db.commit()
            return cur.rowcount > 0

    async def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def list_pending_approvals(self, run_id: str | None = None) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if run_id:
                query = "SELECT * FROM approvals WHERE run_id = ? AND decision = 'pending' ORDER BY created_at ASC"
                params: tuple[Any, ...] = (run_id,)
            else:
                query = "SELECT * FROM approvals WHERE decision = 'pending' ORDER BY created_at ASC"
                params = ()
            async with db.execute(query, params) as cur:
                return [dict(row) for row in await cur.fetchall()]
