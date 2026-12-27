from __future__ import annotations
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import aiosqlite

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    repo_path TEXT NOT NULL,
    repo_key TEXT,
    enable_memory INTEGER NOT NULL DEFAULT 0,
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
    stop_reason TEXT,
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
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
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

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    harness_name TEXT NOT NULL,
    model TEXT NOT NULL,
    task_id TEXT NOT NULL,
    trial_num INTEGER NOT NULL DEFAULT 1,
    passed INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    steps INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    failure_cause TEXT NOT NULL DEFAULT 'none',
    trace_run_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repo_memories (
    memory_id TEXT PRIMARY KEY,
    repo_key TEXT NOT NULL,
    run_id TEXT NOT NULL,
    task TEXT NOT NULL,
    outcome TEXT NOT NULL,
    test_command TEXT,
    files_touched_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_repo_memories_repo_key
    ON repo_memories(repo_key, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS repo_memories_fts USING fts5(
    memory_id UNINDEXED,
    repo_key UNINDEXED,
    task,
    summary,
    files_touched
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hydrate_memory_row(row: aiosqlite.Row) -> dict[str, Any]:
    item = dict(row)
    try:
        item["files_touched"] = json.loads(item.get("files_touched_json") or "[]")
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Could not decode files_touched for repository memory %s: %s", item.get("memory_id"), exc)
        item["files_touched"] = []
    return item


class TraceStore:
    def __init__(self, db_path: str | Path = "harness.db") -> None:
        self.db_path = str(db_path)

    async def init(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            async with db.execute("PRAGMA table_info(checkpoints)") as cursor:
                columns = {row[1] for row in await cursor.fetchall()}
            if "elapsed_seconds" not in columns:
                await db.execute(
                    "ALTER TABLE checkpoints ADD COLUMN elapsed_seconds REAL NOT NULL DEFAULT 0.0"
                )
            async with db.execute("PRAGMA table_info(runs)") as cursor:
                run_columns = {row[1] for row in await cursor.fetchall()}
            if "stop_reason" not in run_columns:
                await db.execute("ALTER TABLE runs ADD COLUMN stop_reason TEXT")
            if "repo_key" not in run_columns:
                await db.execute("ALTER TABLE runs ADD COLUMN repo_key TEXT")
            if "enable_memory" not in run_columns:
                await db.execute(
                    "ALTER TABLE runs ADD COLUMN enable_memory INTEGER NOT NULL DEFAULT 0"
                )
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
        repo_key: str | None = None,
        enable_memory: bool = False,
    ) -> None:
        now = utc_now()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                """
                INSERT INTO runs (
                    run_id, task, repo_path, repo_key, enable_memory, test_command, provider, model,
                    permission_mode, container_id, status, max_steps, max_cost_usd,
                    max_seconds, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task,
                    repo_path,
                    repo_key,
                    1 if enable_memory else 0,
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

    async def update_status(
        self, run_id: str, status: str, stop_reason: str | None = None
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            if stop_reason is None:
                await db.execute(
                    "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                    (status, utc_now(), run_id),
                )
            else:
                await db.execute(
                    "UPDATE runs SET status = ?, stop_reason = ?, updated_at = ? WHERE run_id = ?",
                    (status, stop_reason, utc_now(), run_id),
                )
            await db.commit()

    async def update_run_progress(
        self,
        run_id: str,
        total_cost_usd: float,
        status: str | None = None,
        stop_reason: str | None = None,
    ) -> None:
        fields = ["total_cost_usd = ?"]
        values: list[Any] = [total_cost_usd]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if stop_reason is not None:
            fields.append("stop_reason = ?")
            values.append(stop_reason)
        fields.append("updated_at = ?")
        values.extend([utc_now(), run_id])

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", values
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
        elapsed_seconds: float = 0.0,
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(
                """
                INSERT INTO checkpoints (
                    run_id, last_committed_step, messages_json,
                    compaction_cursor, action_hashes_json, elapsed_seconds, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    last_committed_step = excluded.last_committed_step,
                    messages_json = excluded.messages_json,
                    compaction_cursor = excluded.compaction_cursor,
                    action_hashes_json = excluded.action_hashes_json,
                    elapsed_seconds = excluded.elapsed_seconds,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    step_number,
                    json.dumps(messages),
                    compaction_cursor,
                    json.dumps(action_hashes or []),
                    max(0.0, float(elapsed_seconds)),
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

    async def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def list_recoverable_runs(self) -> list[dict[str, Any]]:
        """Runs interrupted mid-flight by a crash or SIGKILL."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM runs WHERE status IN ('RUNNING', 'WAITING_APPROVAL', 'PAUSED') ORDER BY created_at ASC"
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def get_events_after(self, run_id: str, after_event_id: int = 0) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM events WHERE run_id = ? AND event_id > ? ORDER BY event_id ASC",
                (run_id, after_event_id),
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def update_budget(
        self,
        run_id: str,
        max_steps: int | None = None,
        max_cost_usd: float | None = None,
        max_seconds: int | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        values: list[Any] = []
        if max_steps is not None:
            fields.append("max_steps = ?")
            values.append(int(max_steps))
        if max_cost_usd is not None:
            fields.append("max_cost_usd = ?")
            values.append(float(max_cost_usd))
        if max_seconds is not None:
            fields.append("max_seconds = ?")
            values.append(int(max_seconds))
        if not fields:
            return await self.get_run(run_id)

        fields.append("updated_at = ?")
        values.extend([utc_now(), run_id])
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", values)
            await db.commit()
        return await self.get_run(run_id)

    async def list_benchmark_runs(self, batch_id: str | None = None) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if batch_id:
                q = "SELECT * FROM benchmark_runs WHERE batch_id = ? ORDER BY task_id, harness_name, trial_num"
                params: tuple[Any, ...] = (batch_id,)
            else:
                q = "SELECT * FROM benchmark_runs ORDER BY created_at DESC, task_id, harness_name"
                params = ()
            async with db.execute(q, params) as cur:
                return [dict(r) for r in await cur.fetchall()]

    # ---- Cross-run repository memory ----

    async def save_memory(
        self,
        *,
        memory_id: str,
        repo_key: str,
        run_id: str,
        task: str,
        outcome: str,
        test_command: str | None,
        files_touched: list[str],
        summary: str,
    ) -> dict[str, Any]:
        now = utc_now()
        files_json = json.dumps(files_touched)
        files_text = " ".join(files_touched)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO repo_memories (
                    memory_id, repo_key, run_id, task, outcome,
                    test_command, files_touched_json, summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    repo_key,
                    run_id,
                    task,
                    outcome,
                    test_command,
                    files_json,
                    summary,
                    now,
                ),
            )
            await db.execute(
                """
                INSERT INTO repo_memories_fts (memory_id, repo_key, task, summary, files_touched)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, repo_key, task, summary, files_text),
            )
            await db.commit()
        return {
            "memory_id": memory_id,
            "repo_key": repo_key,
            "run_id": run_id,
            "task": task,
            "outcome": outcome,
            "test_command": test_command,
            "files_touched": files_touched,
            "summary": summary,
            "created_at": now,
        }

    async def list_memories(
        self,
        repo_key: str | None = None,
        exclude_run_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if repo_key is not None:
            clauses.append("repo_key = ?")
            params.append(repo_key)
        if exclude_run_id is not None:
            clauses.append("run_id != ?")
            params.append(exclude_run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                f"SELECT * FROM repo_memories {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ) as cur:
                return [_hydrate_memory_row(r) for r in await cur.fetchall()]

    async def search_memories_bm25(
        self,
        *,
        repo_key: str,
        fts_query: str,
        exclude_run_id: str | None = None,
        limit: int = 25,
    ) -> list[str]:
        if not fts_query.strip():
            return []
        params: list[Any] = [fts_query, repo_key]
        extra = ""
        if exclude_run_id is not None:
            extra = "AND m.run_id != ?"
            params.append(exclude_run_id)
        params.append(max(1, min(int(limit), 100)))
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                f"""
                SELECT m.memory_id
                FROM repo_memories_fts f
                JOIN repo_memories m ON m.memory_id = f.memory_id
                WHERE repo_memories_fts MATCH ?
                  AND m.repo_key = ?
                  {extra}
                ORDER BY bm25(repo_memories_fts) ASC
                LIMIT ?
                """,
                params,
            ) as cur:
                return [str(row[0]) for row in await cur.fetchall()]

    async def delete_memory(self, memory_id: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("DELETE FROM repo_memories WHERE memory_id = ?", (memory_id,))
            await db.execute("DELETE FROM repo_memories_fts WHERE memory_id = ?", (memory_id,))
            await db.commit()
            return cur.rowcount > 0

    async def clear_repo_memories(self, repo_key: str) -> int:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("DELETE FROM repo_memories WHERE repo_key = ?", (repo_key,))
            await db.execute("DELETE FROM repo_memories_fts WHERE repo_key = ?", (repo_key,))
            await db.commit()
            return int(cur.rowcount)
