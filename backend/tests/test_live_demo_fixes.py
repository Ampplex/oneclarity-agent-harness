from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from app.core.agent_loop import AgentLoop
from app.models.base import ModelResponse, TokenUsage
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.base import CommandResult, SandboxBackend
from app.services.run_manager import RunManager
from app.tools.registry import ToolRegistry
from app.verification.verifier import Verifier


class CommandSandbox(SandboxBackend):
    def __init__(
        self,
        python_tests: CommandResult = CommandResult(0, ""),
        npm_script: CommandResult = CommandResult(1, ""),
    ) -> None:
        self.python_tests = python_tests
        self.npm_script = npm_script
        self.commands: list[str] = []

    @property
    def container_id(self) -> str | None:
        return None

    async def start(self) -> None:
        return None

    async def stop(self, remove: bool = False) -> None:
        return None

    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        self.commands.append(command)
        if command.startswith("find "):
            return self.python_tests
        if command.startswith("command -v npm"):
            return self.npm_script
        return CommandResult(0, "")

    async def read_file(
        self, rel_path: str, start_line: int = 1, end_line: int | None = None
    ) -> tuple[bool, str]:
        return True, ""

    async def write_file(self, rel_path: str, content: str) -> tuple[bool, str]:
        return True, ""

    async def edit_file(self, rel_path: str, old_str: str, new_str: str) -> tuple[bool, str]:
        return True, ""

    async def search(self, query: str, glob: str = "*") -> tuple[bool, str]:
        return True, ""

    async def git_diff(self) -> str:
        return ""


@pytest.mark.asyncio
async def test_verifier_finds_nested_python_tests_and_uses_module_pytest() -> None:
    sandbox = CommandSandbox(python_tests=CommandResult(0, "./tests/unit/test_feature.py\n"))
    verifier = Verifier()

    assert await verifier._detect_command(sandbox) == "python3 -m pytest -q"
    assert "find . -maxdepth 4" in sandbox.commands[0]


@pytest.mark.asyncio
async def test_verifier_detects_npm_only_when_test_script_and_npm_exist() -> None:
    sandbox = CommandSandbox(npm_script=CommandResult(0, ""))
    verifier = Verifier()

    assert await verifier._detect_command(sandbox) == "npm test"
    assert "command -v npm" in sandbox.commands[1]
    assert "scripts.test" in sandbox.commands[1]

    no_script = CommandSandbox(npm_script=CommandResult(1, ""))
    assert await verifier._detect_command(no_script) is None


@pytest.mark.asyncio
async def test_skipped_verification_is_explicit_in_completion_reason(tmp_path: Path) -> None:
    sandbox = CommandSandbox()
    loop = AgentLoop(
        provider=ScriptedMockProvider([ModelResponse(text="Done.", usage=TokenUsage())]),
        tools=ToolRegistry(sandbox),
        store=TraceStore(tmp_path / "unverified.db"),
        model="mock-v1",
    )

    summary = await loop.run("Finish without a discovered test suite.")
    run = await loop.store.get_run(summary.run_id)

    assert summary.status == "COMPLETED"
    assert summary.stop_reason == "Completed (unverified: no test command detected)."
    assert run is not None
    assert run["stop_reason"] == summary.stop_reason


@pytest.mark.asyncio
async def test_runtime_failure_persists_reason_and_publishes_error(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "failure.db")
    await store.init()
    await store.create_run("failure-run", "task", "/repo", "mock", "mock-v1")
    manager = RunManager(store, tmp_path / "workspaces")
    queue = manager.bus.subscribe("failure-run")
    error = RuntimeError("provider disconnected")

    await manager._fail_run_with_error("failure-run", error)

    run = await store.get_run("failure-run")
    events = await store.get_events("failure-run")
    live_event = queue.get_nowait()
    message = "RuntimeError: provider disconnected"
    assert run is not None
    assert run["status"] == "FAILED"
    assert run["stop_reason"] == message
    assert json.loads(events[-1]["payload_json"]) == {"error": message}
    assert live_event["event_type"] == "error"
    assert json.loads(live_event["payload_json"]) == {"error": message}
    assert datetime.fromisoformat(live_event["created_at"])


@pytest.mark.asyncio
async def test_existing_runs_table_migrates_stop_reason(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy-runs.db"
    with sqlite3.connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE runs (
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
            )
            """
        )

    store = TraceStore(db_path)
    await store.init()
    await store.create_run("legacy-run", "task", "/repo", "mock", "mock-v1")
    await store.update_status("legacy-run", "FAILED", stop_reason="RuntimeError: failed")

    run = await store.get_run("legacy-run")
    assert run is not None
    assert run["stop_reason"] == "RuntimeError: failed"
