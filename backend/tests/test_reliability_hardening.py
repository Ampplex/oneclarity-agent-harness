from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.core.agent_loop import AgentLoop
from app.core.budget import BudgetManager
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.base import CommandResult, SandboxBackend
from app.tools.registry import HarborRunCommandArgs, ToolRegistry
from app.verification.verifier import Verifier


class TimeoutRecordingSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.commands: list[tuple[str, int]] = []

    @property
    def container_id(self) -> str | None:
        return None

    async def start(self) -> None:
        return None

    async def stop(self, remove: bool = False) -> None:
        return None

    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        self.commands.append((command, timeout_sec))
        return CommandResult(exit_code=0, output="ok")

    async def read_file(
        self, rel_path: str, start_line: int = 1, end_line: int | None = None
    ) -> tuple[bool, str]:
        return True, "file"

    async def write_file(self, rel_path: str, content: str) -> tuple[bool, str]:
        return True, "written"

    async def edit_file(
        self, rel_path: str, old_str: str, new_str: str
    ) -> tuple[bool, str]:
        return True, "edited"

    async def search(self, query: str, glob: str = "*") -> tuple[bool, str]:
        return True, "found"

    async def git_diff(self) -> str:
        return ""


def _command_provider(command: str, timeout_sec: int = 300) -> ScriptedMockProvider:
    return ScriptedMockProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        "command",
                        "run_command",
                        {"command": command, "timeout_sec": timeout_sec},
                    )
                ],
                usage=TokenUsage(),
            ),
            ModelResponse(text="Done.", usage=TokenUsage()),
        ]
    )


@pytest.mark.asyncio
async def test_run_command_timeout_clamps_to_remaining_wall_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = TimeoutRecordingSandbox()
    monkeypatch.setattr(BudgetManager, "remaining_seconds", lambda budget: 37.9)
    loop = AgentLoop(
        provider=_command_provider("echo bounded"),
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "timeout-clamp.db"),
        model="mock-v1",
        max_seconds=60,
        permission_mode="autonomous",
        verifier=Verifier(auto_detect=False),
    )

    summary = await loop.run("Run a bounded command.")

    assert summary.status == "COMPLETED"
    assert sandbox.commands == [("echo bounded", 32)]


@pytest.mark.asyncio
async def test_run_command_is_not_started_with_less_than_ten_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = TimeoutRecordingSandbox()
    monkeypatch.setattr(BudgetManager, "remaining_seconds", lambda budget: 9.9)
    loop = AgentLoop(
        provider=_command_provider("echo too-late"),
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "low-time.db"),
        model="mock-v1",
        max_seconds=60,
        permission_mode="autonomous",
        verifier=Verifier(auto_detect=False),
    )

    summary = await loop.run("Do not start a command near the time limit.")

    assert summary.status == "STOPPED_BUDGET"
    assert not sandbox.commands


@pytest.mark.asyncio
async def test_final_allowed_step_still_executes_its_tool_call(tmp_path: Path) -> None:
    sandbox = TimeoutRecordingSandbox()
    loop = AgentLoop(
        provider=_command_provider("echo final"),
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "final-step.db"),
        model="mock-v1",
        max_steps=1,
        max_seconds=60,
        permission_mode="autonomous",
        verifier=Verifier(auto_detect=False),
    )

    summary = await loop.run("Run one command on the final step.")

    assert summary.status == "STOPPED_BUDGET"
    assert summary.tool_calls_executed == 1
    assert len(sandbox.commands) == 1
    assert sandbox.commands[0][0] == "echo final"
    assert 54 <= sandbox.commands[0][1] <= 55


@pytest.mark.asyncio
async def test_legacy_checkpoint_migrates_and_persists_elapsed_seconds(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy-checkpoint.db"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE checkpoints (run_id TEXT PRIMARY KEY, "
            "last_committed_step INTEGER NOT NULL DEFAULT 0, messages_json TEXT NOT NULL, "
            "compaction_cursor INTEGER NOT NULL DEFAULT 0, "
            "action_hashes_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO checkpoints (run_id, messages_json, updated_at) VALUES (?, ?, ?)",
            ("legacy", json.dumps([{"role": "user", "content": "task"}]), "old"),
        )

    store = TraceStore(db_path)
    await store.init()
    legacy = await store.get_checkpoint("legacy")
    assert legacy is not None
    assert legacy["elapsed_seconds"] == 0.0

    await store.create_run("elapsed", "task", "/repo", "mock", "mock-v1")
    await store.save_checkpoint(
        "elapsed",
        3,
        [{"role": "user", "content": "task"}],
        elapsed_seconds=45.0,
    )
    checkpoint = await store.get_checkpoint("elapsed")

    assert checkpoint is not None
    assert checkpoint["elapsed_seconds"] == 45.0
    budget = BudgetManager(max_seconds=100, elapsed_seconds=checkpoint["elapsed_seconds"])
    assert 44.9 <= budget.elapsed_seconds < 46
    assert 54 <= budget.remaining_seconds() <= 55
