from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.context.manager import ContextManager
from app.core.agent_loop import AgentLoop
from app.core.budget import BudgetManager, StopDecision
from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall
from app.models.bedrock_provider import BedrockProvider
from app.persistence.db import TraceStore
from app.sandbox.base import CommandResult, SandboxBackend
from app.tools.registry import HarborRunCommandArgs, ToolRegistry
from app.verification.verifier import Verifier


class FakeSandbox(SandboxBackend):
    def __init__(self) -> None:
        self.command_timeouts: list[int] = []

    @property
    def container_id(self) -> str | None:
        return None

    async def start(self) -> None:
        return None

    async def stop(self, remove: bool = False) -> None:
        return None

    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        self.command_timeouts.append(timeout_sec)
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
        return True, "x" * 1_300

    async def git_diff(self) -> str:
        return ""


class RecordingProvider(BaseModelProvider):
    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = responses
        self.messages_seen: list[list[dict[str, Any]]] = []

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        self.messages_seen.append(json.loads(json.dumps(messages)))
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_context_output_cap_and_cache_safe_masking() -> None:
    manager = ContextManager()
    clipped, was_clipped = manager.truncate_tool_output("x" * 8_100)
    assert was_clipped
    assert clipped.startswith("x" * 3_600)
    assert clipped.endswith("x" * 2_400)

    messages = [{"role": "user", "content": "task"}]
    for index in range(7):
        tool_call_id = f"call-{index}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "name": "search",
                            "arguments": {"query": str(index)},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": "search",
                    "content": str(index) * (1_200 if index == 0 else 1_300),
                },
            ]
        )

    masked, count = manager.mask_stale_tool_outputs(messages)
    assert count == 1
    assert masked[2]["content"] == "0" * 1_200
    assert "Earlier search output omitted (1300 chars; query='1')" in masked[4]["content"]
    assert masked[-1]["content"] == messages[-1]["content"]
    assert messages[2]["content"] == "0" * 1_200


@pytest.mark.asyncio
async def test_agent_loop_masks_only_send_copy_and_logs_mask_count(tmp_path: Path) -> None:
    responses = [
        ModelResponse(
            tool_calls=[ToolCall(f"call-{i}", "search", {"query": str(i)})],
            usage=TokenUsage(),
        )
        for i in range(7)
    ]
    responses.append(ModelResponse(text="Done.", usage=TokenUsage()))
    provider = RecordingProvider(responses)
    store = TraceStore(tmp_path / "trace.db")
    class MaskAwareContextManager(ContextManager):
        def __init__(self) -> None:
            super().__init__(
                max_context_tokens=50,
                trigger_ratio=0.75,
                keep_recent_groups=5,
            )
            self.compact_attempts = 0

        def estimate_tokens(
            self,
            messages: list[dict[str, Any]],
            system_prompt: str = "",
            tools: list[dict[str, Any]] | None = None,
        ) -> int:
            tool_messages = [message for message in messages if message.get("role") == "tool"]
            if not tool_messages:
                return 1
            return 1 if any(
                str(message.get("content", "")).startswith("[Earlier")
                for message in tool_messages
            ) else 100

        def maybe_compact(self, *args: Any, **kwargs: Any):
            self.compact_attempts += 1
            return args[0], None

    context_manager = MaskAwareContextManager()
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(FakeSandbox()),
        store=store,
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        max_steps=10,
        max_seconds=60,
        context_manager=context_manager,
        warn_at_budget_ratio=0.99,
        verifier=Verifier(test_command="true", auto_detect=False),
    )

    summary = await loop.run("Search the repository.")
    assert summary.status == "COMPLETED"
    events = await store.get_events(summary.run_id)
    model_calls = [event for event in events if event["event_type"] == "model_call"]
    latest_call = json.loads(model_calls[-1]["payload_json"])
    assert latest_call["masked_tool_outputs"] > 0
    assert "Earlier search output omitted" in json.dumps(provider.messages_seen[-1])
    assert context_manager.compact_attempts < len(provider.messages_seen)

    raw_tool_result = next(
        event
        for event in events
        if event["event_type"] == "tool_result"
        and json.loads(event["payload_json"])["tool_call_id"] == "call-0"
    )
    assert json.loads(raw_tool_result["payload_json"])["output"] == "x" * 1_300
    checkpoint = await store.get_checkpoint(summary.run_id)
    assert "x" * 1_300 in checkpoint["messages_json"]


def test_stale_output_stub_keeps_exit_status_and_command_details() -> None:
    manager = ContextManager()
    messages = [
        {"role": "user", "content": "Run the check."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "run-1",
                    "name": "run_command",
                    "arguments": {"command": "python -m pytest"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "run-1",
            "name": "run_command",
            "content": "[exit=0 timed_out=False]\n" + "x" * 1_300,
        },
    ]

    masked, count = manager.mask_stale_tool_outputs(messages, keep_recent_groups=0)

    assert count == 1
    assert "[exit=0 timed_out=False]" in masked[-1]["content"]
    assert "command='python -m pytest'" in masked[-1]["content"]


@pytest.mark.asyncio
async def test_skipped_verification_nudges_once_and_persists_counter(tmp_path: Path) -> None:
    provider = RecordingProvider(
        [ModelResponse(text="Done.", usage=TokenUsage()) for _ in range(2)]
    )
    store = TraceStore(tmp_path / "nudge.db")
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(FakeSandbox()),
        store=store,
        model="mock-v1",
        max_steps=5,
        max_seconds=60,
        warn_at_budget_ratio=0.99,
        max_self_check_nudges=1,
        verifier=Verifier(auto_detect=False),
    )

    summary = await loop.run("Complete the task.")
    events = await store.get_events(summary.run_id)
    nudges = [event for event in events if event["event_type"] == "self_check_nudge"]
    assert summary.status == "COMPLETED"
    assert len(provider.messages_seen) == 2
    assert "No automated test suite was detected" in json.dumps(provider.messages_seen[1])
    assert len(nudges) == 1
    checkpoint = await store.get_checkpoint(summary.run_id)
    assert checkpoint["self_check_nudges_used"] == 1


@pytest.mark.asyncio
async def test_skipped_verification_does_not_nudge_without_step_headroom(tmp_path: Path) -> None:
    provider = RecordingProvider([ModelResponse(text="Done.", usage=TokenUsage())])
    store = TraceStore(tmp_path / "nudge-budget.db")
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(FakeSandbox()),
        store=store,
        model="mock-v1",
        max_steps=1,
        max_seconds=60,
        max_self_check_nudges=1,
        verifier=Verifier(auto_detect=False),
    )

    summary = await loop.run("Complete the task.")
    events = await store.get_events(summary.run_id)

    assert summary.status == "COMPLETED"
    assert not [event for event in events if event["event_type"] == "self_check_nudge"]


@pytest.mark.asyncio
async def test_small_budgets_do_not_emit_late_budget_warning(tmp_path: Path) -> None:
    provider = RecordingProvider([ModelResponse(text="Done.", usage=TokenUsage())])
    store = TraceStore(tmp_path / "small-budget.db")
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(FakeSandbox()),
        store=store,
        model="mock-v1",
        max_steps=5,
        max_seconds=30,
        warn_at_budget_ratio=0.5,
        verifier=Verifier(test_command="true", auto_detect=False),
    )

    summary = await loop.run("Complete the task.")
    events = await store.get_events(summary.run_id)

    assert summary.status == "COMPLETED"
    assert not [event for event in events if event["event_type"] == "budget_warning"]


@pytest.mark.asyncio
async def test_checkpoint_migrates_and_restores_elapsed_runtime(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE checkpoints (run_id TEXT PRIMARY KEY, last_committed_step INTEGER NOT NULL, "
            "messages_json TEXT NOT NULL, compaction_cursor INTEGER NOT NULL DEFAULT 0, "
            "action_hashes_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL)"
        )

    store = TraceStore(db_path)
    await store.init()
    await store.create_run("resume", "task", "/repo", "mock", "model")
    await store.save_checkpoint(
        "resume",
        3,
        [{"role": "user", "content": "task"}],
        elapsed_seconds=75.0,
        self_check_nudges_used=1,
        budget_warning_sent=True,
    )
    checkpoint = await store.get_checkpoint("resume")
    assert checkpoint["elapsed_seconds"] == 75.0
    assert checkpoint["self_check_nudges_used"] == 1
    assert checkpoint["budget_warning_sent"] == 1

    budget = BudgetManager(max_seconds=100, elapsed_seconds=75.0)
    assert 24.9 <= budget.remaining_seconds() <= 25.0


@pytest.mark.asyncio
async def test_tool_registry_clamps_command_timeout() -> None:
    sandbox = FakeSandbox()
    registry = ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs)
    result = await registry.execute(
        "run_command",
        {"command": "sleep 20", "timeout_sec": 120},
        max_timeout_sec=17,
    )
    assert result.ok
    result = await registry.execute(
        "run_command",
        {"command": "sleep 20", "timeout_sec": 120},
        max_timeout_sec=0,
    )
    assert result.ok
    assert sandbox.command_timeouts == [17, 1]


@pytest.mark.asyncio
async def test_agent_loop_clamps_command_to_remaining_budget(tmp_path: Path) -> None:
    sandbox = FakeSandbox()
    provider = RecordingProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        "long-command",
                        "run_command",
                        {"command": "sleep 20", "timeout_sec": 300},
                    )
                ],
                usage=TokenUsage(),
            ),
            ModelResponse(text="Done.", usage=TokenUsage()),
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "timeout.db"),
        model="mock-v1",
        max_steps=5,
        max_seconds=60,
        warn_at_budget_ratio=0.99,
        permission_mode="autonomous",
        verifier=Verifier(test_command="true", auto_detect=False),
    )

    summary = await loop.run("Run a command.")
    assert summary.status == "COMPLETED"
    assert 5 <= sandbox.command_timeouts[0] <= 55


@pytest.mark.asyncio
async def test_agent_loop_does_not_start_command_with_less_than_ten_seconds(
    tmp_path: Path,
) -> None:
    sandbox = FakeSandbox()
    provider = RecordingProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        "short-budget-command",
                        "run_command",
                        {"command": "sleep 20", "timeout_sec": 300},
                    )
                ],
                usage=TokenUsage(),
            )
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "short-timeout.db"),
        model="mock-v1",
        max_steps=5,
        max_seconds=5,
        permission_mode="autonomous",
    )

    summary = await loop.run("Run a command.")

    assert summary.status == "STOPPED_BUDGET"
    assert sandbox.command_timeouts == []


@pytest.mark.asyncio
async def test_agent_loop_checks_budget_between_tools_in_one_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = FakeSandbox()
    provider = RecordingProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall("first", "run_command", {"command": "echo first"}),
                    ToolCall("second", "run_command", {"command": "echo second"}),
                ],
                usage=TokenUsage(),
            )
        ]
    )
    original_check_time_limit = BudgetManager.check_time_limit
    tool_time_check_count = 0

    def stop_before_second_tool(budget: BudgetManager) -> StopDecision:
        nonlocal tool_time_check_count
        if budget.steps_taken > 0:
            tool_time_check_count += 1
        if tool_time_check_count == 2:
            return StopDecision(True, "STOPPED_BUDGET", "Test budget exhausted.")
        return original_check_time_limit(budget)

    monkeypatch.setattr(BudgetManager, "check_time_limit", stop_before_second_tool)
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "multi-tool-budget.db"),
        model="mock-v1",
        max_steps=5,
        max_seconds=60,
        permission_mode="autonomous",
    )

    summary = await loop.run("Run both commands.")

    assert summary.status == "STOPPED_BUDGET"
    assert len(sandbox.command_timeouts) == 1


@pytest.mark.asyncio
async def test_agent_loop_executes_tools_on_final_allowed_step(tmp_path: Path) -> None:
    sandbox = FakeSandbox()
    provider = RecordingProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall("last-step-cmd", "run_command", {"command": "echo final"})
                ],
                usage=TokenUsage(),
            )
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tools=ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs),
        store=TraceStore(tmp_path / "final-step.db"),
        model="mock-v1",
        max_steps=1,
        max_seconds=60,
        permission_mode="autonomous",
    )

    summary = await loop.run("Run one command on the final step.")

    assert summary.status == "STOPPED_BUDGET"
    assert summary.tool_calls_executed == 1
    assert len(sandbox.command_timeouts) == 1


def test_prompt_caching_capabilities() -> None:
    bedrock = BedrockProvider(enable_prompt_cache=True)
    assert not bedrock.supports_prompt_caching("qwen.qwen3-coder-480b-a35b-v1:0")
    assert bedrock.supports_prompt_caching("anthropic.claude-haiku-4-5-20251001-v1:0")
