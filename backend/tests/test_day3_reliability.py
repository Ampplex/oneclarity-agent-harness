import shutil
from pathlib import Path
from typing import Any
import pytest

from app.context.manager import ContextManager
from app.core.agent_loop import AgentLoop
from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


class WindowEnforcingMockProvider(BaseModelProvider):
    """Fails loudly if any prompt exceeds max_window_tokens or has orphaned tool messages."""

    def __init__(self, script: list[ModelResponse], max_window_tokens: int) -> None:
        self._script = script
        self._idx = 0
        self.max_window_tokens = max_window_tokens
        self.observed_token_counts: list[int] = []

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        # Assert valid tool_call <-> tool_result pairing after any compaction
        pending_ids: set[str] = set()
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                assert not pending_ids, f"Unresolved tool_calls before new assistant turn: {pending_ids}"
                pending_ids = {tc["id"] for tc in msg["tool_calls"]}
            elif role == "tool":
                tid = msg.get("tool_call_id")
                assert tid in pending_ids, f"Orphaned tool message detected: {tid}"
                pending_ids.remove(tid)
            else:
                assert not pending_ids, f"Non-tool message appeared while awaiting tool results: {pending_ids}"
        assert not pending_ids, f"Trailing unresolved tool_calls: {pending_ids}"

        est = ContextManager.estimate_tokens(messages, system_prompt, tools)
        self.observed_token_counts.append(est)
        assert est <= self.max_window_tokens, f"Context window overflow: {est} > {self.max_window_tokens}"

        resp = self._script[self._idx]
        self._idx += 1
        return resp


@pytest.mark.asyncio
async def test_pass4_context_overflow_still_finishes(tmp_path: Path):
    """Pass Test #4: raw history far exceeds context window, yet truncation + compaction finishes cleanly."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    # Create a large log file to inflate raw tool outputs far beyond our 1,500-token test window
    big_blob = "\n".join(f"log line {i}: " + ("x" * 120) for i in range(400))
    (work_repo / "big.log").write_text(big_blob, encoding="utf-8")

    script = [
        ModelResponse(tool_calls=[ToolCall("t1", "read_file", {"path": "big.log"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t2", "run_command", {"command": "cat big.log"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t3", "read_file", {"path": "csv_exporter.py"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t4", "read_file", {"path": "test_csv_exporter.py"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(
            tool_calls=[
                ToolCall(
                    "t5",
                    "edit_file",
                    {
                        "path": "csv_exporter.py",
                        "old_str": "for row in rows[:-1]:",
                        "new_str": "for row in rows:",
                    },
                )
            ],
            usage=TokenUsage(200, 0, 25),
        ),
        ModelResponse(text="Fixed the CSV bug.", usage=TokenUsage(200, 0, 15)),
    ]

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        ctx = ContextManager(
            max_context_tokens=1_500,
            trigger_ratio=0.70,
            keep_recent_groups=2,
            max_tool_output_chars=800,
        )
        provider = WindowEnforcingMockProvider(script, max_window_tokens=1_500)
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=provider,
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            context_manager=ctx,
            test_command="pytest -q",
        )

        summary = await loop.run("Fix the CSV last-row bug.")
        assert summary.status == "COMPLETED"
        assert summary.compactions >= 1

        events = await store.get_events(summary.run_id)
        assert any(e["event_type"] == "compaction" for e in events)
        # Raw untruncated big.log content must still exist in SQLite trace
        tool_events = [e for e in events if e["event_type"] == "tool_result"]
        assert any("log line 399" in e["payload_json"] for e in tool_events)
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_pass5_blocks_false_done_while_test_failing(tmp_path: Path):
    """Pass Test #5: agent tries to claim done before fixing the bug; verifier blocks it until tests pass."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    script = [
        # Premature "done" claim while pytest is still failing
        ModelResponse(text="All done! The CSV export looks great.", usage=TokenUsage(150, 0, 20)),
        # After verifier rejects and injects pytest failure, agent actually fixes the bug
        ModelResponse(
            tool_calls=[
                ToolCall(
                    "t1",
                    "edit_file",
                    {
                        "path": "csv_exporter.py",
                        "old_str": "for row in rows[:-1]:",
                        "new_str": "for row in rows:",
                    },
                )
            ],
            usage=TokenUsage(250, 0, 25),
        ),
        # Second "done" claim — now passes verification
        ModelResponse(text="Fixed the off-by-one bug and verified.", usage=TokenUsage(250, 0, 20)),
    ]

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=ScriptedMockProvider(script),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            test_command="pytest -q",
        )

        summary = await loop.run("Fix the CSV last-row bug.")
        assert summary.status == "COMPLETED"
        assert summary.steps == 3

        events = await store.get_events(summary.run_id)
        ver_events = [e for e in events if e["event_type"] == "verification"]
        assert len(ver_events) == 2
        assert '"passed": false' in ver_events[0]["payload_json"]
        assert '"passed": true' in ver_events[1]["payload_json"]
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_pass5_never_reports_done_if_budget_exhausted_with_failing_tests(tmp_path: Path):
    """Even if the agent keeps claiming done repeatedly, it must stop with STOPPED_BUDGET, never COMPLETED."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    script = [ModelResponse(text="Done!", usage=TokenUsage(100, 0, 10)) for _ in range(5)]

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=ScriptedMockProvider(script),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            max_steps=3,
            test_command="pytest -q",
        )

        summary = await loop.run("Impossible fix without editing anything.")
        assert summary.status == "STOPPED_BUDGET"
        assert "max_steps" in summary.stop_reason
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_pass6_repeated_action_loop_stops_cleanly(tmp_path: Path):
    """Pass Test #6a: impossible task with repeated identical actions stops cleanly and states why."""
    sandbox = DockerSandboxBackend(host_repo_path=tmp_path)
    await sandbox.start()
    try:
        script = [
            ModelResponse(
                tool_calls=[ToolCall(f"t{i}", "search", {"query": "nonexistent_symbol"})],
                usage=TokenUsage(100, 0, 15),
            )
            for i in range(5)
        ]
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=ScriptedMockProvider(script),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            max_identical_actions=3,
        )

        summary = await loop.run("Find nonexistent_symbol in an empty repo.")
        assert summary.status == "STOPPED_LOOP"
        assert "identical arguments" in summary.stop_reason
        assert summary.steps == 3
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_pass6_cost_budget_stops_cleanly(tmp_path: Path):
    """Pass Test #6b: exceeding USD cost cap stops cleanly and records cost."""
    sandbox = DockerSandboxBackend(host_repo_path=tmp_path)
    await sandbox.start()
    try:
        # At mock-v1 rates ($1/M input, $4/M output), 5000 input + 1000 output = $0.009/step
        script = [
            ModelResponse(
                tool_calls=[ToolCall(f"t{i}", "search", {"query": f"q{i}"})],
                usage=TokenUsage(input_tokens=5_000, cached_tokens=0, output_tokens=1_000),
            )
            for i in range(5)
        ]
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=ScriptedMockProvider(script),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            max_cost_usd=0.015,
            max_steps=10,
        )

        summary = await loop.run("Expensive impossible task.")
        assert summary.status == "STOPPED_BUDGET"
        assert "total cost" in summary.stop_reason
        assert summary.steps == 2
        assert summary.total_cost_usd >= 0.015
    finally:
        await sandbox.stop(remove=True)
