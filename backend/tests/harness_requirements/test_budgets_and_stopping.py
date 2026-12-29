from pathlib import Path
import pytest

from app.core.agent_loop import AgentLoop
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_budget_stopping_handles_repeated_action_loop(tmp_path: Path):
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
async def test_budget_stopping_handles_cost_limit(tmp_path: Path):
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
