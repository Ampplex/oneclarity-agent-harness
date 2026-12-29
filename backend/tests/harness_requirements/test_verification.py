import shutil
from pathlib import Path
import pytest

from app.core.agent_loop import AgentLoop
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_verification_blocks_done_while_tests_are_failing(tmp_path: Path):
    """Pass Test #5: agent tries to claim done before fixing the bug; verifier blocks it until tests pass."""
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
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
async def test_verification_never_reports_done_after_budget_exhaustion(tmp_path: Path):
    """Even if the agent keeps claiming done repeatedly, it must stop with STOPPED_BUDGET, never COMPLETED."""
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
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


