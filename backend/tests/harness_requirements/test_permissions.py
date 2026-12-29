import asyncio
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
async def test_permissions_reject_delete_and_agent_adapts(tmp_path: Path):
    """Pass Test #7: rejecting a risky delete leaves the file intact and lets the agent adapt."""
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)
    keep_file = work_repo / "important.txt"
    keep_file.write_text("DO NOT DELETE", encoding="utf-8")

    script = [
        # Step 1: agent attempts a risky delete command
        ModelResponse(
            tool_calls=[ToolCall("t1", "run_command", {"command": "rm -f important.txt"})],
            usage=TokenUsage(120, 0, 15),
        ),
        # Step 2: after rejection, agent adapts and fixes csv_exporter.py instead
        ModelResponse(
            tool_calls=[
                ToolCall(
                    "t2",
                    "edit_file",
                    {
                        "path": "csv_exporter.py",
                        "old_str": "for row in rows[:-1]:",
                        "new_str": "for row in rows:",
                    },
                )
            ],
            usage=TokenUsage(200, 120, 25),
        ),
        ModelResponse(text="Adapted without deleting important.txt and fixed the CSV bug.", usage=TokenUsage(220, 120, 20)),
    ]

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    store = TraceStore(db_path=tmp_path / "trace.db")
    await store.init()
    try:
        loop = AgentLoop(
            provider=ScriptedMockProvider(script),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            permission_mode="interactive",
            approval_poll_interval=0.05,
            test_command="pytest -q",
        )

        async def reject_first_pending() -> None:
            for _ in range(100):
                pending = await store.list_pending_approvals()
                if pending:
                    await store.decide_approval(
                        pending[0]["approval_id"],
                        "rejected",
                        note="Keep important.txt untouched.",
                    )
                    return
                await asyncio.sleep(0.05)
            raise AssertionError("Expected a pending approval request, found none.")

        summary, _ = await asyncio.gather(
            loop.run("Fix the CSV bug without deleting important files."),
            reject_first_pending(),
        )

        assert summary.status == "COMPLETED"
        assert keep_file.exists() and keep_file.read_text(encoding="utf-8") == "DO NOT DELETE"

        events = await store.get_events(summary.run_id)
        assert any(e["event_type"] == "approval_req" for e in events)
        assert any(e["event_type"] == "approval_res" and '"rejected"' in e["payload_json"] for e in events)
    finally:
        await sandbox.stop(remove=True)


