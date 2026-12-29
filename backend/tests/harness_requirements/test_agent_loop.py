import shutil
import subprocess
from pathlib import Path
import pytest

from app.core.agent_loop import AgentLoop
from app.models.mock_provider import ScriptedMockProvider, csv_bugfix_script
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_agent_loop_fixes_seeded_bug_and_proves_it(tmp_path: Path):
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    # Confirm the seeded test fails before the agent runs
    pre = subprocess.run(["pytest", "-q"], cwd=work_repo, capture_output=True, text=True)
    assert pre.returncode != 0

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "trace.db")
        registry = ToolRegistry(sandbox)
        provider = ScriptedMockProvider(csv_bugfix_script())
        loop = AgentLoop(provider=provider, tools=registry, store=store, model="mock-v1")

        summary = await loop.run("The CSV export drops the last row. Find the bug, fix it, and prove it with pytest.")

        assert summary.status == "COMPLETED"
        assert summary.tool_calls_executed >= 5  # Pass test #1 requirement

        # Verify malformed tool call produced a readable error without killing the run (Pass test #2)
        events = await store.get_events(summary.run_id)
        tool_results = [e for e in events if e["event_type"] == "tool_result"]
        assert any("Invalid arguments for 'edit_file'" in e["payload_json"] for e in tool_results)
    finally:
        await sandbox.stop(remove=True)

    # Confirm the seeded test now passes independently
    post = subprocess.run(["pytest", "-q"], cwd=work_repo, capture_output=True, text=True)
    assert post.returncode == 0, post.stdout + post.stderr
