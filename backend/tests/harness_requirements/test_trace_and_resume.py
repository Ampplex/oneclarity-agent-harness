import asyncio
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
import pytest

from app.core.agent_loop import AgentLoop
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_trace_and_resume_survive_sigkill_in_fresh_process(tmp_path: Path):
    """Pass Test #8: SIGKILL a live Python process mid-run, restart fresh, reattach container, resume from last step."""
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)
    db_path = tmp_path / "resume.db"
    marker_file = tmp_path / "step2_ready.flag"
    run_id = "resume-test-001"

    # Subprocess script: runs steps 1..2 (creating a partial note file in container), writes marker, then hangs to get SIGKILLed
    worker_code = f"""
import asyncio
from pathlib import Path
from app.core.agent_loop import AgentLoop
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry

async def main():
    sandbox = DockerSandboxBackend(host_repo_path={str(work_repo)!r})
    await sandbox.start()
    store = TraceStore(db_path={str(db_path)!r})
    script = [
        ModelResponse(tool_calls=[ToolCall("s1", "read_file", {{"path": "csv_exporter.py"}})], usage=TokenUsage(100, 0, 15)),
        ModelResponse(tool_calls=[ToolCall("s2", "write_file", {{"path": "partial_work.txt", "content": "step2-artifact"}})], usage=TokenUsage(120, 100, 20)),
        ModelResponse(tool_calls=[ToolCall("s3", "run_command", {{"command": "sleep 60", "timeout_sec": 60}})], usage=TokenUsage(130, 100, 15)),
    ]
    async def on_commit(step: int):
        if step == 2:
            Path({str(marker_file)!r}).write_text("ready")
            await asyncio.sleep(30)  # Wait here to be SIGKILLed right after step 2 commits

    loop = AgentLoop(
        provider=ScriptedMockProvider(script),
        tools=ToolRegistry(sandbox),
        store=store,
        model="mock-v1",
        on_step_committed=on_commit,
    )
    await loop.run("Fix the CSV bug.", run_id={run_id!r})

asyncio.run(main())
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    proc = subprocess.Popen([sys.executable, "-c", worker_code], env=env)

    # Wait for step 2 to commit cleanly, then hard-kill the Python process with SIGKILL
    for _ in range(200):
        if marker_file.exists():
            break
        await asyncio.sleep(0.1)
    assert marker_file.exists(), "Worker did not reach step 2 checkpoint."

    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)
    assert proc.returncode == -signal.SIGKILL

    # Now resume from SQLite in a completely separate process/object, reattaching to the original container
    store = TraceStore(db_path=db_path)
    run_row = await store.get_run(run_id)
    assert run_row is not None and run_row["container_id"]
    checkpoint = await store.get_checkpoint(run_id)
    assert checkpoint is not None and checkpoint["last_committed_step"] == 2

    resumed_sandbox = DockerSandboxBackend(existing_container_id=run_row["container_id"])
    await resumed_sandbox.start()
    try:
        # Confirm partial work from step 2 survived SIGKILL inside the exact same container
        ok, content = await resumed_sandbox.read_file("partial_work.txt")
        assert ok and "step2-artifact" in content

        resume_script = [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        "s3",
                        "edit_file",
                        {
                            "path": "csv_exporter.py",
                            "old_str": "for row in rows[:-1]:",
                            "new_str": "for row in rows:",
                        },
                    )
                ],
                usage=TokenUsage(180, 120, 25),
            ),
            ModelResponse(text="Resumed and fixed the CSV bug.", usage=TokenUsage(200, 120, 18)),
        ]
        resumed_loop = AgentLoop(
            provider=ScriptedMockProvider(resume_script),
            tools=ToolRegistry(resumed_sandbox),
            store=store,
            model="mock-v1",
            test_command="pytest -q",
        )
        summary = await resumed_loop.resume(run_id)

        assert summary.status == "COMPLETED"
        assert summary.steps == 4  # 2 steps before kill + 2 steps after resume

        events = await store.get_events(run_id)
        model_steps = [e["step_number"] for e in events if e["event_type"] == "model_call"]
        assert model_steps == [1, 2, 3, 4]  # Zero duplicated steps
    finally:
        await resumed_sandbox.stop(remove=True)


