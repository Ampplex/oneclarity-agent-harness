import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
import pytest

from app.core.agent_loop import AgentLoop
from app.models.anthropic_provider import AnthropicProvider
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.models.openai_provider import OpenAIProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.sandbox.harbor_backend import HarborSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_pass7_reject_delete_preserves_file_and_agent_adapts(tmp_path: Path):
    """Pass Test #7: rejecting a risky delete leaves the file intact and lets the agent adapt."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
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


@pytest.mark.asyncio
async def test_pass8_sigkill_mid_run_and_resume_in_fresh_process(tmp_path: Path):
    """Pass Test #8: SIGKILL a live Python process mid-run, restart fresh, reattach container, resume from last step."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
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
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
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


def test_provider_payload_formatting():
    """Verify OpenAI and Anthropic message/tool formatters handle tool_calls and cache_control."""
    msgs = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "read_file", "arguments": {"path": "a.py"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "1: x = 1"},
    ]
    tools = [{"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]

    oa_msgs = OpenAIProvider._format_messages(msgs, "sys")
    assert oa_msgs[0]["role"] == "system"
    assert oa_msgs[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(oa_msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}

    an_msgs = AnthropicProvider._format_messages(msgs)
    an_tools = AnthropicProvider._format_tools(tools)
    assert an_msgs[1]["content"][0]["type"] == "tool_use"
    assert an_msgs[2]["role"] == "user" and an_msgs[2]["content"][0]["type"] == "tool_result"
    assert an_tools[-1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_harbor_sandbox_backend_exec_and_file_ops():
    """Verify HarborSandboxBackend adapts Harbor's BaseEnvironment.exec cleanly."""
    class FakeExecResult:
        def __init__(self, rc: int, stdout: str, stderr: str = "") -> None:
            self.return_code = rc
            self.stdout = stdout
            self.stderr = stderr

    class FakeHarborEnv:
        async def exec(self, command: str, timeout_sec: int = 30):
            if "pwd" in command:
                return FakeExecResult(0, "/app\n")
            return FakeExecResult(0, '{"ok": true, "output": "1: hello"}')

    backend = HarborSandboxBackend(FakeHarborEnv())
    await backend.start()
    assert backend._workdir == "/app"
    ok, out = await backend.read_file("main.py")
    assert ok and "hello" in out
