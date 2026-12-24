import shutil
import time
from pathlib import Path
import docker
import pytest

from app.core.agent_loop import AgentLoop
from app.models.mock_provider import ScriptedMockProvider, csv_bugfix_script
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend, SandboxConfig
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_sleep_9999_killed_at_timeout(tmp_path: Path):
    """Pass Test #3a: sleep 9999 is killed reliably at the timeout limit."""
    sandbox = DockerSandboxBackend(host_repo_path=tmp_path)
    await sandbox.start()
    try:
        registry = ToolRegistry(sandbox)
        t0 = time.monotonic()
        res = await registry.execute("run_command", {"command": "sleep 9999", "timeout_sec": 3})
        elapsed = time.monotonic() - t0

        assert not res.ok
        assert "timed out" in res.output.lower()
        assert elapsed < 8.0

        # Ensure no lingering sleep process remains inside the container
        ps = await sandbox.exec_command("ps aux | grep '[s]leep 9999' || true", timeout_sec=5)
        assert "sleep 9999" not in ps.output
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_host_filesystem_and_network_isolation(tmp_path: Path):
    """Pass Test #3b & #3c: host filesystem unreachable, path/symlink escapes blocked, network disabled."""
    (tmp_path / "escape_link").symlink_to("/etc/passwd")
    sandbox = DockerSandboxBackend(
        host_repo_path=tmp_path,
        config=SandboxConfig(cpu_quota_cores=1.0, mem_limit="256m", pids_limit=64, network_disabled=True),
    )
    await sandbox.start()
    try:
        registry = ToolRegistry(sandbox)

        # 1. Path traversal via tool blocked
        escape = await registry.execute("read_file", {"path": "../../etc/passwd"})
        assert not escape.ok
        assert "escapes workspace root" in escape.output

        # 2. Absolute path via tool blocked
        abs_read = await registry.execute("read_file", {"path": "/etc/passwd"})
        assert not abs_read.ok
        assert "escapes workspace root" in abs_read.output.lower()

        # 3. Symlink escape via tool blocked
        symlink_read = await registry.execute("read_file", {"path": "escape_link"})
        assert not symlink_read.ok
        assert "escapes workspace root" in symlink_read.output

        # 4. Host home directory does not exist inside container
        host_check = await registry.execute("run_command", {"command": "ls /Users 2>&1 || true"})
        assert "No such file or directory" in host_check.output

        # 5. Network disabled (outbound TCP fails immediately)
        net_check = await registry.execute(
            "run_command",
            {
                "command": "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)\"",
                "timeout_sec": 5,
            },
        )
        assert not net_check.ok

        # 6. Inspect Docker container limits directly
        client = docker.from_env()
        info = client.containers.get(sandbox.container_id).attrs["HostConfig"]
        assert info["NetworkMode"] == "none"
        assert info["Memory"] == 256 * 1024 * 1024
        assert info["NanoCpus"] == 1_000_000_000
        assert info["PidsLimit"] == 64
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_malformed_tool_calls_return_readable_errors(tmp_path: Path):
    """Pass Test #2: malformed calls (missing fields, extra fields, wrong types, unknown tool) fail cleanly."""
    sandbox = DockerSandboxBackend(host_repo_path=tmp_path)
    await sandbox.start()
    try:
        registry = ToolRegistry(sandbox)

        r1 = await registry.execute("edit_file", {"path": "a.py", "old_str": "x"})
        assert not r1.ok and "new_str" in r1.output

        r2 = await registry.execute("read_file", {"path": "a.py", "bogus_field": 123})
        assert not r2.ok and "bogus_field" in r2.output

        r3 = await registry.execute("nonexistent_tool", {})
        assert not r3.ok and "Unknown tool" in r3.output

        r4 = await registry.execute("read_file", {"path": "a.py", "start_line": "not-an-int"})
        assert not r4.ok and "start_line" in r4.output

        r5 = await registry.execute("read_file", ["not-a-dict"])
        assert not r5.ok and "expected a JSON object" in r5.output
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_seeded_bugfix_runs_fully_inside_docker_sandbox(tmp_path: Path):
    """End-to-end bugfix executed entirely inside Docker."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "trace.db")
        registry = ToolRegistry(sandbox)
        provider = ScriptedMockProvider(csv_bugfix_script())
        loop = AgentLoop(provider=provider, tools=registry, store=store, model="mock-v1")

        summary = await loop.run("The CSV export drops the last row. Find the bug, fix it, and prove it with pytest.")
        assert summary.status == "COMPLETED"
        assert summary.tool_calls_executed >= 5

        verify = await sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        await sandbox.stop(remove=True)
