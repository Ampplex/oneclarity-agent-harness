from pathlib import Path
import pytest

from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_tools_return_readable_errors_for_malformed_calls(tmp_path: Path):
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


