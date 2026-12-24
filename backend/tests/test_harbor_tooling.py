import base64
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.sandbox.base import CommandResult
from app.sandbox.file_helper import FILE_HELPER_PY
from app.tools.registry import HarborRunCommandArgs, ToolRegistry


@pytest.mark.asyncio
async def test_local_run_command_keeps_its_tighter_timeout():
    sandbox = AsyncMock()
    sandbox.exec_command.return_value = CommandResult(exit_code=0, output="ok")

    result = await ToolRegistry(sandbox).execute("run_command", {"command": "build"})

    assert result.ok
    sandbox.exec_command.assert_awaited_once_with("build", timeout_sec=30)
    rejected = await ToolRegistry(sandbox).execute(
        "run_command", {"command": "build", "timeout_sec": 121}
    )
    assert not rejected.ok
    assert "less than or equal to 120" in rejected.output


@pytest.mark.asyncio
async def test_harbor_run_command_has_longer_default_and_maximum():
    sandbox = AsyncMock()
    sandbox.exec_command.return_value = CommandResult(exit_code=0, output="ok")
    registry = ToolRegistry(sandbox, run_command_args_model=HarborRunCommandArgs)

    default_result = await registry.execute("run_command", {"command": "install"})
    max_result = await registry.execute(
        "run_command", {"command": "build", "timeout_sec": 300}
    )

    assert default_result.ok and max_result.ok
    assert sandbox.exec_command.await_args_list[0].kwargs["timeout_sec"] == 120
    assert sandbox.exec_command.await_args_list[1].kwargs["timeout_sec"] == 300


def _run_file_helper(root: Path, path: str) -> dict[str, object]:
    request = {"root": str(root), "op": "read", "path": path}
    encoded = base64.b64encode(json.dumps(request).encode()).decode("ascii")
    result = subprocess.run(
        [sys.executable, "-c", FILE_HELPER_PY, encoded],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_file_helper_allows_absolute_paths_only_inside_workspace(tmp_path: Path):
    source = tmp_path / "sim.c"
    source.write_text("int main(void) { return 0; }\n")

    inside = _run_file_helper(tmp_path, str(source))
    outside = _run_file_helper(tmp_path, "/etc/passwd")

    assert inside["ok"] is True
    assert "int main" in inside["output"]
    assert outside["ok"] is False
    assert "escapes workspace root" in outside["output"]
