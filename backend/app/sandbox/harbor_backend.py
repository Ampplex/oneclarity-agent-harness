from __future__ import annotations
import base64
import json
import shlex
from typing import Any

from app.sandbox.base import CommandResult, SandboxBackend
from app.sandbox.file_helper import FILE_HELPER_PY as _FILE_HELPER_PY


class HarborSandboxBackend(SandboxBackend):
    """Adapts Harbor's BaseEnvironment (`await environment.exec(...)`) to SandboxBackend."""

    def __init__(self, environment: Any) -> None:
        self._env = environment
        self._workdir = "/app"

    @property
    def container_id(self) -> str | None:
        return getattr(self._env, "container_id", None)

    async def start(self) -> None:
        res = await self.exec_command("pwd", timeout_sec=10)
        if res.exit_code == 0 and res.output.strip():
            self._workdir = res.output.strip().splitlines()[-1]

    async def stop(self, remove: bool = False) -> None:
        # Harbor manages container lifecycle
        return None

    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        wrapped = f"timeout -k 2 {int(timeout_sec)} sh -c {shlex.quote(command)}"
        res = await self._env.exec(wrapped, timeout_sec=timeout_sec + 5)
        rc = int(getattr(res, "return_code", 1))
        stdout = getattr(res, "stdout", "") or ""
        stderr = getattr(res, "stderr", "") or ""
        combined = (stdout + ("\n" + stderr if stderr else "")).strip()
        timed_out = rc in (124, 137)
        if timed_out:
            combined = f"Command timed out after {timeout_sec}s.\n{combined}".strip()
        return CommandResult(exit_code=rc, output=combined, timed_out=timed_out)

    async def _run_file_helper(self, payload: dict[str, Any]) -> tuple[bool, str]:
        payload["root"] = self._workdir
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        cmd = f"python3 -c {shlex.quote(_FILE_HELPER_PY)} {shlex.quote(encoded)}"
        res = await self._env.exec(cmd, timeout_sec=15)
        out = (getattr(res, "stdout", "") or "").strip()
        if int(getattr(res, "return_code", 1)) != 0:
            err = (getattr(res, "stderr", "") or "").strip()
            return False, f"Harbor file op error: {out} {err}".strip()
        try:
            data = json.loads(out)
            return bool(data["ok"]), str(data["output"])
        except Exception:
            return False, f"Malformed file helper output: {out}"

    async def read_file(self, rel_path: str, start_line: int = 1, end_line: int | None = None) -> tuple[bool, str]:
        return await self._run_file_helper(
            {"op": "read", "path": rel_path, "start_line": start_line, "end_line": end_line}
        )

    async def write_file(self, rel_path: str, content: str) -> tuple[bool, str]:
        return await self._run_file_helper({"op": "write", "path": rel_path, "content": content})

    async def edit_file(self, rel_path: str, old_str: str, new_str: str) -> tuple[bool, str]:
        return await self._run_file_helper(
            {"op": "edit", "path": rel_path, "old_str": old_str, "new_str": new_str}
        )

    async def search(self, query: str, glob: str = "*") -> tuple[bool, str]:
        q = shlex.quote(query)
        g = shlex.quote(glob)
        cmd = (
            f"if command -v rg >/dev/null 2>&1; then "
            f"rg -n --fixed-strings --glob {g} -- {q} .; "
            f"else grep -rnF -- {q} .; fi"
        )
        res = await self.exec_command(cmd, timeout_sec=15)
        if res.exit_code == 0:
            return True, res.output
        if res.exit_code == 1:
            return True, "No matches found."
        return False, res.output

    async def git_diff(self) -> str:
        res = await self.exec_command("git -c safe.directory='*' diff 2>/dev/null || true", timeout_sec=10)
        return res.output
