from __future__ import annotations
import asyncio
import base64
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docker
from docker.errors import NotFound
from docker.models.containers import Container

from app.sandbox.base import CommandResult, SandboxBackend


@dataclass
class SandboxConfig:
    image: str = "oneclarity-sandbox:latest"
    cpu_quota_cores: float = 1.0
    mem_limit: str = "512m"
    pids_limit: int = 128
    network_disabled: bool = True
    default_timeout_sec: int = 30
    workdir: str = "/workspace"


_FILE_HELPER_PY = r"""
import base64, json, os, sys
from pathlib import Path

req = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
root = Path(req["root"]).resolve()
op = req["op"]

def safe_path(rel: str) -> Path:
    if os.path.isabs(rel):
        raise ValueError(f"Absolute paths are not allowed: {rel}")
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path '{rel}' escapes workspace root.")
    return target

try:
    if op == "read":
        p = safe_path(req["path"])
        if not p.is_file():
            print(json.dumps({"ok": False, "output": f"File not found: {req['path']}"}))
            sys.exit(0)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(req.get("start_line", 1))) - 1
        end = req.get("end_line")
        end_idx = len(lines) if end is None else int(end)
        numbered = [f"{i + 1}: {line}" for i, line in enumerate(lines[start:end_idx], start=start)]
        print(json.dumps({"ok": True, "output": "\n".join(numbered)}))

    elif op == "write":
        p = safe_path(req["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(req["content"], encoding="utf-8")
        print(json.dumps({"ok": True, "output": f"Wrote {len(req['content'])} bytes to {req['path']}"}))

    elif op == "edit":
        p = safe_path(req["path"])
        if not p.is_file():
            print(json.dumps({"ok": False, "output": f"File not found: {req['path']}"}))
            sys.exit(0)
        text = p.read_text(encoding="utf-8")
        old_s, new_s = req["old_str"], req["new_str"]
        count = text.count(old_s)
        if count == 0:
            print(json.dumps({"ok": False, "output": f"old_str not found in {req['path']}."}))
        elif count > 1:
            print(json.dumps({"ok": False, "output": f"old_str matched {count} times in {req['path']}; provide more context."}))
        else:
            p.write_text(text.replace(old_s, new_s, 1), encoding="utf-8")
            print(json.dumps({"ok": True, "output": f"Edited {req['path']} successfully."}))

    else:
        print(json.dumps({"ok": False, "output": f"Unknown op: {op}"}))
except Exception as e:
    print(json.dumps({"ok": False, "output": str(e)}))
"""


class DockerSandboxBackend(SandboxBackend):
    def __init__(
        self,
        host_repo_path: str | Path | None = None,
        workspace_volume: str | None = None,
        workspace_subpath: str | None = None,
        existing_container_id: str | None = None,
        config: SandboxConfig | None = None,
    ) -> None:
        self.host_repo_path = str(Path(host_repo_path).resolve()) if host_repo_path else None
        self.workspace_volume = workspace_volume
        self.workspace_subpath = workspace_subpath
        self._existing_container_id = existing_container_id
        self.config = config or SandboxConfig()
        self._client = docker.from_env()
        self._container: Container | None = None

    @property
    def container_id(self) -> str | None:
        return self._container.id if self._container else self._existing_container_id

    @property
    def active_workdir(self) -> str:
        if self.workspace_volume and self.workspace_subpath:
            return f"{self.config.workdir}/{self.workspace_subpath.strip('/')}"
        return self.config.workdir

    async def start(self) -> None:
        await asyncio.to_thread(self._start_sync)

    def _start_sync(self) -> None:
        if self._existing_container_id:
            try:
                container = self._client.containers.get(self._existing_container_id)
                container.reload()
                if container.status != "running":
                    container.start()
                self._container = container
                return
            except NotFound:
                pass

        volumes: dict[str, dict[str, str]] = {}
        if self.workspace_volume:
            volumes[self.workspace_volume] = {"bind": self.config.workdir, "mode": "rw"}
        elif self.host_repo_path:
            volumes[self.host_repo_path] = {"bind": self.config.workdir, "mode": "rw"}
        else:
            raise ValueError("Either host_repo_path or workspace_volume must be provided.")

        self._container = self._client.containers.run(
            self.config.image,
            command=["sleep", "infinity"],
            detach=True,
            auto_remove=False,  # Preserved for kill-and-resume
            working_dir=self.active_workdir,
            volumes=volumes,
            network_mode="none" if self.config.network_disabled else "bridge",
            nano_cpus=int(self.config.cpu_quota_cores * 1e9),
            mem_limit=self.config.mem_limit,
            memswap_limit=self.config.mem_limit,  # Disable swap bypass
            pids_limit=self.config.pids_limit,
            security_opt=["no-new-privileges:true"],
            cap_drop=["ALL"],
            labels={"managed_by": "oneclarity-agent-harness"},
        )

    async def stop(self, remove: bool = False) -> None:
        await asyncio.to_thread(self._stop_sync, remove)

    def _stop_sync(self, remove: bool) -> None:
        if not self._container:
            return
        try:
            self._container.stop(timeout=3)
        except Exception:
            pass
        if remove:
            try:
                self._container.remove(force=True)
            except Exception:
                pass
        self._container = None

    def _require_container(self) -> Container:
        if not self._container:
            raise RuntimeError("Sandbox container is not started.")
        return self._container

    async def exec_command(self, command: str, timeout_sec: int | None = None) -> CommandResult:
        t = timeout_sec or self.config.default_timeout_sec
        wrapped = f"timeout -k 2 {int(t)} sh -c {shlex.quote(command)}"

        def _run() -> tuple[int, bytes]:
            container = self._require_container()
            res = container.exec_run(
                cmd=["sh", "-c", wrapped],
                workdir=self.active_workdir,
                demux=False,
            )
            return res.exit_code, res.output or b""

        try:
            exit_code, raw_out = await asyncio.wait_for(asyncio.to_thread(_run), timeout=t + 5)
        except asyncio.TimeoutError:
            return CommandResult(exit_code=124, output=f"Command timed out after {t}s.", timed_out=True)

        text = raw_out.decode("utf-8", errors="replace").strip()
        if exit_code in (124, 137):
            msg = f"Command timed out and was killed after {t}s."
            if text:
                msg = f"{msg}\n{text}"
            return CommandResult(exit_code=exit_code, output=msg, timed_out=True)

        return CommandResult(exit_code=exit_code, output=text, timed_out=False)

    async def _run_file_helper(self, payload: dict[str, Any]) -> tuple[bool, str]:
        payload["root"] = self.active_workdir
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

        def _run() -> tuple[int, bytes]:
            container = self._require_container()
            res = container.exec_run(
                cmd=["python3", "-c", _FILE_HELPER_PY, encoded],
                workdir=self.active_workdir,
                demux=False,
            )
            return res.exit_code, res.output or b""

        exit_code, raw_out = await asyncio.to_thread(_run)
        text = raw_out.decode("utf-8", errors="replace").strip()
        if exit_code != 0:
            return False, f"Sandbox file error: {text}"
        try:
            data = json.loads(text)
            return bool(data["ok"]), str(data["output"])
        except Exception:
            return False, f"Malformed sandbox response: {text}"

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
        cmd = f"rg -n --fixed-strings --glob {shlex.quote(glob)} -- {shlex.quote(query)} ."
        res = await self.exec_command(cmd, timeout_sec=15)
        if res.exit_code == 0:
            return True, res.output
        if res.exit_code == 1:
            return True, "No matches found."
        return False, res.output

    async def git_diff(self) -> str:
        res = await self.exec_command("git diff", timeout_sec=10)
        return res.output if res.exit_code == 0 else ""
