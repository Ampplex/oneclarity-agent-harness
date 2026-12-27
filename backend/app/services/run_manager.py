from __future__ import annotations
import asyncio
import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.agent_loop import AgentLoop
from app.memory.store import derive_repo_key
from app.models.provider_adapter import create_provider
from app.persistence.db import TraceStore, utc_now
from app.sandbox.docker_backend import DockerSandboxBackend, SandboxConfig
from app.tools.registry import ToolRegistry


@dataclass
class ActiveRunHandle:
    run_id: str
    sandbox: DockerSandboxBackend
    task: asyncio.Task[Any]


class EventBus:
    """In-process fan-out for sub-second WebSocket delivery (SQLite remains source of truth)."""

    def __init__(self) -> None:
        self._queues: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._queues.setdefault(run_id, set()).add(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        if run_id in self._queues:
            self._queues[run_id].discard(q)
            if not self._queues[run_id]:
                del self._queues[run_id]

    async def publish(self, run_id: str, event: dict[str, Any]) -> None:
        for q in list(self._queues.get(run_id, ())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


class RunManager:
    def __init__(self, store: TraceStore, workspaces_root: str | Path) -> None:
        self.store = store
        self.workspaces_root = Path(workspaces_root).resolve()
        self.workspaces_root.mkdir(parents=True, exist_ok=True)
        self.workspace_volume = os.environ.get("HARNESS_WORKSPACE_VOLUME")
        self.sandbox_image = os.environ.get("SANDBOX_IMAGE", "oneclarity-sandbox:latest")
        self.bus = EventBus()
        self._active: dict[str, ActiveRunHandle] = {}

    def _prepare_workspace(self, run_id: str, source_repo: str) -> tuple[Path, str]:
        """Copy source repo into an isolated per-run workspace directory so runs never mutate originals."""
        src = Path(source_repo).expanduser().resolve()
        if not src.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {source_repo}")
        subpath = f"run_{run_id}"
        dest = self.workspaces_root / subpath
        shutil.copytree(
            src,
            dest,
            ignore=shutil.ignore_patterns(".venv", "node_modules", "__pycache__", ".pytest_cache"),
            symlinks=True,
        )
        # Ensure plain folders without .git still produce live diffs inside the UI.
        if not (dest / ".git").exists():
            try:
                subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
                subprocess.run(["git", "add", "-A"], cwd=dest, check=True, capture_output=True)
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=harness",
                        "-c",
                        "user.email=harness@local",
                        "commit",
                        "-m",
                        "baseline",
                    ],
                    cwd=dest,
                    check=True,
                    capture_output=True,
                )
            except Exception:
                pass
        # When running inside Docker Compose with a shared named volume, make the copied
        # directory writable by uid 1000 (`agent`) inside sibling sandbox containers.
        if self.workspace_volume:
            try:
                os.chmod(dest, 0o777)
            except OSError:
                pass
            for root, dirs, files in os.walk(dest):
                for d in dirs:
                    path = os.path.join(root, d)
                    if not os.path.islink(path):
                        try:
                            os.chmod(path, 0o777)
                        except OSError:
                            pass
                for f in files:
                    path = os.path.join(root, f)
                    if not os.path.islink(path):
                        try:
                            file_mode = os.stat(path).st_mode
                            os.chmod(path, 0o777 if file_mode & 0o111 else 0o666)
                        except OSError:
                            pass
        return dest, subpath

    def _make_sandbox(
        self,
        workspace_path: Path | None = None,
        subpath: str | None = None,
        existing_container_id: str | None = None,
    ) -> DockerSandboxBackend:
        cfg = SandboxConfig(image=self.sandbox_image)
        if existing_container_id:
            return DockerSandboxBackend(
                workspace_volume=self.workspace_volume,
                workspace_subpath=subpath,
                existing_container_id=existing_container_id,
                config=cfg,
            )
        if self.workspace_volume and subpath:
            return DockerSandboxBackend(
                workspace_volume=self.workspace_volume,
                workspace_subpath=subpath,
                config=cfg,
            )
        return DockerSandboxBackend(host_repo_path=workspace_path, config=cfg)

    async def start_run(
        self,
        task: str,
        repo_path: str,
        provider_name: str,
        model: str,
        max_steps: int = 25,
        max_cost_usd: float = 0.50,
        max_seconds: int = 300,
        test_command: str | None = None,
        permission_mode: str = "interactive",
        enable_memory: bool = True,
        provider_override: Any | None = None,
    ) -> str:
        provider = provider_override or create_provider(provider_name)
        repo_key = derive_repo_key(repo_path)
        run_id = str(uuid.uuid4())[:12]
        workspace_path, subpath = self._prepare_workspace(run_id, repo_path)
        sandbox = self._make_sandbox(workspace_path=workspace_path, subpath=subpath)
        await sandbox.start()

        await self.store.create_run(
            run_id=run_id,
            task=task,
            repo_path=str(workspace_path),
            repo_key=repo_key,
            enable_memory=enable_memory,
            provider=provider_name,
            model=model,
            test_command=test_command,
            max_steps=max_steps,
            max_cost_usd=max_cost_usd,
            max_seconds=max_seconds,
            permission_mode=permission_mode,
            container_id=sandbox.container_id,
        )

        loop = AgentLoop(
            provider=provider,
            tools=ToolRegistry(sandbox, repo_label=sandbox.active_workdir),
            store=self.store,
            model=model,
            provider_name=provider_name,
            max_steps=max_steps,
            max_cost_usd=max_cost_usd,
            max_seconds=max_seconds,
            permission_mode=permission_mode,
            test_command=test_command,
            enable_memory=enable_memory,
            repo_key=repo_key,
            on_event=lambda ev: self.bus.publish(run_id, ev),
        )

        async def _runner() -> None:
            try:
                await loop.run(task=task, run_id=run_id, create_record=False)
            except Exception as exc:
                await self._fail_run_with_error(run_id, exc)
            finally:
                self._active.pop(run_id, None)

        bg_task = asyncio.create_task(_runner())
        self._active[run_id] = ActiveRunHandle(run_id=run_id, sandbox=sandbox, task=bg_task)
        return run_id

    async def resume_run(self, run_id: str) -> None:
        if run_id in self._active:
            await self.store.update_status(run_id, "RUNNING")
            return

        row = await self.store.get_run(run_id)
        if not row or not row.get("container_id"):
            raise ValueError(f"Run '{run_id}' cannot be resumed (missing run or container_id).")

        subpath = f"run_{run_id}" if self.workspace_volume else None
        sandbox = self._make_sandbox(subpath=subpath, existing_container_id=row["container_id"])
        await sandbox.start()
        provider = create_provider(row["provider"])
        loop = AgentLoop(
            provider=provider,
            tools=ToolRegistry(sandbox, repo_label=sandbox.active_workdir),
            store=self.store,
            model=row["model"],
            provider_name=row["provider"],
            max_steps=int(row["max_steps"]),
            max_cost_usd=float(row["max_cost_usd"]),
            max_seconds=int(row["max_seconds"]),
            permission_mode=row["permission_mode"],
            test_command=row.get("test_command"),
            enable_memory=bool(row.get("enable_memory", 0)),
            repo_key=row.get("repo_key"),
            on_event=lambda ev: self.bus.publish(run_id, ev),
        )

        async def _runner() -> None:
            try:
                await loop.resume(run_id)
            except Exception as exc:
                await self._fail_run_with_error(run_id, exc)
            finally:
                self._active.pop(run_id, None)

        bg_task = asyncio.create_task(_runner())
        self._active[run_id] = ActiveRunHandle(run_id=run_id, sandbox=sandbox, task=bg_task)

    async def recover_interrupted_runs(self) -> list[str]:
        """Called on FastAPI startup: automatically resumes runs killed mid-flight."""
        recovered: list[str] = []
        for row in await self.store.list_recoverable_runs():
            if row["status"] == "PAUSED":
                continue
            if row.get("container_id"):
                try:
                    await self.resume_run(row["run_id"])
                    recovered.append(row["run_id"])
                except Exception as exc:
                    await self._fail_run_with_error(row["run_id"], exc)
        return recovered

    async def _fail_run_with_error(self, run_id: str, exc: Exception) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        event_id = await self.store.append_event(
            run_id=run_id,
            step_number=0,
            event_type="error",
            payload={"error": msg},
        )
        await self.bus.publish(
            run_id,
            {
                "event_id": event_id,
                "run_id": run_id,
                "step_number": 0,
                "event_type": "error",
                "payload_json": json.dumps({"error": msg}),
                "input_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "latency_ms": 0,
                "created_at": utc_now(),
            },
        )
        await self.store.update_status(run_id, "FAILED", stop_reason=msg)

    async def get_diff(self, run_id: str) -> str:
        handle = self._active.get(run_id)
        if handle:
            try:
                return await handle.sandbox.git_diff()
            except Exception:
                return ""
        row = await self.store.get_run(run_id)
        if row and row.get("container_id"):
            try:
                subpath = f"run_{run_id}" if self.workspace_volume else None
                sandbox = self._make_sandbox(subpath=subpath, existing_container_id=row["container_id"])
                await sandbox.start()
                return await sandbox.git_diff()
            except Exception:
                return ""
        return ""

    async def shutdown(self) -> None:
        handles = list(self._active.values())
        for h in handles:
            h.task.cancel()
        if handles:
            await asyncio.gather(*(h.task for h in handles), return_exceptions=True)
        self._active.clear()
