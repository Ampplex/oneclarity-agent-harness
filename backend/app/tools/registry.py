from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.sandbox.base import SandboxBackend


@dataclass
class ToolResult:
    ok: bool
    output: str


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadFileArgs(StrictBaseModel):
    path: str = Field(..., min_length=1, description="Path relative to the repository or absolute path inside it.")
    start_line: int = Field(1, ge=1, description="1-based start line.")
    end_line: int | None = Field(None, ge=1, description="Optional 1-based end line.")


class WriteFileArgs(StrictBaseModel):
    path: str = Field(..., min_length=1, description="Path relative to the repository or absolute path inside it.")
    content: str = Field(..., description="Full file content.")


class EditFileArgs(StrictBaseModel):
    path: str = Field(..., min_length=1, description="Path relative to the repository or absolute path inside it.")
    old_str: str = Field(..., min_length=1, description="Exact unique substring to replace.")
    new_str: str = Field(..., description="Replacement string.")


class SearchArgs(StrictBaseModel):
    query: str = Field(..., min_length=1, description="Literal substring to search across repo files.")
    glob: str = Field("*", description="Optional filename glob pattern.")


class RunCommandArgs(StrictBaseModel):
    command: str = Field(..., min_length=1, description="Shell command to execute inside the sandbox.")
    timeout_sec: int = Field(
        30,
        ge=1,
        le=120,
        description="Hard timeout in seconds (defaults to 30; maximum 120).",
    )


class HarborRunCommandArgs(RunCommandArgs):
    timeout_sec: int = Field(
        120,
        ge=1,
        le=300,
        description="Hard timeout in seconds (defaults to 120; use up to 300 for long builds or installs).",
    )


_TOOL_DESCRIPTIONS: dict[str, str] = {
    "read_file": "Read a file inside the repository with 1-based line numbers; use start_line/end_line for large files. Paths may be relative or absolute within the repository.",
    "write_file": "Create or overwrite a file inside the repository. Paths may be relative or absolute within the repository.",
    "edit_file": "Replace an exact unique substring (old_str) with new_str in an existing repository file. Paths may be relative or absolute within the repository.",
    "search": "Search for a literal substring across repository files, optionally filtered by filename glob.",
    "run_command": "Execute a shell command inside the isolated repository sandbox with a hard timeout.",
}


class ToolRegistry:
    def __init__(
        self,
        sandbox: SandboxBackend,
        repo_label: str = "/workspace",
        run_command_args_model: type[BaseModel] = RunCommandArgs,
    ) -> None:
        self.sandbox = sandbox
        self.repo_root = repo_label
        self._handlers: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[ToolResult]]]] = {
            "read_file": (ReadFileArgs, self._read_file),
            "write_file": (WriteFileArgs, self._write_file),
            "edit_file": (EditFileArgs, self._edit_file),
            "search": (SearchArgs, self._search),
            "run_command": (run_command_args_model, self._run_command),
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": _TOOL_DESCRIPTIONS[name],
                "parameters": model_cls.model_json_schema(),
            }
            for name, (model_cls, _) in self._handlers.items()
        ]

    async def execute(
        self,
        name: str,
        raw_args: Any,
        max_timeout_sec: int | None = None,
    ) -> ToolResult:
        if name not in self._handlers:
            return ToolResult(ok=False, output=f"Unknown tool '{name}'. Available: {list(self._handlers)}")
        if not isinstance(raw_args, dict):
            return ToolResult(ok=False, output=f"Invalid arguments for '{name}': expected a JSON object.")

        model_cls, handler = self._handlers[name]
        try:
            parsed = model_cls.model_validate(raw_args)
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolResult(ok=False, output=f"Invalid arguments for '{name}': {errors}")

        if name == "run_command" and max_timeout_sec is not None:
            timeout_sec = max(1, min(parsed.timeout_sec, int(max_timeout_sec)))
            parsed = model_cls.model_validate({**parsed.model_dump(), "timeout_sec": timeout_sec})

        try:
            return await handler(parsed)
        except Exception as exc:
            return ToolResult(ok=False, output=f"Tool '{name}' failed: {exc}")

    async def _read_file(self, args: ReadFileArgs) -> ToolResult:
        ok, out = await self.sandbox.read_file(args.path, args.start_line, args.end_line)
        return ToolResult(ok=ok, output=out)

    async def _write_file(self, args: WriteFileArgs) -> ToolResult:
        ok, out = await self.sandbox.write_file(args.path, args.content)
        return ToolResult(ok=ok, output=out)

    async def _edit_file(self, args: EditFileArgs) -> ToolResult:
        ok, out = await self.sandbox.edit_file(args.path, args.old_str, args.new_str)
        return ToolResult(ok=ok, output=out)

    async def _search(self, args: SearchArgs) -> ToolResult:
        ok, out = await self.sandbox.search(args.query, args.glob)
        return ToolResult(ok=ok, output=out)

    async def _run_command(self, args: RunCommandArgs) -> ToolResult:
        res = await self.sandbox.exec_command(args.command, timeout_sec=args.timeout_sec)
        prefix = f"[exit={res.exit_code} timed_out={res.timed_out}]"
        return ToolResult(ok=(res.exit_code == 0 and not res.timed_out), output=f"{prefix}\n{res.output}")
