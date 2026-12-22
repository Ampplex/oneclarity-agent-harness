from __future__ import annotations
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Awaitable
from pydantic import BaseModel, Field, ValidationError


@dataclass
class ToolResult:
    ok: bool
    output: str


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to file inside the repository.")
    start_line: int = Field(1, ge=1, description="1-based start line.")
    end_line: int | None = Field(None, ge=1, description="Optional 1-based end line.")


class WriteFileArgs(BaseModel):
    path: str = Field(..., description="Relative path for the file to create or overwrite.")
    content: str = Field(..., description="Full file content.")


class EditFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to the file to edit.")
    old_str: str = Field(..., min_length=1, description="Exact unique substring to replace.")
    new_str: str = Field(..., description="Replacement string.")


class SearchArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Literal substring to search across repo files.")
    glob: str = Field("*", description="Optional filename glob pattern.")


class RunCommandArgs(BaseModel):
    command: str = Field(..., min_length=1, description="Shell command to run in the repository.")
    timeout_sec: int = Field(30, ge=1, le=300, description="Hard timeout in seconds.")


class ToolRegistry:
    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self._handlers: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[ToolResult]]]] = {
            "read_file": (ReadFileArgs, self._read_file),
            "write_file": (WriteFileArgs, self._write_file),
            "edit_file": (EditFileArgs, self._edit_file),
            "search": (SearchArgs, self._search),
            "run_command": (RunCommandArgs, self._run_command),
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "parameters": model_cls.model_json_schema(),
            }
            for name, (model_cls, _) in self._handlers.items()
        ]

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.repo_root / rel_path).resolve()
        if not target.is_relative_to(self.repo_root):
            raise ValueError(f"Path '{rel_path}' escapes repository root.")
        return target

    async def execute(self, name: str, raw_args: dict[str, Any]) -> ToolResult:
        if name not in self._handlers:
            return ToolResult(ok=False, output=f"Unknown tool '{name}'. Available: {list(self._handlers)}")

        model_cls, handler = self._handlers[name]
        try:
            parsed = model_cls.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(ok=False, output=f"Invalid arguments for '{name}': {exc}")

        try:
            return await handler(parsed)
        except Exception as exc:
            return ToolResult(ok=False, output=f"Tool '{name}' failed: {exc}")

    async def _read_file(self, args: ReadFileArgs) -> ToolResult:
        target = self._safe_path(args.path)
        if not target.is_file():
            return ToolResult(ok=False, output=f"File not found: {args.path}")
        lines = target.read_text(encoding="utf-8").splitlines()
        start = args.start_line - 1
        end = args.end_line if args.end_line is not None else len(lines)
        numbered = [f"{i + 1}: {line}" for i, line in enumerate(lines[start:end], start=start)]
        return ToolResult(ok=True, output="\n".join(numbered))

    async def _write_file(self, args: WriteFileArgs) -> ToolResult:
        target = self._safe_path(args.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return ToolResult(ok=True, output=f"Wrote {len(args.content)} bytes to {args.path}")

    async def _edit_file(self, args: EditFileArgs) -> ToolResult:
        target = self._safe_path(args.path)
        if not target.is_file():
            return ToolResult(ok=False, output=f"File not found: {args.path}")
        content = target.read_text(encoding="utf-8")
        count = content.count(args.old_str)
        if count == 0:
            return ToolResult(ok=False, output=f"old_str not found in {args.path}.")
        if count > 1:
            return ToolResult(ok=False, output=f"old_str matched {count} times in {args.path}; provide more context.")
        target.write_text(content.replace(args.old_str, args.new_str, 1), encoding="utf-8")
        return ToolResult(ok=True, output=f"Edited {args.path} successfully.")

    async def _search(self, args: SearchArgs) -> ToolResult:
        matches: list[str] = []
        for path in sorted(self.repo_root.rglob(args.glob)):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            try:
                for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    if args.query in line:
                        rel = path.relative_to(self.repo_root)
                        matches.append(f"{rel}:{lineno}: {line.strip()}")
            except UnicodeDecodeError:
                continue
        return ToolResult(ok=True, output="\n".join(matches) if matches else "No matches found.")

    async def _run_command(self, args: RunCommandArgs) -> ToolResult:
        proc = await asyncio.create_subprocess_shell(
            args.command,
            cwd=str(self.repo_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=args.timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return ToolResult(ok=False, output=f"Command timed out after {args.timeout_sec}s.")
        text = stdout.decode("utf-8", errors="replace").strip()
        return ToolResult(ok=(proc.returncode == 0), output=f"[exit={proc.returncode}]\n{text}")
