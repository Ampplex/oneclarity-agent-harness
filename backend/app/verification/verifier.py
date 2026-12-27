from __future__ import annotations
from dataclasses import dataclass
from app.sandbox.base import SandboxBackend


@dataclass
class VerificationResult:
    passed: bool
    command: str | None
    exit_code: int
    output: str
    skipped: bool = False


class Verifier:
    def __init__(
        self,
        test_command: str | None = None,
        timeout_sec: int = 60,
        auto_detect: bool = True,
    ) -> None:
        self.test_command = test_command
        self.timeout_sec = timeout_sec
        self.auto_detect = auto_detect

    async def _detect_command(self, sandbox: SandboxBackend) -> str | None:
        if self.test_command:
            return self.test_command
        if not self.auto_detect:
            return None

        py_check = await sandbox.exec_command(
            "find . -maxdepth 4 "
            "\\( -name 'test_*.py' -o -name '*_test.py' \\) "
            "-not -path '*/.git/*' -not -path '*/.venv/*' -not -path '*/node_modules/*' "
            "2>/dev/null | head -n 1",
            timeout_sec=5,
        )
        if py_check.exit_code == 0 and py_check.output.strip():
            return "python3 -m pytest -q"

        node_check = await sandbox.exec_command(
            "command -v npm >/dev/null 2>&1 && command -v node >/dev/null 2>&1 "
            "&& test -f package.json "
            "&& node -e \"const p = require('./package.json'); "
            "process.exit(p.scripts && p.scripts.test ? 0 : 1)\"",
            timeout_sec=5,
        )
        if node_check.exit_code == 0:
            return "npm test"

        return None

    async def verify(self, sandbox: SandboxBackend) -> VerificationResult:
        cmd = await self._detect_command(sandbox)
        if not cmd:
            return VerificationResult(
                passed=True,
                command=None,
                exit_code=0,
                output="No test command configured or auto-detected.",
                skipped=True,
            )

        res = await sandbox.exec_command(cmd, timeout_sec=self.timeout_sec)
        return VerificationResult(
            passed=(res.exit_code == 0 and not res.timed_out),
            command=cmd,
            exit_code=res.exit_code,
            output=res.output,
            skipped=False,
        )
