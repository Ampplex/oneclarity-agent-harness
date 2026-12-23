from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RiskAssessment:
    is_risky: bool
    reason: str = ""


# High-risk shell command patterns that require human approval in interactive mode
_RISKY_CMD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(^|[;&|\s])rm\s+"), "File or directory deletion (`rm`)"),
    (re.compile(r"(^|[;&|\s])(unlink|shred|rmdir)\s+"), "Destructive file removal"),
    (re.compile(r"\bgit\s+(reset\s+--hard|clean\s+-[a-zA-Z]*f|checkout\s+--\s+\.)"), "Destructive git operation"),
    (re.compile(r"(^|[;&|\s])(chmod|chown|mkfs|dd|truncate)\s+"), "System or permission modification"),
    (re.compile(r"\b(curl|wget)\b.*\|\s*(sh|bash)"), "Piping remote script directly to shell"),
    (re.compile(r"\b(os\.remove|os\.unlink|shutil\.rmtree|Path\([^)]*\)\.unlink)\b"), "Programmatic file deletion"),
]


class PermissionPolicy:
    def __init__(self, mode: str = "interactive") -> None:
        if mode not in ("interactive", "autonomous"):
            raise ValueError(f"Unsupported permission_mode: {mode}")
        self.mode = mode

    def assess(self, tool_name: str, arguments: dict[str, Any]) -> RiskAssessment:
        if tool_name == "run_command":
            cmd = str(arguments.get("command", ""))
            for pattern, reason in _RISKY_CMD_PATTERNS:
                if pattern.search(cmd):
                    return RiskAssessment(is_risky=True, reason=reason)
        return RiskAssessment(is_risky=False)
