from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class StopDecision:
    should_stop: bool
    status: str = "RUNNING"
    reason: str = ""


class BudgetManager:
    def __init__(
        self,
        max_steps: int = 30,
        max_cost_usd: float = 1.0,
        max_seconds: int = 600,
        max_identical_actions: int = 3,
        elapsed_seconds: float = 0.0,
    ) -> None:
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.max_seconds = max_seconds
        self.max_identical_actions = max_identical_actions

        self.steps_taken: int = 0
        self.total_cost_usd: float = 0.0
        self.start_monotonic: float = time.monotonic() - max(0.0, elapsed_seconds)
        self.action_hashes: list[str] = []

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_monotonic

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed_seconds)

    @staticmethod
    def hash_action(tool_name: str, arguments: dict[str, Any]) -> str:
        canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def record_step(self, cost_usd: float) -> None:
        self.steps_taken += 1
        self.total_cost_usd += cost_usd

    def record_action(self, tool_name: str, arguments: dict[str, Any]) -> StopDecision:
        h = self.hash_action(tool_name, arguments)
        self.action_hashes.append(h)

        # 1. Consecutive identical tool calls (e.g., X, X, X)
        n = self.max_identical_actions
        if len(self.action_hashes) >= n and len(set(self.action_hashes[-n:])) == 1:
            return StopDecision(
                should_stop=True,
                status="STOPPED_LOOP",
                reason=f"Loop detected: tool '{tool_name}' called with identical arguments {n} consecutive times.",
            )

        # 2. Tight 2-step oscillation (A, B, A, B, A, B)
        if len(self.action_hashes) >= 6:
            tail = self.action_hashes[-6:]
            if tail[0] == tail[2] == tail[4] and tail[1] == tail[3] == tail[5] and tail[0] != tail[1]:
                return StopDecision(
                    should_stop=True,
                    status="STOPPED_LOOP",
                    reason="Loop detected: repeated 2-step action cycle with no progress.",
                )

        return StopDecision(should_stop=False)

    def check_time_limit(self) -> StopDecision:
        if self.elapsed_seconds >= self.max_seconds:
            return StopDecision(
                should_stop=True,
                status="STOPPED_BUDGET",
                reason=f"Budget exhausted: elapsed time {self.elapsed_seconds:.1f}s >= limit {self.max_seconds}s.",
            )
        return StopDecision(should_stop=False)

    def check_limits(self) -> StopDecision:
        if self.steps_taken >= self.max_steps:
            return StopDecision(
                should_stop=True,
                status="STOPPED_BUDGET",
                reason=f"Budget exhausted: reached max_steps ({self.max_steps}).",
            )
        if self.total_cost_usd >= self.max_cost_usd:
            return StopDecision(
                should_stop=True,
                status="STOPPED_BUDGET",
                reason=f"Budget exhausted: total cost ${self.total_cost_usd:.4f} >= limit ${self.max_cost_usd:.4f}.",
            )
        return self.check_time_limit()
