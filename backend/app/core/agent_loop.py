from __future__ import annotations
import uuid
from dataclasses import dataclass
from typing import Any

from app.config import compute_cost_usd
from app.context.manager import ContextManager
from app.core.budget import BudgetManager
from app.models.base import BaseModelProvider
from app.persistence.db import TraceStore
from app.tools.registry import ToolRegistry
from app.verification.verifier import Verifier

STATIC_SYSTEM_PROMPT = (
    "You are a concise, precise software engineering agent. "
    "Use tools to inspect the repository, reproduce issues, make minimal targeted edits, "
    "and verify your changes with tests before finishing."
)


@dataclass
class RunSummary:
    run_id: str
    status: str
    steps: int
    tool_calls_executed: int
    total_cost_usd: float
    stop_reason: str
    final_message: str
    compactions: int = 0


class AgentLoop:
    def __init__(
        self,
        provider: BaseModelProvider,
        tools: ToolRegistry,
        store: TraceStore,
        model: str,
        provider_name: str = "mock",
        max_steps: int = 20,
        max_cost_usd: float = 1.0,
        max_seconds: int = 600,
        max_identical_actions: int = 3,
        context_manager: ContextManager | None = None,
        verifier: Verifier | None = None,
        test_command: str | None = None,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.store = store
        self.model = model
        self.provider_name = provider_name
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.max_seconds = max_seconds
        self.max_identical_actions = max_identical_actions
        self.context_manager = context_manager or ContextManager()
        self.verifier = verifier or Verifier(test_command=test_command)

    async def _finish(
        self,
        run_id: str,
        step: int,
        status: str,
        reason: str,
        final_message: str,
        tool_calls_executed: int,
        budget: BudgetManager,
        messages: list[dict[str, Any]],
        compactions: int,
    ) -> RunSummary:
        await self.store.append_event(
            run_id=run_id,
            step_number=step,
            event_type="status_change",
            payload={"status": status, "reason": reason},
        )
        await self.store.save_checkpoint(
            run_id,
            step,
            messages,
            compaction_cursor=compactions,
            action_hashes=budget.action_hashes,
        )
        await self.store.update_run_progress(run_id, budget.total_cost_usd, status=status)
        return RunSummary(
            run_id=run_id,
            status=status,
            steps=budget.steps_taken,
            tool_calls_executed=tool_calls_executed,
            total_cost_usd=budget.total_cost_usd,
            stop_reason=reason,
            final_message=final_message,
            compactions=compactions,
        )

    async def run(self, task: str, run_id: str | None = None) -> RunSummary:
        run_id = run_id or str(uuid.uuid4())
        await self.store.init()
        await self.store.create_run(
            run_id=run_id,
            task=task,
            repo_path=str(self.tools.repo_root),
            provider=self.provider_name,
            model=self.model,
            test_command=self.verifier.test_command,
            max_steps=self.max_steps,
            max_cost_usd=self.max_cost_usd,
            max_seconds=self.max_seconds,
        )

        budget = BudgetManager(
            max_steps=self.max_steps,
            max_cost_usd=self.max_cost_usd,
            max_seconds=self.max_seconds,
            max_identical_actions=self.max_identical_actions,
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        tool_schemas = self.tools.schemas()
        tool_calls_executed = 0
        compactions = 0
        step = 0

        while True:
            limit_check = budget.check_limits()
            if limit_check.should_stop:
                return await self._finish(
                    run_id,
                    step,
                    limit_check.status,
                    limit_check.reason,
                    limit_check.reason,
                    tool_calls_executed,
                    budget,
                    messages,
                    compactions,
                )

            step += 1

            # Compact context only if approaching window limit (keeps KV cache hot otherwise)
            messages, compaction = self.context_manager.maybe_compact(
                messages,
                system_prompt=STATIC_SYSTEM_PROMPT,
                tools=tool_schemas,
            )
            if compaction is not None:
                compactions += 1
                await self.store.append_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="compaction",
                    payload={
                        "before_tokens": compaction.before_tokens,
                        "after_tokens": compaction.after_tokens,
                        "turns_compacted": compaction.turns_compacted,
                        "summary_preview": compaction.summary_preview,
                    },
                )

            response = await self.provider.generate(
                messages=messages,
                tools=tool_schemas,
                model=self.model,
                system_prompt=STATIC_SYSTEM_PROMPT,
            )

            step_cost = compute_cost_usd(self.model, response.usage)
            budget.record_step(step_cost)

            await self.store.append_event(
                run_id=run_id,
                step_number=step,
                event_type="model_call",
                payload={
                    "text": response.text,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ],
                },
                input_tokens=response.usage.input_tokens,
                cached_tokens=response.usage.cached_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=step_cost,
                latency_ms=response.latency_ms,
            )
            await self.store.update_run_progress(run_id, budget.total_cost_usd)

            messages.append(
                {
                    "role": "assistant",
                    "content": response.text or "",
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ],
                }
            )

            # Model claims done -> run independent verification gate before accepting COMPLETED
            if not response.tool_calls:
                ver = await self.verifier.verify(self.tools.sandbox)
                await self.store.append_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="verification",
                    payload={
                        "passed": ver.passed,
                        "skipped": ver.skipped,
                        "command": ver.command,
                        "exit_code": ver.exit_code,
                        "output": ver.output,
                    },
                )
                if ver.passed:
                    return await self._finish(
                        run_id,
                        step,
                        "COMPLETED",
                        "Verification passed." if not ver.skipped else "Completed (no tests detected).",
                        response.text or "",
                        tool_calls_executed,
                        budget,
                        messages,
                        compactions,
                    )

                # Block false "done" and feed verification failure back into the loop
                ver_out, _ = self.context_manager.truncate_tool_output(ver.output)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Verification failed (`{ver.command}` exited with code {ver.exit_code}). "
                            f"You cannot finish until tests pass. Output:\n{ver_out}"
                        ),
                    }
                )
                await self.store.save_checkpoint(
                    run_id, step, messages, compaction_cursor=compactions, action_hashes=budget.action_hashes
                )
                continue

            # Execute requested tools + check repeated-action loop guard
            loop_stop = None
            for tc in response.tool_calls:
                action_check = budget.record_action(tc.name, tc.arguments)
                if action_check.should_stop:
                    loop_stop = action_check
                    break

                result = await self.tools.execute(tc.name, tc.arguments)
                tool_calls_executed += 1

                # Save full raw output to SQLite; put truncated output in LLM context
                await self.store.append_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="tool_result",
                    payload={
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "ok": result.ok,
                        "output": result.output,
                    },
                )

                clipped_out, _ = self.context_manager.truncate_tool_output(result.output)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": clipped_out,
                    }
                )

            if loop_stop is not None:
                return await self._finish(
                    run_id,
                    step,
                    loop_stop.status,
                    loop_stop.reason,
                    loop_stop.reason,
                    tool_calls_executed,
                    budget,
                    messages,
                    compactions,
                )

            await self.store.save_checkpoint(
                run_id, step, messages, compaction_cursor=compactions, action_hashes=budget.action_hashes
            )
