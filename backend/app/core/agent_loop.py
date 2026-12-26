from __future__ import annotations
import asyncio
import copy
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.config import compute_cost_usd
from app.context.manager import ContextManager
from app.core.budget import BudgetManager, StopDecision
from app.core.permissions import PermissionPolicy
from app.models.base import BaseModelProvider
from app.persistence.db import TraceStore, utc_now
from app.tools.registry import ToolRegistry
from app.verification.verifier import Verifier

STATIC_SYSTEM_PROMPT = (
    "You are a concise, precise software engineering agent. "
    "Use tools to inspect the repository, strictly match all exact file paths, interfaces, "
    "and field names stated in the task, make minimal targeted edits, "
    "and verify every requirement end-to-end before finishing."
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
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0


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
        permission_mode: str = "interactive",
        approval_poll_interval: float = 0.2,
        approval_timeout_sec: float = 300.0,
        max_self_check_nudges: int = 0,
        warn_at_budget_ratio: float = 0.85,
        on_step_committed: Callable[[int], Awaitable[None]] | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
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
        self.permission_policy = PermissionPolicy(mode=permission_mode)
        self.approval_poll_interval = approval_poll_interval
        self.approval_timeout_sec = approval_timeout_sec
        if max_self_check_nudges < 0:
            raise ValueError("max_self_check_nudges must be non-negative.")
        if not 0 < warn_at_budget_ratio < 1:
            raise ValueError("warn_at_budget_ratio must be between 0 and 1.")
        self.max_self_check_nudges = max_self_check_nudges
        self.warn_at_budget_ratio = warn_at_budget_ratio
        self.on_step_committed = on_step_committed
        self.on_event = on_event

    async def _emit_event(
        self,
        run_id: str,
        step_number: int,
        event_type: str,
        payload: dict[str, Any],
        input_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
    ) -> int:
        event_id = await self.store.append_event(
            run_id=run_id,
            step_number=step_number,
            event_type=event_type,
            payload=payload,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
        if self.on_event is not None:
            await self.on_event(
                {
                    "event_id": event_id,
                    "run_id": run_id,
                    "step_number": step_number,
                    "event_type": event_type,
                    "payload_json": json.dumps(payload),
                    "input_tokens": input_tokens,
                    "cached_tokens": cached_tokens,
                    "output_tokens": output_tokens,
                    "cost_usd": cost_usd,
                    "latency_ms": latency_ms,
                    "created_at": utc_now(),
                }
            )
        return event_id

    async def _sync_live_controls(self, run_id: str, budget: BudgetManager) -> tuple[bool, str]:
        """Re-read live pause/stop state and updated budget limits from SQLite."""
        while True:
            row = await self.store.get_run(run_id)
            if not row:
                return True, "Run record deleted."
            budget.max_steps = int(row["max_steps"])
            budget.max_cost_usd = float(row["max_cost_usd"])
            budget.max_seconds = int(row["max_seconds"])

            status = row["status"]
            if status in ("STOP_REQUESTED", "STOPPED_USER"):
                return True, "Stopped by user."
            if status == "PAUSED":
                await asyncio.sleep(0.25)
                continue
            return False, ""

    async def _await_permission(
        self,
        run_id: str,
        step: int,
        tool_name: str,
        arguments: dict[str, Any],
        reason: str,
    ) -> tuple[bool, str]:
        approval_id = str(uuid.uuid4())
        await self.store.create_approval(
            approval_id=approval_id,
            run_id=run_id,
            step_number=step,
            tool_name=tool_name,
            arguments=arguments,
            reason=reason,
        )
        await self._emit_event(
            run_id=run_id,
            step_number=step,
            event_type="approval_req",
            payload={
                "approval_id": approval_id,
                "tool_name": tool_name,
                "arguments": arguments,
                "reason": reason,
            },
        )
        await self.store.update_status(run_id, "WAITING_APPROVAL")

        deadline = time.monotonic() + self.approval_timeout_sec
        while time.monotonic() < deadline:
            run_row = await self.store.get_run(run_id)
            if run_row and run_row["status"] in ("STOP_REQUESTED", "STOPPED_USER"):
                await self.store.decide_approval(approval_id, "rejected", note="Stopped by user.")
                await self._emit_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="approval_res",
                    payload={
                        "approval_id": approval_id,
                        "decision": "rejected",
                        "note": "Stopped by user.",
                    },
                )
                return False, "Stopped by user."

            row = await self.store.get_approval(approval_id)
            if row and row["decision"] in ("approved", "rejected"):
                approved = row["decision"] == "approved"
                await self._emit_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="approval_res",
                    payload={
                        "approval_id": approval_id,
                        "decision": row["decision"],
                        "note": row.get("note", ""),
                    },
                )
                await self.store.update_status(run_id, "RUNNING")
                return approved, row.get("note", "")
            await asyncio.sleep(self.approval_poll_interval)

        await self.store.decide_approval(approval_id, "rejected", note="Approval timed out.")
        await self._emit_event(
            run_id=run_id,
            step_number=step,
            event_type="approval_res",
            payload={
                "approval_id": approval_id,
                "decision": "rejected",
                "note": "Approval timed out.",
            },
        )
        await self.store.update_status(run_id, "RUNNING")
        return False, "Approval timed out."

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
        self_check_nudges_used: int,
        budget_warning_sent: bool,
        total_input_tokens: int,
        total_cached_tokens: int,
        total_output_tokens: int,
    ) -> RunSummary:
        await self._emit_event(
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
            elapsed_seconds=budget.elapsed_seconds,
            self_check_nudges_used=self_check_nudges_used,
            budget_warning_sent=budget_warning_sent,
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
            input_tokens=total_input_tokens,
            cached_tokens=total_cached_tokens,
            output_tokens=total_output_tokens,
        )

    async def run(self, task: str, run_id: str | None = None, create_record: bool = True) -> RunSummary:
        run_id = run_id or str(uuid.uuid4())
        await self.store.init()
        if create_record:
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
                permission_mode=self.permission_policy.mode,
                container_id=self.tools.sandbox.container_id,
            )

        budget = BudgetManager(
            max_steps=self.max_steps,
            max_cost_usd=self.max_cost_usd,
            max_seconds=self.max_seconds,
            max_identical_actions=self.max_identical_actions,
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        return await self._execute_loop(
            run_id=run_id,
            messages=messages,
            budget=budget,
            start_step=0,
            compactions=0,
            self_check_nudges_used=0,
            budget_warning_sent=False,
            tool_calls_executed=0,
            total_input_tokens=0,
            total_cached_tokens=0,
            total_output_tokens=0,
        )

    async def resume(self, run_id: str) -> RunSummary:
        await self.store.init()
        run_row = await self.store.get_run(run_id)
        if not run_row:
            raise ValueError(f"Run '{run_id}' not found.")
        checkpoint = await self.store.get_checkpoint(run_id)

        messages = (
            json.loads(checkpoint["messages_json"])
            if checkpoint
            else [{"role": "user", "content": run_row["task"]}]
        )
        start_step = int(checkpoint["last_committed_step"]) if checkpoint else 0
        compactions = int(checkpoint["compaction_cursor"]) if checkpoint else 0
        action_hashes = json.loads(checkpoint["action_hashes_json"]) if checkpoint else []
        elapsed_seconds = float(checkpoint["elapsed_seconds"]) if checkpoint else 0.0
        self_check_nudges_used = int(checkpoint["self_check_nudges_used"]) if checkpoint else 0
        budget_warning_sent = bool(checkpoint["budget_warning_sent"]) if checkpoint else False

        prior_events = await self.store.get_events(run_id)
        prior_tool_calls = sum(
            1
            for e in prior_events
            if e["event_type"] == "tool_result" and not json.loads(e["payload_json"]).get("rejected")
        )
        prior_in = sum(int(e["input_tokens"]) for e in prior_events)
        prior_cached = sum(int(e["cached_tokens"]) for e in prior_events)
        prior_out = sum(int(e["output_tokens"]) for e in prior_events)

        budget = BudgetManager(
            max_steps=int(run_row["max_steps"]),
            max_cost_usd=float(run_row["max_cost_usd"]),
            max_seconds=int(run_row["max_seconds"]),
            max_identical_actions=self.max_identical_actions,
            elapsed_seconds=elapsed_seconds,
        )
        budget.steps_taken = start_step
        budget.total_cost_usd = float(run_row["total_cost_usd"])
        budget.action_hashes = action_hashes

        if self.tools.sandbox.container_id and self.tools.sandbox.container_id != run_row.get("container_id"):
            await self.store.set_container_id(run_id, self.tools.sandbox.container_id)

        await self.store.update_status(run_id, "RUNNING")
        await self._emit_event(
            run_id=run_id,
            step_number=start_step,
            event_type="status_change",
            payload={"status": "RESUMED", "resumed_from_step": start_step},
        )
        return await self._execute_loop(
            run_id=run_id,
            messages=messages,
            budget=budget,
            start_step=start_step,
            compactions=compactions,
            self_check_nudges_used=self_check_nudges_used,
            budget_warning_sent=budget_warning_sent,
            tool_calls_executed=prior_tool_calls,
            total_input_tokens=prior_in,
            total_cached_tokens=prior_cached,
            total_output_tokens=prior_out,
        )

    async def _execute_loop(
        self,
        run_id: str,
        messages: list[dict[str, Any]],
        budget: BudgetManager,
        start_step: int,
        compactions: int,
        self_check_nudges_used: int,
        budget_warning_sent: bool,
        tool_calls_executed: int,
        total_input_tokens: int,
        total_cached_tokens: int,
        total_output_tokens: int,
    ) -> RunSummary:
        tool_schemas = self.tools.schemas()
        step = start_step

        while True:
            stopped, stop_reason = await self._sync_live_controls(run_id, budget)
            if stopped:
                return await self._finish(
                    run_id,
                    step,
                    "STOPPED_USER",
                    stop_reason,
                    stop_reason,
                    tool_calls_executed,
                    budget,
                    messages,
                    compactions,
                    self_check_nudges_used,
                    budget_warning_sent,
                    total_input_tokens,
                    total_cached_tokens,
                    total_output_tokens,
                )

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
                    self_check_nudges_used,
                    budget_warning_sent,
                    total_input_tokens,
                    total_cached_tokens,
                    total_output_tokens,
                )

            step += 1

            if (
                not budget_warning_sent
                and budget.max_steps >= 10
                and budget.max_seconds >= 60
                and (
                    budget.steps_taken
                    >= max(10, int(budget.max_steps * self.warn_at_budget_ratio))
                    or budget.elapsed_seconds
                    >= max(60, budget.max_seconds * self.warn_at_budget_ratio)
                )
            ):
                warning = (
                    "Your time or step budget is nearly exhausted. Finish the current change, "
                    "run the most relevant verification, and wrap up now."
                )
                messages.append({"role": "user", "content": warning})
                budget_warning_sent = True
                await self._emit_event(
                    run_id=run_id,
                    step_number=step,
                    event_type="budget_warning",
                    payload={"message": warning, "ratio": self.warn_at_budget_ratio},
                )

            use_masking = not self.provider.supports_prompt_caching(self.model)
            if use_masking:
                send_messages, masked_tool_outputs = self.context_manager.mask_stale_tool_outputs(messages)
            else:
                send_messages = copy.deepcopy(messages)
                masked_tool_outputs = 0

            outbound_tokens = self.context_manager.estimate_tokens(
                send_messages,
                system_prompt=STATIC_SYSTEM_PROMPT,
                tools=tool_schemas,
            )
            compaction = None
            if outbound_tokens > int(
                self.context_manager.max_context_tokens * self.context_manager.trigger_ratio
            ):
                messages, compaction = self.context_manager.maybe_compact(
                    messages,
                    system_prompt=STATIC_SYSTEM_PROMPT,
                    tools=tool_schemas,
                )
                if compaction is not None:
                    compactions += 1
                    await self._emit_event(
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
                    if use_masking:
                        send_messages, masked_tool_outputs = (
                            self.context_manager.mask_stale_tool_outputs(messages)
                        )
                    else:
                        send_messages = copy.deepcopy(messages)
                        masked_tool_outputs = 0

            model_input_snapshot = {
                "system_prompt": STATIC_SYSTEM_PROMPT,
                "messages": copy.deepcopy(send_messages),
            }
            response = await self.provider.generate(
                messages=send_messages,
                tools=tool_schemas,
                model=self.model,
                system_prompt=STATIC_SYSTEM_PROMPT,
            )

            step_cost = compute_cost_usd(self.model, response.usage)
            budget.record_step(step_cost)
            total_input_tokens += response.usage.input_tokens
            total_cached_tokens += response.usage.cached_tokens
            total_output_tokens += response.usage.output_tokens

            await self._emit_event(
                run_id=run_id,
                step_number=step,
                event_type="model_call",
                payload={
                    "model_input": model_input_snapshot,
                    "masked_tool_outputs": masked_tool_outputs,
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
                await self._emit_event(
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
                    if (
                        ver.skipped
                        and self_check_nudges_used < self.max_self_check_nudges
                        and budget.steps_taken < budget.max_steps
                        and budget.remaining_seconds() > 30
                        and budget.total_cost_usd < budget.max_cost_usd
                    ):
                        nudge = (
                            "No automated test suite was detected. Before finishing, run one "
                            "end-to-end check verifying your output matches every requirement in "
                            "the prompt, exits cleanly, and runs in reasonable time."
                        )
                        self_check_nudges_used += 1
                        messages.append({"role": "user", "content": nudge})
                        await self._emit_event(
                            run_id=run_id,
                            step_number=step,
                            event_type="self_check_nudge",
                            payload={"message": nudge, "used": self_check_nudges_used},
                        )
                        await self.store.save_checkpoint(
                            run_id,
                            step,
                            messages,
                            compaction_cursor=compactions,
                            action_hashes=budget.action_hashes,
                            elapsed_seconds=budget.elapsed_seconds,
                            self_check_nudges_used=self_check_nudges_used,
                            budget_warning_sent=budget_warning_sent,
                        )
                        if self.on_step_committed is not None:
                            await self.on_step_committed(step)
                        continue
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
                        self_check_nudges_used,
                        budget_warning_sent,
                        total_input_tokens,
                        total_cached_tokens,
                        total_output_tokens,
                    )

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
                    run_id,
                    step,
                    messages,
                    compaction_cursor=compactions,
                    action_hashes=budget.action_hashes,
                    elapsed_seconds=budget.elapsed_seconds,
                    self_check_nudges_used=self_check_nudges_used,
                    budget_warning_sent=budget_warning_sent,
                )
                if self.on_step_committed is not None:
                    await self.on_step_committed(step)
                continue

            # Execute requested tools + live controls + repeated-action loop guard + permission gate
            loop_stop = None
            user_stop_reason: str | None = None
            for tc in response.tool_calls:
                stopped, stop_reason = await self._sync_live_controls(run_id, budget)
                if stopped:
                    user_stop_reason = stop_reason
                    break

                action_check = budget.record_action(tc.name, tc.arguments)
                if action_check.should_stop:
                    loop_stop = action_check
                    break

                risk = self.permission_policy.assess(tc.name, tc.arguments)
                if risk.is_risky:
                    if self.permission_policy.mode == "interactive":
                        approved, note = await self._await_permission(
                            run_id, step, tc.name, tc.arguments, risk.reason
                        )
                        if not approved:
                            if note == "Stopped by user.":
                                user_stop_reason = note
                                break
                            rejection_msg = (
                                f"Permission REJECTED by user for {tc.name} ({risk.reason}). "
                                f"{('Note: ' + note + ' ') if note else ''}"
                                "The command was NOT executed. Adapt your approach safely without this action."
                            )
                            await self._emit_event(
                                run_id=run_id,
                                step_number=step,
                                event_type="tool_result",
                                payload={
                                    "tool_call_id": tc.id,
                                    "name": tc.name,
                                    "ok": False,
                                    "output": rejection_msg,
                                    "rejected": True,
                                },
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "name": tc.name,
                                    "content": rejection_msg,
                                }
                            )
                            continue
                    else:
                        await self._emit_event(
                            run_id=run_id,
                            step_number=step,
                            event_type="approval_res",
                            payload={
                                "tool_name": tc.name,
                                "decision": "auto_approved_autonomous",
                                "reason": risk.reason,
                            },
                        )

                mid_limit = budget.check_time_limit()
                if mid_limit.should_stop:
                    loop_stop = mid_limit
                    break

                max_timeout_sec = None
                if tc.name == "run_command":
                    remaining = budget.remaining_seconds()
                    clamp_sec = int(remaining) - 5
                    if clamp_sec < 5:
                        loop_stop = StopDecision(
                            should_stop=True,
                            status="STOPPED_BUDGET",
                            reason=(
                                "Budget exhausted: fewer than 10 seconds remain; "
                                "did not start another command."
                            ),
                        )
                        break
                    max_timeout_sec = clamp_sec

                if max_timeout_sec is None:
                    result = await self.tools.execute(tc.name, tc.arguments)
                else:
                    result = await self.tools.execute(
                        tc.name,
                        tc.arguments,
                        max_timeout_sec=max_timeout_sec,
                    )
                tool_calls_executed += 1

                await self._emit_event(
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

                if tc.name in ("edit_file", "write_file", "run_command") and result.ok:
                    try:
                        diff_text = await self.tools.sandbox.git_diff()
                        if diff_text is not None:
                            await self._emit_event(
                                run_id=run_id,
                                step_number=step,
                                event_type="diff_update",
                                payload={"diff": diff_text},
                            )
                    except Exception:
                        pass

                clipped_out, _ = self.context_manager.truncate_tool_output(result.output)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": clipped_out,
                    }
                )

            if user_stop_reason is not None:
                return await self._finish(
                    run_id,
                    step,
                    "STOPPED_USER",
                    user_stop_reason,
                    user_stop_reason,
                    tool_calls_executed,
                    budget,
                    messages,
                    compactions,
                    self_check_nudges_used,
                    budget_warning_sent,
                    total_input_tokens,
                    total_cached_tokens,
                    total_output_tokens,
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
                    self_check_nudges_used,
                    budget_warning_sent,
                    total_input_tokens,
                    total_cached_tokens,
                    total_output_tokens,
                )

            await self.store.save_checkpoint(
                run_id,
                step,
                messages,
                compaction_cursor=compactions,
                action_hashes=budget.action_hashes,
                elapsed_seconds=budget.elapsed_seconds,
                self_check_nudges_used=self_check_nudges_used,
                budget_warning_sent=budget_warning_sent,
            )
            if self.on_step_committed is not None:
                await self.on_step_committed(step)
