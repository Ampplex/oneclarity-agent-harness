from __future__ import annotations
import uuid
from dataclasses import dataclass
from typing import Any
from app.models.base import BaseModelProvider
from app.persistence.db import TraceStore
from app.tools.registry import ToolRegistry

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
    final_message: str


class AgentLoop:
    def __init__(
        self,
        provider: BaseModelProvider,
        tools: ToolRegistry,
        store: TraceStore,
        model: str,
        provider_name: str = "mock",
        max_steps: int = 20,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.store = store
        self.model = model
        self.provider_name = provider_name
        self.max_steps = max_steps

    async def run(self, task: str, run_id: str | None = None) -> RunSummary:
        run_id = run_id or str(uuid.uuid4())
        await self.store.init()
        await self.store.create_run(
            run_id=run_id,
            task=task,
            repo_path=str(self.tools.repo_root),
            provider=self.provider_name,
            model=self.model,
            max_steps=self.max_steps,
        )

        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        tool_schemas = self.tools.schemas()
        tool_calls_executed = 0

        for step in range(1, self.max_steps + 1):
            response = await self.provider.generate(
                messages=messages,
                tools=tool_schemas,
                model=self.model,
                system_prompt=STATIC_SYSTEM_PROMPT,
            )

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
                latency_ms=response.latency_ms,
            )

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

            if not response.tool_calls:
                await self.store.save_checkpoint(run_id, step, messages)
                await self.store.update_status(run_id, "COMPLETED")
                return RunSummary(
                    run_id=run_id,
                    status="COMPLETED",
                    steps=step,
                    tool_calls_executed=tool_calls_executed,
                    final_message=response.text or "",
                )

            for tc in response.tool_calls:
                result = await self.tools.execute(tc.name, tc.arguments)
                tool_calls_executed += 1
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
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result.output,
                    }
                )

            await self.store.save_checkpoint(run_id, step, messages)

        await self.store.update_status(run_id, "STOPPED_BUDGET")
        return RunSummary(
            run_id=run_id,
            status="STOPPED_BUDGET",
            steps=self.max_steps,
            tool_calls_executed=tool_calls_executed,
            final_message="Stopped: max step budget reached.",
        )
