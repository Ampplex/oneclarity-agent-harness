import shutil
from pathlib import Path
from typing import Any
import pytest

from app.context.manager import ContextManager
from app.core.agent_loop import AgentLoop
from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry


class WindowEnforcingMockProvider(BaseModelProvider):
    """Fails loudly if any prompt exceeds max_window_tokens or has orphaned tool messages."""

    def __init__(self, script: list[ModelResponse], max_window_tokens: int) -> None:
        self._script = script
        self._idx = 0
        self.max_window_tokens = max_window_tokens
        self.observed_token_counts: list[int] = []

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        # Assert valid tool_call <-> tool_result pairing after any compaction
        pending_ids: set[str] = set()
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                assert not pending_ids, f"Unresolved tool_calls before new assistant turn: {pending_ids}"
                pending_ids = {tc["id"] for tc in msg["tool_calls"]}
            elif role == "tool":
                tid = msg.get("tool_call_id")
                assert tid in pending_ids, f"Orphaned tool message detected: {tid}"
                pending_ids.remove(tid)
            else:
                assert not pending_ids, f"Non-tool message appeared while awaiting tool results: {pending_ids}"
        assert not pending_ids, f"Trailing unresolved tool_calls: {pending_ids}"

        est = ContextManager.estimate_tokens(messages, system_prompt, tools)
        self.observed_token_counts.append(est)
        assert est <= self.max_window_tokens, f"Context window overflow: {est} > {self.max_window_tokens}"

        resp = self._script[self._idx]
        self._idx += 1
        return resp


@pytest.mark.asyncio
async def test_context_management_compacts_overflow_and_finishes(tmp_path: Path):
    """Pass Test #4: raw history far exceeds context window, yet truncation + compaction finishes cleanly."""
    fixture_src = Path(__file__).resolve().parent.parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    # Create a large log file to inflate raw tool outputs far beyond our 1,500-token test window
    big_blob = "\n".join(f"log line {i}: " + ("x" * 120) for i in range(400))
    (work_repo / "big.log").write_text(big_blob, encoding="utf-8")

    script = [
        ModelResponse(tool_calls=[ToolCall("t1", "read_file", {"path": "big.log"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t2", "run_command", {"command": "cat big.log"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t3", "read_file", {"path": "csv_exporter.py"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(tool_calls=[ToolCall("t4", "read_file", {"path": "test_csv_exporter.py"})], usage=TokenUsage(200, 0, 20)),
        ModelResponse(
            tool_calls=[
                ToolCall(
                    "t5",
                    "edit_file",
                    {
                        "path": "csv_exporter.py",
                        "old_str": "for row in rows[:-1]:",
                        "new_str": "for row in rows:",
                    },
                )
            ],
            usage=TokenUsage(200, 0, 25),
        ),
        ModelResponse(text="Fixed the CSV bug.", usage=TokenUsage(200, 0, 15)),
    ]

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        ctx = ContextManager(
            max_context_tokens=1_500,
            trigger_ratio=0.70,
            keep_recent_groups=2,
            max_tool_output_chars=800,
        )
        provider = WindowEnforcingMockProvider(script, max_window_tokens=1_500)
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=provider,
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            context_manager=ctx,
            test_command="pytest -q",
        )

        summary = await loop.run("Fix the CSV last-row bug.")
        assert summary.status == "COMPLETED"
        assert summary.compactions >= 1

        events = await store.get_events(summary.run_id)
        assert any(e["event_type"] == "compaction" for e in events)
        # Raw untruncated big.log content must still exist in SQLite trace
        tool_events = [e for e in events if e["event_type"] == "tool_result"]
        assert any("log line 399" in e["payload_json"] for e in tool_events)
    finally:
        await sandbox.stop(remove=True)


