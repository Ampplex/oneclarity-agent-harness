from __future__ import annotations
from typing import Any
from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall


class ScriptedMockProvider(BaseModelProvider):
    def __init__(self, script: list[ModelResponse]) -> None:
        self._script = script
        self._index = 0

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        if self._index >= len(self._script):
            return ModelResponse(text="Mock script exhausted.", usage=TokenUsage(10, 0, 5))
        resp = self._script[self._index]
        self._index += 1
        return resp


def csv_bugfix_script() -> list[ModelResponse]:
    return [
        ModelResponse(
            tool_calls=[ToolCall("tc_1", "search", {"query": "export_csv"})],
            usage=TokenUsage(input_tokens=400, cached_tokens=0, output_tokens=20),
            latency_ms=45,
        ),
        ModelResponse(
            tool_calls=[ToolCall("tc_2", "read_file", {"path": "csv_exporter.py"})],
            usage=TokenUsage(input_tokens=120, cached_tokens=400, output_tokens=18),
            latency_ms=35,
        ),
        ModelResponse(
            tool_calls=[ToolCall("tc_3", "read_file", {"path": "test_csv_exporter.py"})],
            usage=TokenUsage(input_tokens=150, cached_tokens=520, output_tokens=18),
            latency_ms=32,
        ),
        ModelResponse(
            tool_calls=[ToolCall("tc_4", "run_command", {"command": "pytest -q"})],
            usage=TokenUsage(input_tokens=180, cached_tokens=670, output_tokens=15),
            latency_ms=40,
        ),
        # Deliberately malformed tool call (missing required 'new_str') to verify error recovery
        ModelResponse(
            tool_calls=[ToolCall("tc_5", "edit_file", {"path": "csv_exporter.py", "old_str": "rows[:-1]"})],
            usage=TokenUsage(input_tokens=210, cached_tokens=850, output_tokens=22),
            latency_ms=30,
        ),
        # Self-corrected edit_file call
        ModelResponse(
            tool_calls=[
                ToolCall(
                    "tc_6",
                    "edit_file",
                    {
                        "path": "csv_exporter.py",
                        "old_str": "for row in rows[:-1]:",
                        "new_str": "for row in rows:",
                    },
                )
            ],
            usage=TokenUsage(input_tokens=240, cached_tokens=1060, output_tokens=30),
            latency_ms=38,
        ),
        ModelResponse(
            tool_calls=[ToolCall("tc_7", "run_command", {"command": "pytest -q"})],
            usage=TokenUsage(input_tokens=190, cached_tokens=1300, output_tokens=15),
            latency_ms=35,
        ),
        ModelResponse(
            text="Fixed the off-by-one slice (`rows[:-1]` -> `rows`) in `csv_exporter.py`. All pytest checks pass.",
            usage=TokenUsage(input_tokens=200, cached_tokens=1490, output_tokens=28),
            latency_ms=30,
        ),
    ]
