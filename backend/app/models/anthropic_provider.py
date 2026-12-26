from __future__ import annotations
import os
import time
from typing import Any
import httpx

from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall


class AnthropicProvider(BaseModelProvider):
    def supports_prompt_caching(self, model: str) -> bool:
        return True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 120.0,
        max_tokens: int = 4096,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")).rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens

    @staticmethod
    def _append_merged(out: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
        """Anthropic Messages API requires strict user/assistant alternation."""
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    @classmethod
    def _format_messages(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            role = msg["role"]
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc["arguments"],
                        }
                    )
                cls._append_merged(out, "assistant", blocks or [{"type": "text", "text": ""}])
                i += 1
            elif role == "tool":
                # Group consecutive tool results into a single Anthropic user message
                tool_blocks: list[dict[str, Any]] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    tool_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tm["tool_call_id"],
                            "content": str(tm.get("content", "")),
                        }
                    )
                    i += 1
                cls._append_merged(out, "user", tool_blocks)
            else:
                cls._append_merged(out, "user", [{"type": "text", "text": str(msg.get("content", ""))}])
                i += 1
        return out

    @staticmethod
    def _format_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted = [
            {
                "name": t["name"],
                "description": t.get("description", f"Execute {t['name']}."),
                "input_schema": t["parameters"],
            }
            for t in tools
        ]
        if formatted:
            formatted[-1]["cache_control"] = {"type": "ephemeral"}
        return formatted

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": self._format_tools(tools),
            "messages": self._format_messages(messages),
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(
                f"{self.base_url}/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = int((time.monotonic() - t0) * 1000)

        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                parsed_calls.append(
                    ToolCall(
                        id=block["id"],
                        name=block["name"],
                        arguments=block.get("input") if isinstance(block.get("input"), dict) else {},
                    )
                )

        usage_raw = data.get("usage") or {}
        uncached_in = int(usage_raw.get("input_tokens", 0)) + int(usage_raw.get("cache_creation_input_tokens", 0))
        cached_in = int(usage_raw.get("cache_read_input_tokens", 0))
        out_tokens = int(usage_raw.get("output_tokens", 0))

        return ModelResponse(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=parsed_calls,
            usage=TokenUsage(input_tokens=uncached_in, cached_tokens=cached_in, output_tokens=out_tokens),
            latency_ms=latency_ms,
            stop_reason=data.get("stop_reason") or "end_turn",
        )
