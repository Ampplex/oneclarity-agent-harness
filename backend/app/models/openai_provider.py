from __future__ import annotations
import json
import os
import time
from typing import Any
import httpx

from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall


class OpenAIProvider(BaseModelProvider):
    def supports_prompt_caching(self, model: str) -> bool:
        return True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_sec = timeout_sec

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("tool_calls"):
                out.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"]),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                out.append({"role": role, "content": str(msg.get("content", ""))})
        return out

    @staticmethod
    def _format_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", f"Execute {t['name']}."),
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages, system_prompt),
            "tools": self._format_tools(tools),
            "tool_choice": "auto",
            "temperature": 0.0,
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = int((time.monotonic() - t0) * 1000)

        choice = data["choices"][0]
        msg = choice["message"]
        parsed_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            raw_args = tc["function"].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw_malformed_json": raw_args}  # Passed to Pydantic so model gets readable error
            parsed_calls.append(ToolCall(id=tc["id"], name=tc["function"]["name"], arguments=args))

        usage_raw = data.get("usage") or {}
        prompt_total = int(usage_raw.get("prompt_tokens", 0))
        cached = int((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        uncached_input = max(0, prompt_total - cached)
        output_tokens = int(usage_raw.get("completion_tokens", 0))

        return ModelResponse(
            text=msg.get("content"),
            tool_calls=parsed_calls,
            usage=TokenUsage(input_tokens=uncached_input, cached_tokens=cached, output_tokens=output_tokens),
            latency_ms=latency_ms,
            stop_reason=choice.get("finish_reason") or "stop",
        )
