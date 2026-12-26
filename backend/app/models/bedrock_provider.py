from __future__ import annotations
import asyncio
import os
import random
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import boto3
import httpx
from dotenv import load_dotenv
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall


class BedrockProvider(BaseModelProvider):
    def __init__(
        self,
        region_name: str | None = None,
        profile_name: str | None = None,
        max_tokens: int = 4096,
        enable_prompt_cache: bool = True,
        bedrock_api_key: str | None = None,
    ) -> None:
        module_parents = Path(__file__).resolve().parents
        if len(module_parents) > 3:
            load_dotenv(module_parents[3] / ".env")
        self.region_name = (
            region_name
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-west-2"
        )
        self.profile_name = profile_name or os.environ.get("AWS_PROFILE")
        self.max_tokens = max_tokens
        self.enable_prompt_cache = enable_prompt_cache
        explicit_api_key = (bedrock_api_key or "").strip()
        configured_api_key = os.environ.get("BEDROCK_API_KEY", "").strip()
        has_iam_configuration = bool(
            (os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
            or self.profile_name
        )
        if explicit_api_key and explicit_api_key.lower() != "aws-iam":
            self.bedrock_api_key = explicit_api_key
        elif configured_api_key and configured_api_key.lower() != "aws-iam":
            self.bedrock_api_key = configured_api_key
        elif explicit_api_key.lower() == "aws-iam" or has_iam_configuration:
            self.bedrock_api_key = None
        else:
            self.bedrock_api_key = next(
                (
                    value.strip()
                    for value in (os.environ.get("AWS_BEARER_TOKEN_BEDROCK"),)
                    if value and value.strip().lower() != "aws-iam"
                ),
                None,
            )
        self.max_retries = int(os.environ.get("BEDROCK_MAX_RETRIES", "4"))
        self.retry_base_seconds = float(os.environ.get("BEDROCK_RETRY_BASE_SECONDS", "2.0"))
        self.retry_max_seconds = float(os.environ.get("BEDROCK_RETRY_MAX_SECONDS", "16.0"))

        self._client = None
        if not self.bedrock_api_key:
            session_kwargs: dict[str, Any] = {"region_name": self.region_name}
            if self.profile_name:
                session_kwargs["profile_name"] = self.profile_name
            session = boto3.Session(**session_kwargs)
            self._client = session.client("bedrock-runtime")

    def supports_prompt_caching(self, model: str) -> bool:
        return self.enable_prompt_cache and "qwen" not in model.lower()

    @staticmethod
    def _append_merged(out: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
        """Bedrock Converse requires strict user/assistant alternation; merge adjacent same-role turns."""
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
                text = str(msg.get("content") or "").strip()
                if text:
                    blocks.append({"text": text})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "toolUse": {
                                "toolUseId": tc["id"],
                                "name": tc["name"],
                                "input": tc["arguments"] if isinstance(tc["arguments"], dict) else {},
                            }
                        }
                    )
                if not blocks:
                    blocks.append({"text": "(empty)"})
                cls._append_merged(out, "assistant", blocks)
                i += 1
            elif role == "tool":
                tool_blocks: list[dict[str, Any]] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    content_text = str(tm.get("content") or "") or "(empty output)"
                    tool_blocks.append(
                        {
                            "toolResult": {
                                "toolUseId": tm["tool_call_id"],
                                "content": [{"text": content_text}],
                            }
                        }
                    )
                    i += 1
                cls._append_merged(out, "user", tool_blocks)
            else:
                text = str(msg.get("content") or "") or "(empty)"
                cls._append_merged(out, "user", [{"text": text}])
                i += 1
        return out

    @staticmethod
    def _format_tools(tools: list[dict[str, Any]], with_cache: bool) -> dict[str, Any]:
        tool_list: list[dict[str, Any]] = [
            {
                "toolSpec": {
                    "name": t["name"],
                    "description": t.get("description", f"Execute {t['name']}."),
                    "inputSchema": {"json": t["parameters"]},
                }
            }
            for t in tools
        ]
        if with_cache and tool_list:
            tool_list.append({"cachePoint": {"type": "default"}})
        return {"tools": tool_list}

    def _invoke_converse(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        with_cache: bool,
    ) -> dict[str, Any]:
        system_blocks: list[dict[str, Any]] = [{"text": system_prompt}]
        if with_cache:
            system_blocks.append({"cachePoint": {"type": "default"}})

        kwargs: dict[str, Any] = {
            "modelId": model,
            "system": system_blocks,
            "messages": self._format_messages(messages),
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
                "temperature": 0.0,
            },
        }
        if tools:
            kwargs["toolConfig"] = self._format_tools(tools, with_cache=with_cache)

        if self.bedrock_api_key:
            return self._invoke_with_api_key(model, kwargs)

        if self._client is None:
            raise RuntimeError("Bedrock client is not initialized.")
        return self._client.converse(**kwargs)

    def _invoke_with_api_key(self, model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        url = (
            f"https://bedrock-runtime.{self.region_name}.amazonaws.com/"
            f"model/{quote(model, safe='')}/converse"
        )
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {self.bedrock_api_key}",
                "Content-Type": "application/json",
            },
            json={key: value for key, value in kwargs.items() if key != "modelId"},
            timeout=120.0,
        )
        try:
            data = response.json()
        except ValueError:
            data = None

        if response.is_error:
            details = data.get("Error", data) if isinstance(data, dict) else {}
            error_code = str(
                details.get("code")
                or details.get("Code")
                or details.get("__type")
                or f"HTTP{response.status_code}"
            )
            error_code = error_code.rsplit("#", 1)[-1].rsplit(":", 1)[-1]
            error_message = str(
                details.get("message")
                or details.get("Message")
                or response.text
                or f"Bedrock returned HTTP {response.status_code}."
            )
            raise ClientError(
                {"Error": {"Code": error_code, "Message": error_message}},
                "Converse",
            )

        if not isinstance(data, dict):
            raise ValueError("Bedrock Converse returned a non-JSON response.")
        return data

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        t0 = time.monotonic()
        with_cache = self.supports_prompt_caching(model)
        try:
            data = await self._invoke_with_retry(
                model,
                system_prompt,
                messages,
                tools,
                with_cache=with_cache,
            )
        except ClientError as exc:
            err_code = str(exc.response.get("Error", {}).get("Code", ""))
            err_msg = str(exc)
            if with_cache and (
                any(
                    phrase in err_msg.lower()
                    for phrase in ("cachepoint", "cache point", "prompt cach")
                )
                or err_code == "ValidationException"
            ):
                self.enable_prompt_cache = False
                with_cache = False
                data = await self._invoke_with_retry(
                    model,
                    system_prompt,
                    messages,
                    tools,
                    with_cache=False,
                )
            else:
                raise
        latency_ms = int((time.monotonic() - t0) * 1000)

        output_msg = data.get("output", {}).get("message", {})
        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []

        for block in output_msg.get("content", []):
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                parsed_calls.append(
                    ToolCall(
                        id=tu["toolUseId"],
                        name=tu["name"],
                        arguments=tu.get("input") if isinstance(tu.get("input"), dict) else {},
                    )
                )

        usage_raw = data.get("usage") or {}
        uncached_in = int(usage_raw.get("inputTokens", 0)) + int(usage_raw.get("cacheWriteInputTokens", 0))
        cached_in = int(usage_raw.get("cacheReadInputTokens", 0))
        out_tokens = int(usage_raw.get("outputTokens", 0))

        return ModelResponse(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=parsed_calls,
            usage=TokenUsage(input_tokens=uncached_in, cached_tokens=cached_in, output_tokens=out_tokens),
            latency_ms=latency_ms,
            stop_reason=data.get("stopReason") or "end_turn",
        )

    async def _invoke_with_retry(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        with_cache: bool,
    ) -> dict[str, Any]:
        retryable_transport_errors = (
            EndpointConnectionError,
            ConnectTimeoutError,
            ReadTimeoutError,
            ConnectionClosedError,
            httpx.TransportError,
            TimeoutError,
        )
        retryable_error_codes = {
            "ThrottlingException",
            "TooManyRequestsException",
            "RequestTimeout",
            "RequestTimeoutException",
            "ModelTimeoutException",
            "ServiceUnavailableException",
            "InternalServerException",
            "429",
            "500",
            "502",
            "503",
            "504",
            "HTTP429",
            "HTTP500",
            "HTTP502",
            "HTTP503",
            "HTTP504",
        }
        last_exc: ClientError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await asyncio.to_thread(
                    self._invoke_converse,
                    model,
                    system_prompt,
                    messages,
                    tools,
                    with_cache,
                )
            except retryable_transport_errors:
                if attempt >= self.max_retries:
                    raise
                base = min(self.retry_base_seconds * (2**attempt), self.retry_max_seconds)
                await asyncio.sleep(base * (0.75 + random.random() * 0.5))
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", "")).rsplit("#", 1)[-1]
                if code not in retryable_error_codes or attempt >= self.max_retries:
                    raise
                last_exc = exc
                base = min(self.retry_base_seconds * (2**attempt), self.retry_max_seconds)
                await asyncio.sleep(base * (0.75 + random.random() * 0.5))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Bedrock retry loop exited without a response.")
