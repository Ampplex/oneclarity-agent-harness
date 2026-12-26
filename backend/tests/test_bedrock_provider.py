from __future__ import annotations

import httpx
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from app.config import compute_cost_usd
from app.models.anthropic_provider import AnthropicProvider
from app.models.base import TokenUsage
from app.models.bedrock_provider import BedrockProvider


@pytest.fixture(autouse=True)
def isolate_bedrock_credentials(monkeypatch):
    for key in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "BEDROCK_API_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.delenv("AWS_PROFILE", raising=False)


def test_bedrock_and_anthropic_merge_adjacent_user_messages():
    msgs = [
        {"role": "user", "content": "Original task"},
        {"role": "user", "content": "[COMPACTED EARLIER HISTORY]"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t1", "name": "read_file", "arguments": {"path": "a.py"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "name": "read_file", "content": "1: ok"},
        {"role": "user", "content": "Verification failed."},
    ]

    br_msgs = BedrockProvider._format_messages(msgs)
    assert [m["role"] for m in br_msgs] == ["user", "assistant", "user"]
    assert len(br_msgs[0]["content"]) == 2
    assert "toolResult" in br_msgs[2]["content"][0]
    assert "text" in br_msgs[2]["content"][1]

    an_msgs = AnthropicProvider._format_messages(msgs)
    assert [m["role"] for m in an_msgs] == ["user", "assistant", "user"]
    assert len(an_msgs[0]["content"]) == 2
    assert an_msgs[2]["content"][0]["type"] == "tool_result"
    assert an_msgs[2]["content"][1]["type"] == "text"

    tools = [{"name": "read_file", "description": "Read a file.", "parameters": {"type": "object"}}]
    br_tools = BedrockProvider._format_tools(tools, with_cache=True)
    assert br_tools["tools"][-1] == {"cachePoint": {"type": "default"}}


def test_bedrock_cross_region_pricing_lookup():
    usage = TokenUsage(input_tokens=1_000_000, cached_tokens=1_000_000, output_tokens=1_000_000)
    haiku_cost = compute_cost_usd("us.anthropic.claude-haiku-4-5-20251001-v1:0", usage)
    sonnet_cost = compute_cost_usd("global.anthropic.claude-sonnet-4-5-20250929-v1:0", usage)
    assert haiku_cost == pytest.approx(1.00 + 0.10 + 5.00)
    assert sonnet_cost == pytest.approx(3.00 + 0.30 + 15.00)


def test_mistral_large_3_pricing_uses_environment(monkeypatch):
    monkeypatch.setenv("MISTRAL_LARGE_3_INPUT_PER_M", "0.42")
    monkeypatch.setenv("MISTRAL_LARGE_3_CACHED_INPUT_PER_M", "0.21")
    monkeypatch.setenv("MISTRAL_LARGE_3_OUTPUT_PER_M", "1.26")
    usage = TokenUsage(input_tokens=1_000_000, cached_tokens=1_000_000, output_tokens=1_000_000)
    cost = compute_cost_usd("mistral.mistral-large-3-v1:0", usage)
    assert cost == pytest.approx(0.42 + 0.21 + 1.26)


def test_qwen3_coder_bedrock_pricing():
    usage = TokenUsage(input_tokens=1_000_000, cached_tokens=1_000_000, output_tokens=1_000_000)
    cost = compute_cost_usd("qwen.qwen3-coder-480b-a35b-v1:0", usage)
    assert cost == pytest.approx(0.45 + 0.45 + 1.80)


@pytest.mark.parametrize("key_env", ["BEDROCK_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"])
@pytest.mark.asyncio
async def test_bedrock_provider_uses_api_key_as_bearer_token(monkeypatch, key_env: str):
    monkeypatch.delenv("BEDROCK_API_KEY", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")
    monkeypatch.setenv("BEDROCK_API_KEY", "")
    monkeypatch.setenv(key_env, "test-bedrock-key")
    request: dict[str, object] = {}

    class FakeResponse:
        is_error = False

        def json(self):
            return {
                "output": {"message": {"content": [{"text": "hello"}]}},
                "usage": {"inputTokens": 2, "outputTokens": 1},
                "stopReason": "end_turn",
            }

    def fake_post(url, *, headers, json, timeout):
        request.update(url=url, headers=headers, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("app.models.bedrock_provider.httpx.post", fake_post)
    provider = BedrockProvider(enable_prompt_cache=False)
    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        system_prompt="Be helpful.",
    )

    assert provider.region_name == "us-west-2"
    assert request["headers"]["Authorization"] == "Bearer test-bedrock-key"
    assert request["url"] == (
        "https://bedrock-runtime.us-west-2.amazonaws.com/"
        "model/anthropic.claude-haiku-4-5-20251001-v1%3A0/converse"
    )
    assert "modelId" not in request["json"]
    assert result.text == "hello"
    assert result.usage.input_tokens == 2
    assert result.usage.output_tokens == 1


@pytest.mark.asyncio
async def test_bedrock_api_key_retries_without_rejected_cache_point(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")
    monkeypatch.setenv("BEDROCK_API_KEY", "")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bedrock-key")
    requests: list[dict[str, object]] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self.is_error = status_code >= 400
            self.payload = payload
            self.text = str(payload)

        def json(self):
            return self.payload

    responses = [
        FakeResponse(403, {"message": "The request did not allow prompt caching."}),
        FakeResponse(
            200,
            {
                "output": {"message": {"content": [{"text": "hello"}]}},
                "usage": {},
                "stopReason": "end_turn",
            },
        ),
    ]

    def fake_post(url, *, headers, json, timeout):
        requests.append(json)
        return responses.pop(0)

    monkeypatch.setattr("app.models.bedrock_provider.httpx.post", fake_post)
    provider = BedrockProvider()
    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        system_prompt="Be helpful.",
    )

    assert len(requests) == 2
    assert any("cachePoint" in block for block in requests[0]["system"])
    assert all("cachePoint" not in block for block in requests[1]["system"])
    assert provider.enable_prompt_cache is False
    assert result.text == "hello"


def test_bedrock_aws_iam_sentinel_uses_boto3_credentials(monkeypatch):
    monkeypatch.setenv("BEDROCK_API_KEY", "aws-iam")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    client = object()
    session_options: dict[str, object] = {}

    class FakeSession:
        def client(self, service_name: str):
            assert service_name == "bedrock-runtime"
            return client

    def fake_session(**kwargs):
        session_options.update(kwargs)
        return FakeSession()

    monkeypatch.setattr("app.models.bedrock_provider.boto3.Session", fake_session)
    provider = BedrockProvider()

    assert provider.bedrock_api_key is None
    assert provider._client is client
    assert session_options == {"region_name": "us-west-2"}


@pytest.mark.asyncio
async def test_bedrock_environment_api_key_overrides_aws_iam_credentials(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("BEDROCK_API_KEY", "test-bedrock-key")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bearer-token")

    class FakeResponse:
        is_error = False

        def json(self):
            return {
                "output": {"message": {"content": [{"text": "ok"}]}},
                "usage": {},
                "stopReason": "end_turn",
            }

    request: dict[str, object] = {}

    def fake_post(url, *, headers, json, timeout):
        request.update(url=url, headers=headers, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("app.models.bedrock_provider.httpx.post", fake_post)
    monkeypatch.setattr(
        "app.models.bedrock_provider.boto3.Session",
        lambda **kwargs: pytest.fail("Configured BEDROCK_API_KEY should use bearer authentication."),
    )

    provider = BedrockProvider(enable_prompt_cache=False)
    response = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert provider.bedrock_api_key == "test-bedrock-key"
    assert request["headers"]["Authorization"] == "Bearer test-bedrock-key"
    assert response.text == "ok"


@pytest.mark.asyncio
async def test_bedrock_provider_retries_throttling(monkeypatch):
    provider = BedrockProvider(enable_prompt_cache=False)
    provider.max_retries = 2
    provider.retry_base_seconds = 0.001
    provider.retry_max_seconds = 0.002
    calls = 0

    def throttled(**kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ClientError(
                {"Error": {"Code": "ThrottlingException", "Message": "throttled"}},
                "Converse",
            )
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "stopReason": "end_turn",
        }

    provider._client = type("Client", (), {})()
    provider._client.converse = throttled
    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="mistral.mistral-large-3-test",
        system_prompt="Be helpful.",
    )

    assert calls == 3
    assert result.text == "ok"


@pytest.mark.parametrize(
    "error_code",
    [
        "TooManyRequestsException",
        "RequestTimeout",
        "RequestTimeoutException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "InternalServerException",
        "429",
        "503",
    ],
)
@pytest.mark.asyncio
async def test_bedrock_provider_retries_transient_service_errors(
    monkeypatch, error_code: str
):
    provider = BedrockProvider(enable_prompt_cache=False)
    provider.max_retries = 1
    provider.retry_base_seconds = 0.001
    provider.retry_max_seconds = 0.001
    calls = 0

    def intermittent_failure(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ClientError(
                {"Error": {"Code": error_code, "Message": "transient"}},
                "Converse",
            )
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {},
            "stopReason": "end_turn",
        }

    async def no_wait(delay: float) -> None:
        return None

    provider._client = type("Client", (), {})()
    provider._client.converse = intermittent_failure
    monkeypatch.setattr("app.models.bedrock_provider.asyncio.sleep", no_wait)

    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert calls == 2
    assert result.text == "ok"


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
@pytest.mark.asyncio
async def test_bedrock_api_key_retries_httpx_transport_errors(
    monkeypatch, error_type: type[httpx.TransportError]
):
    monkeypatch.setenv("BEDROCK_API_KEY", "test-bedrock-key")
    provider = BedrockProvider(enable_prompt_cache=False)
    provider.max_retries = 1
    provider.retry_base_seconds = 0.001
    provider.retry_max_seconds = 0.001
    calls = 0

    class FakeResponse:
        is_error = False

        def json(self):
            return {
                "output": {"message": {"content": [{"text": "ok"}]}},
                "usage": {},
                "stopReason": "end_turn",
            }

    def intermittent_failure(url, *, headers, json, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error_type("temporary connection failure")
        return FakeResponse()

    async def no_wait(delay: float) -> None:
        return None

    monkeypatch.setattr("app.models.bedrock_provider.httpx.post", intermittent_failure)
    monkeypatch.setattr("app.models.bedrock_provider.asyncio.sleep", no_wait)

    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert calls == 2
    assert result.text == "ok"


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
@pytest.mark.asyncio
async def test_bedrock_api_key_retries_transient_http_status(
    monkeypatch, status_code: int
):
    monkeypatch.setenv("BEDROCK_API_KEY", "test-bedrock-key")
    provider = BedrockProvider(enable_prompt_cache=False)
    provider.max_retries = 1
    provider.retry_base_seconds = 0.001
    provider.retry_max_seconds = 0.001
    calls = 0

    class FakeResponse:
        def __init__(self, status_code: int):
            self.status_code = status_code
            self.is_error = status_code >= 400
            self.text = "transient error"

        def json(self):
            if self.is_error:
                return {}
            return {
                "output": {"message": {"content": [{"text": "ok"}]}},
                "usage": {},
                "stopReason": "end_turn",
            }

    def intermittent_failure(url, *, headers, json, timeout):
        nonlocal calls
        calls += 1
        return FakeResponse(status_code if calls == 1 else 200)

    async def no_wait(delay: float) -> None:
        return None

    monkeypatch.setattr("app.models.bedrock_provider.httpx.post", intermittent_failure)
    monkeypatch.setattr("app.models.bedrock_provider.asyncio.sleep", no_wait)

    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert calls == 2
    assert result.text == "ok"


@pytest.mark.asyncio
async def test_bedrock_provider_retries_transient_transport_with_exponential_backoff(monkeypatch):
    provider = BedrockProvider(enable_prompt_cache=False)
    provider.max_retries = 4
    provider.retry_base_seconds = 2.0
    provider.retry_max_seconds = 16.0
    calls = 0
    delays: list[float] = []

    def intermittent_failure(**kwargs):
        nonlocal calls
        calls += 1
        if calls < 5:
            raise EndpointConnectionError(endpoint_url="https://bedrock.example")
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {},
            "stopReason": "end_turn",
        }

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    provider._client = type("Client", (), {})()
    provider._client.converse = intermittent_failure
    monkeypatch.setattr("app.models.bedrock_provider.asyncio.sleep", record_sleep)
    monkeypatch.setattr("app.models.bedrock_provider.random.random", lambda: 0.5)

    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert result.text == "ok"
    assert calls == 5
    assert delays == [2.0, 4.0, 8.0, 16.0]


@pytest.mark.asyncio
async def test_bedrock_provider_fails_fast_for_non_transient_errors():
    provider = BedrockProvider(enable_prompt_cache=False)
    calls = 0

    def access_denied(**kwargs):
        nonlocal calls
        calls += 1
        raise ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
            "Converse",
        )

    provider._client = type("Client", (), {})()
    provider._client.converse = access_denied

    with pytest.raises(ClientError, match="denied"):
        await provider.generate(
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            model="qwen.qwen3-coder-480b-a35b-v1:0",
            system_prompt="Be helpful.",
        )

    assert calls == 1


@pytest.mark.asyncio
async def test_qwen_skips_unsupported_prompt_cache(monkeypatch):
    provider = BedrockProvider(enable_prompt_cache=True)
    requests: list[dict] = []

    def converse(**kwargs):
        requests.append(kwargs)
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {},
            "stopReason": "end_turn",
        }

    provider._client = type("Client", (), {})()
    provider._client.converse = converse
    result = await provider.generate(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="Be helpful.",
    )

    assert result.text == "ok"
    assert requests
    assert all(
        "cachePoint" not in block
        for request in requests
        for block in request["system"]
    )
    assert provider.enable_prompt_cache is True
