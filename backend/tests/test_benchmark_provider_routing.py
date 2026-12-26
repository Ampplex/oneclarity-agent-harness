from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.core.agent_loop import RunSummary
from app.models.anthropic_provider import AnthropicProvider
from app.models.base import BaseModelProvider
from app.models.bedrock_provider import BedrockProvider
from app.models.openai_provider import OpenAIProvider
from app.models.provider_adapter import create_provider

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "benchmarks" / "run_checkpointed_benchmark.py"
SHELL_RUNNER_PATH = REPO_ROOT / "benchmarks" / "run_benchmarks.sh"


def _load_checkpoint_runner():
    spec = importlib.util.spec_from_file_location("run_checkpointed_benchmark", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_harbor_agent(monkeypatch: pytest.MonkeyPatch):
    class StubBaseAgent:
        def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs):
            self.logs_dir = logs_dir
            self.model_name = model_name

    class StubBaseEnvironment:
        pass

    class StubAgentContext:
        pass

    stubs = {
        "harbor": (None, True),
        "harbor.agents": (None, True),
        "harbor.agents.base": ({"BaseAgent": StubBaseAgent}, False),
        "harbor.environments": (None, True),
        "harbor.environments.base": ({"BaseEnvironment": StubBaseEnvironment}, False),
        "harbor.models": (None, True),
        "harbor.models.agent": (None, True),
        "harbor.models.agent.context": ({"AgentContext": StubAgentContext}, False),
    }
    for name, (attributes, is_package) in stubs.items():
        module = ModuleType(name)
        if is_package:
            module.__path__ = []
        for attribute, value in (attributes or {}).items():
            setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "harbor_adapter_test_custom_agent",
        REPO_ROOT / "harbor_adapter" / "custom_agent.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_shell_runner(
    tmp_path: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
    env_file: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_path = tmp_path / "harbor-args.json"
    fake_harbor = bin_dir / "harbor"
    fake_harbor.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CAPTURE_PATH']).write_text(json.dumps({\n"
        "    'args': sys.argv[1:],\n"
        "    'openai_key_present': bool(os.environ.get('OPENAI_API_KEY')),\n"
        "    'anthropic_key_present': bool(os.environ.get('ANTHROPIC_API_KEY')),\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_harbor.chmod(0o755)

    env = os.environ.copy()
    for key in ("BENCHMARK_PROVIDER", "BENCHMARK_MODEL_ID", "MODEL", "BATCH_ID"):
        env.pop(key, None)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["CAPTURE_PATH"] = str(capture_path)
    env["SMOKE"] = "1"
    if model is not None:
        env["BENCHMARK_MODEL_ID"] = model
    if provider is not None:
        env["BENCHMARK_PROVIDER"] = provider
    if env_file is not None:
        env["HARNESS_ENV_FILE"] = str(env_file)

    result = subprocess.run(
        ["bash", str(SHELL_RUNNER_PATH), "oneclarity"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    captured = json.loads(capture_path.read_text(encoding="utf-8")) if capture_path.exists() else {}
    return result, captured


def test_run_benchmarks_shell_syntax_and_bedrock_default(tmp_path: Path):
    syntax = subprocess.run(
        ["bash", "-n", str(SHELL_RUNNER_PATH)],
        capture_output=True,
        text=True,
    )
    assert syntax.returncode == 0, syntax.stderr

    result, captured = _run_shell_runner(
        tmp_path,
        model="qwen.qwen3-coder-480b-a35b-v1:0",
    )
    assert result.returncode == 0, result.stderr
    args = captured["args"]
    assert isinstance(args, list)
    assert args[args.index("--model") + 1] == "bedrock/qwen.qwen3-coder-480b-a35b-v1:0"
    assert "batch=tb21_qwen3_coder_480b" in result.stdout


def test_run_benchmarks_uses_dotenv_and_explicit_model_provider(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BENCHMARK_PROVIDER=bedrock\n"
        'OPENAI_API_KEY="sk-test-openai"\n'
        "ANTHROPIC_API_KEY='sk-test-anthropic'\n",
        encoding="utf-8",
    )
    result, captured = _run_shell_runner(
        tmp_path,
        model="openai/gpt-4.1",
        env_file=env_file,
    )

    assert result.returncode == 0, result.stderr
    args = captured["args"]
    assert isinstance(args, list)
    assert args[args.index("--model") + 1] == "openai/gpt-4.1"
    assert args[args.index("--env-file") + 1] == str(env_file)
    assert captured["openai_key_present"] is True
    assert captured["anthropic_key_present"] is True
    assert "batch=tb21_openai_gpt_4_1" in result.stdout
    assert "sk-test-" not in result.stdout


def test_run_benchmarks_reads_provider_and_model_from_env_file(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BENCHMARK_PROVIDER=anthropic\n"
        "BENCHMARK_MODEL_ID=claude-sonnet-4-5-20250929\n",
        encoding="utf-8",
    )
    result, captured = _run_shell_runner(tmp_path, env_file=env_file)

    assert result.returncode == 0, result.stderr
    args = captured["args"]
    assert isinstance(args, list)
    assert args[args.index("--model") + 1] == "anthropic/claude-sonnet-4-5-20250929"


def test_checkpoint_runner_provider_model_normalization(monkeypatch: pytest.MonkeyPatch):
    runner = _load_checkpoint_runner()
    monkeypatch.delenv("BENCHMARK_PROVIDER", raising=False)
    assert runner.normalize_provider_and_model(
        "qwen.qwen3-coder-480b-a35b-v1:0"
    ) == (
        "bedrock",
        "qwen.qwen3-coder-480b-a35b-v1:0",
        "bedrock/qwen.qwen3-coder-480b-a35b-v1:0",
    )
    assert runner.normalize_provider_and_model(
        "bedrock/qwen.qwen3-coder-480b-a35b-v1:0",
        default_provider="openai",
    ) == (
        "bedrock",
        "qwen.qwen3-coder-480b-a35b-v1:0",
        "bedrock/qwen.qwen3-coder-480b-a35b-v1:0",
    )
    assert runner.normalize_provider_and_model("gpt-4.1", default_provider="OPENAI") == (
        "openai",
        "gpt-4.1",
        "openai/gpt-4.1",
    )
    assert runner.normalize_provider_and_model(
        "Anthropic/claude-sonnet-4-5-20250929",
        default_provider="bedrock",
    ) == (
        "anthropic",
        "claude-sonnet-4-5-20250929",
        "anthropic/claude-sonnet-4-5-20250929",
    )
    monkeypatch.setenv("BENCHMARK_PROVIDER", "openai")
    assert runner.normalize_provider_and_model("gpt-4.1") == (
        "openai",
        "gpt-4.1",
        "openai/gpt-4.1",
    )


def test_checkpoint_runner_rejects_invalid_provider_or_model():
    runner = _load_checkpoint_runner()
    with pytest.raises(ValueError, match="Unsupported provider"):
        runner.normalize_provider_and_model("unknown/model-x")
    with pytest.raises(ValueError, match="Model ID cannot be empty"):
        runner.normalize_provider_and_model("openai/")


def test_checkpoint_runner_build_command_and_preserve_bedrock_identity(tmp_path: Path):
    runner = _load_checkpoint_runner()
    args = argparse.Namespace(
        dataset="terminal-bench/terminal-bench-2-1",
        agent="harbor_adapter.custom_agent:OneClarityHarborAgent",
        provider="bedrock",
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        n_concurrent=1,
        jobs_dir=tmp_path,
        env_file=".env",
        setup_timeout_multiplier=None,
    )
    command = runner.build_command(args, ["terminal-bench/pypi-server"], "job-1")
    assert command[command.index("--model") + 1] == "bedrock/qwen.qwen3-coder-480b-a35b-v1:0"
    assert runner.checkpoint_identity_model(
        "bedrock",
        "qwen.qwen3-coder-480b-a35b-v1:0",
        "bedrock/qwen.qwen3-coder-480b-a35b-v1:0",
    ) == "qwen.qwen3-coder-480b-a35b-v1:0"

    args.provider = "openai"
    args.model = "gpt-4.1"
    command = runner.build_command(args, ["terminal-bench/pypi-server"], "job-2")
    assert command[command.index("--model") + 1] == "openai/gpt-4.1"
    assert runner.checkpoint_identity_model("openai", "gpt-4.1", "openai/gpt-4.1") == "openai/gpt-4.1"


def test_checkpoint_runner_loads_allowlisted_env_credentials_and_preserves_shell_values(
    tmp_path: Path,
):
    runner = _load_checkpoint_runner()
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# provider credentials\n"
        'export OPENAI_API_KEY="sk-openai-file"\n'
        "ANTHROPIC_API_KEY='sk-anthropic-file'\n"
        "BEDROCK_API_KEY=bedrock-file\n"
        "BENCHMARK_PROVIDER=anthropic\n"
        "UNRELATED_SECRET=do-not-copy\n",
        encoding="utf-8",
    )

    child_env = runner.build_subprocess_env(
        env_file,
        base_env={"ANTHROPIC_API_KEY": "sk-anthropic-shell", "OPENAI_API_KEY": ""},
    )
    assert child_env["OPENAI_API_KEY"] == "sk-openai-file"
    assert child_env["ANTHROPIC_API_KEY"] == "sk-anthropic-shell"
    assert child_env["BEDROCK_API_KEY"] == "bedrock-file"
    assert child_env["BENCHMARK_PROVIDER"] == "anthropic"
    assert "UNRELATED_SECRET" not in child_env

    with pytest.raises(FileNotFoundError):
        runner.build_subprocess_env(tmp_path / "missing.env", base_env={})


def test_harbor_adapter_provider_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    harbor_mod = _load_harbor_agent(monkeypatch)
    monkeypatch.setenv("BENCHMARK_PROVIDER", "OPENAI")
    agent = harbor_mod.OneClarityHarborAgent(logs_dir=tmp_path, model_name="gpt-4.1")
    assert agent._parse_provider_and_model() == ("openai", "gpt-4.1")

    agent = harbor_mod.OneClarityHarborAgent(
        logs_dir=tmp_path,
        model_name="anthropic/claude-sonnet-4-5-20250929",
    )
    assert agent._parse_provider_and_model() == (
        "anthropic",
        "claude-sonnet-4-5-20250929",
    )

    monkeypatch.delenv("BENCHMARK_PROVIDER")
    for model_name, expected in (
        ("qwen.qwen3-coder-480b-a35b-v1:0", ("bedrock", "qwen.qwen3-coder-480b-a35b-v1:0")),
        ("claude-sonnet-4-5-20250929", ("anthropic", "claude-sonnet-4-5-20250929")),
        ("gpt-4.1", ("openai", "gpt-4.1")),
        ("custom-model", ("mock", "custom-model")),
    ):
        agent = harbor_mod.OneClarityHarborAgent(logs_dir=tmp_path, model_name=model_name)
        assert agent._parse_provider_and_model() == expected


@pytest.mark.parametrize(
    ("provider_name", "provider_type", "kwargs"),
    [
        ("bedrock", BedrockProvider, {"bedrock_api_key": "test-bedrock-key"}),
        ("openai", OpenAIProvider, {"api_key": "test-openai-key"}),
        ("anthropic", AnthropicProvider, {"api_key": "test-anthropic-key"}),
    ],
)
def test_create_provider_returns_base_provider_implementation(
    provider_name: str,
    provider_type: type[BaseModelProvider],
    kwargs: dict[str, str],
):
    provider = create_provider(provider_name, **kwargs)
    assert isinstance(provider, BaseModelProvider)
    assert isinstance(provider, provider_type)


@pytest.mark.parametrize(
    ("model_name", "expected_provider", "expected_model"),
    [
        ("bedrock/qwen.qwen3-coder-480b-a35b-v1:0", "bedrock", "qwen.qwen3-coder-480b-a35b-v1:0"),
        ("openai/gpt-4.1", "openai", "gpt-4.1"),
        ("Anthropic/claude-sonnet-4-5-20250929", "anthropic", "claude-sonnet-4-5-20250929"),
    ],
)
@pytest.mark.asyncio
async def test_harbor_adapter_routes_provider_and_passes_raw_model_to_agent_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expected_provider: str,
    expected_model: str,
):
    harbor_mod = _load_harbor_agent(monkeypatch)
    captured: dict[str, object] = {}

    def fake_create_provider(name: str):
        captured["created_provider"] = name
        return object()

    class FakeHarborSandbox:
        def __init__(self, environment):
            self._workdir = "/app"
            self.container_id = None

        async def start(self) -> None:
            return None

    class SpyAgentLoop:
        def __init__(self, **kwargs):
            captured["loop_kwargs"] = kwargs

        async def run(self, task: str) -> RunSummary:
            captured["task"] = task
            return RunSummary(
                run_id="r-1",
                status="COMPLETED",
                steps=2,
                tool_calls_executed=1,
                total_cost_usd=0.12,
                stop_reason="Verification passed.",
                final_message="done",
                input_tokens=100,
                cached_tokens=40,
                output_tokens=25,
            )

    monkeypatch.setattr(harbor_mod, "create_provider", fake_create_provider)
    monkeypatch.setattr(harbor_mod, "HarborSandboxBackend", FakeHarborSandbox)
    monkeypatch.setattr(harbor_mod, "AgentLoop", SpyAgentLoop)

    agent = harbor_mod.OneClarityHarborAgent(logs_dir=tmp_path, model_name=model_name)
    context = SimpleNamespace(
        n_input_tokens=0,
        n_cache_tokens=0,
        n_output_tokens=0,
        cost_usd=0.0,
        metadata={},
    )
    await agent.run("Fix the bug", environment=object(), context=context)

    assert captured["created_provider"] == expected_provider
    loop_kwargs = captured["loop_kwargs"]
    assert isinstance(loop_kwargs, dict)
    assert loop_kwargs["provider_name"] == expected_provider
    assert loop_kwargs["model"] == expected_model
    assert context.n_input_tokens == 140
    assert context.n_cache_tokens == 40
    assert context.n_output_tokens == 25
    assert context.cost_usd == pytest.approx(0.12)


def _install_fake_httpx_client(monkeypatch: pytest.MonkeyPatch, module, payload: dict):
    calls: list[dict[str, object]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return payload

    class FakeAsyncClient:
        def __init__(self, *, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url: str, *, headers: dict, json: dict):
            calls.append({"url": url, "headers": headers, "json": json})
            return FakeResponse()

    monkeypatch.setattr(module.httpx, "AsyncClient", FakeAsyncClient)
    return calls


@pytest.mark.asyncio
async def test_openai_provider_normalizes_tokens_and_tool_calls(monkeypatch: pytest.MonkeyPatch):
    from app.models import openai_provider as module

    calls = _install_fake_httpx_client(
        monkeypatch,
        module,
        {
            "choices": [
                {
                    "message": {
                        "content": "Checking a file.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"app.py"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 180,
                "prompt_tokens_details": {"cached_tokens": 60},
                "completion_tokens": 22,
            },
        },
    )
    provider = OpenAIProvider(api_key="test-openai-key")
    response = await provider.generate(
        messages=[{"role": "user", "content": "Inspect app.py"}],
        tools=[{"name": "read_file", "parameters": {"type": "object"}}],
        model="gpt-4.1",
        system_prompt="System.",
    )

    assert response.text == "Checking a file."
    assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
        ("call_1", "read_file", {"path": "app.py"})
    ]
    assert response.usage.input_tokens == 120
    assert response.usage.cached_tokens == 60
    assert response.usage.output_tokens == 22
    assert calls[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert calls[0]["json"]["model"] == "gpt-4.1"


@pytest.mark.asyncio
async def test_anthropic_provider_normalizes_tokens_and_tool_calls(monkeypatch: pytest.MonkeyPatch):
    from app.models import anthropic_provider as module

    calls = _install_fake_httpx_client(
        monkeypatch,
        module,
        {
            "content": [
                {"type": "text", "text": "Checking a file."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "app.py"},
                },
            ],
            "usage": {
                "input_tokens": 100,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30,
                "output_tokens": 12,
            },
            "stop_reason": "tool_use",
        },
    )
    provider = AnthropicProvider(api_key="test-anthropic-key")
    response = await provider.generate(
        messages=[{"role": "user", "content": "Inspect app.py"}],
        tools=[{"name": "read_file", "parameters": {"type": "object"}}],
        model="claude-sonnet-4-5-20250929",
        system_prompt="System.",
    )

    assert response.text == "Checking a file."
    assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
        ("toolu_1", "read_file", {"path": "app.py"})
    ]
    assert response.usage.input_tokens == 120
    assert response.usage.cached_tokens == 30
    assert response.usage.output_tokens == 12
    assert calls[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert calls[0]["json"]["model"] == "claude-sonnet-4-5-20250929"


@pytest.mark.asyncio
async def test_bedrock_provider_normalizes_tokens_and_tool_calls(monkeypatch: pytest.MonkeyPatch):
    provider = BedrockProvider(enable_prompt_cache=False, bedrock_api_key="test-bedrock-key")

    async def fake_invoke(model, system_prompt, messages, tools, *, with_cache):
        return {
            "output": {
                "message": {
                    "content": [
                        {"text": "Checking a file."},
                        {
                            "toolUse": {
                                "toolUseId": "tu_1",
                                "name": "read_file",
                                "input": {"path": "app.py"},
                            }
                        },
                    ]
                }
            },
            "usage": {
                "inputTokens": 120,
                "cacheWriteInputTokens": 30,
                "cacheReadInputTokens": 50,
                "outputTokens": 20,
            },
            "stopReason": "tool_use",
        }

    monkeypatch.setattr(provider, "_invoke_with_retry", fake_invoke)
    response = await provider.generate(
        messages=[{"role": "user", "content": "Inspect app.py"}],
        tools=[],
        model="qwen.qwen3-coder-480b-a35b-v1:0",
        system_prompt="System.",
    )

    assert response.text == "Checking a file."
    assert [(call.id, call.name, call.arguments) for call in response.tool_calls] == [
        ("tu_1", "read_file", {"path": "app.py"})
    ]
    assert response.usage.input_tokens == 150
    assert response.usage.cached_tokens == 50
    assert response.usage.output_tokens == 20
