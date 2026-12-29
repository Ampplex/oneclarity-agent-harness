import json
import pytest

from app.models.anthropic_provider import AnthropicProvider
from app.models.openai_provider import OpenAIProvider
from app.sandbox.harbor_backend import HarborSandboxBackend


def test_provider_payload_formats_tool_calls():
    """Verify OpenAI and Anthropic message/tool formatters handle tool_calls and cache_control."""
    msgs = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "read_file", "arguments": {"path": "a.py"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "1: x = 1"},
    ]
    tools = [{"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]

    oa_msgs = OpenAIProvider._format_messages(msgs, "sys")
    assert oa_msgs[0]["role"] == "system"
    assert oa_msgs[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(oa_msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}

    an_msgs = AnthropicProvider._format_messages(msgs)
    an_tools = AnthropicProvider._format_tools(tools)
    assert an_msgs[1]["content"][0]["type"] == "tool_use"
    assert an_msgs[2]["role"] == "user" and an_msgs[2]["content"][0]["type"] == "tool_result"
    assert an_tools[-1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_harbor_adapter_supports_exec_and_file_operations():
    """Verify HarborSandboxBackend adapts Harbor's BaseEnvironment.exec cleanly."""
    class FakeExecResult:
        def __init__(self, rc: int, stdout: str, stderr: str = "") -> None:
            self.return_code = rc
            self.stdout = stdout
            self.stderr = stderr

    class FakeHarborEnv:
        async def exec(self, command: str, timeout_sec: int = 30):
            if "pwd" in command:
                return FakeExecResult(0, "/app\n")
            return FakeExecResult(0, '{"ok": true, "output": "1: hello"}')

    backend = HarborSandboxBackend(FakeHarborEnv())
    await backend.start()
    assert backend._workdir == "/app"
    ok, out = await backend.read_file("main.py")
    assert ok and "hello" in out
