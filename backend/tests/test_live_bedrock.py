import os
import shutil
from pathlib import Path
import pytest

from app.config import compute_cost_usd
from app.core.agent_loop import AgentLoop
from app.models.anthropic_provider import AnthropicProvider
from app.models.base import TokenUsage
from app.models.bedrock_provider import BedrockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry

LIVE_MODEL = os.environ.get("BEDROCK_TEST_MODEL", "")


def test_bedrock_and_anthropic_merge_adjacent_user_messages():
    msgs = [
        {"role": "user", "content": "Original task"},
        {"role": "user", "content": "[COMPACTED EARLIER HISTORY]"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "name": "read_file", "arguments": {"path": "a.py"}}]},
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


@pytest.mark.skipif(not LIVE_MODEL, reason="Set BEDROCK_TEST_MODEL to run live Bedrock verification.")
@pytest.mark.asyncio
async def test_live_bedrock_fixes_seeded_csv_bug(tmp_path: Path):
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "live_trace.db")
        loop = AgentLoop(
            provider=BedrockProvider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=15,
            max_cost_usd=0.25,
            permission_mode="autonomous",
            test_command="pytest -q",
        )

        summary = await loop.run(
            "The CSV export drops the last row. Inspect the repo, find the bug, fix it, "
            "and verify the fix with pytest."
        )

        print(
            f"\n[LIVE BEDROCK] status={summary.status} steps={summary.steps} "
            f"tools={summary.tool_calls_executed} cost=${summary.total_cost_usd:.5f} "
            f"tokens=(in={summary.input_tokens}, cached={summary.cached_tokens}, out={summary.output_tokens})"
        )

        assert summary.status == "COMPLETED", summary.stop_reason
        verify = await sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        await sandbox.stop(remove=True)
