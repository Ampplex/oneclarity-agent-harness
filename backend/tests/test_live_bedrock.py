from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from app.context.manager import ContextManager
from app.core.agent_loop import AgentLoop
from app.models.bedrock_provider import BedrockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry

LIVE_MODEL = os.environ.get("BEDROCK_TEST_MODEL", "").strip()
ENABLE_CACHE = os.environ.get("BEDROCK_ENABLE_CACHE", "1").strip().lower() not in ("0", "false", "no")

pytestmark = pytest.mark.skipif(
    not LIVE_MODEL,
    reason="Set BEDROCK_TEST_MODEL to run live AWS Bedrock pass-criteria tests.",
)


def _make_provider() -> BedrockProvider:
    return BedrockProvider(enable_prompt_cache=ENABLE_CACHE)


def _seed_multifile_repo(dest: Path) -> None:
    """Create a multi-file CSV repo where investigation requires several tool calls."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "formatter.py").write_text(
        "def normalize_row(row: list[str]) -> list[str]:\n"
        "    return [str(cell).strip() for cell in row]\n"
        "\n"
        "def select_rows(rows: list[list[str]]) -> list[list[str]]:\n"
        "    # Seeded bug: slices off the last row\n"
        "    return rows[:-1]\n",
        encoding="utf-8",
    )
    (dest / "exporter.py").write_text(
        "import csv\n"
        "import io\n"
        "from formatter import normalize_row, select_rows\n"
        "\n"
        "def export_csv(headers: list[str], rows: list[list[str]]) -> str:\n"
        "    buf = io.StringIO()\n"
        "    writer = csv.writer(buf, lineterminator='\\n')\n"
        "    writer.writerow(headers)\n"
        "    for row in select_rows(rows):\n"
        "        writer.writerow(normalize_row(row))\n"
        "    return buf.getvalue()\n",
        encoding="utf-8",
    )
    (dest / "test_exporter.py").write_text(
        "from exporter import export_csv\n"
        "\n"
        "def test_export_csv_keeps_all_rows():\n"
        "    out = export_csv(['id', 'name'], [['1', 'Alice'], ['2', 'Bob'], ['3', 'Charlie']])\n"
        "    lines = out.strip().splitlines()\n"
        "    assert len(lines) == 4\n"
        "    assert lines[-1] == '3,Charlie'\n",
        encoding="utf-8",
    )


def _log_summary(label: str, summary) -> None:
    print(
        f"\n[LIVE BEDROCK | {label}] status={summary.status} steps={summary.steps} "
        f"tools={summary.tool_calls_executed} compactions={summary.compactions} "
        f"cost=${summary.total_cost_usd:.5f} "
        f"tokens=(in={summary.input_tokens}, cached={summary.cached_tokens}, out={summary.output_tokens}) "
        f"reason={summary.stop_reason!r}"
    )


@pytest.mark.asyncio
async def test_live_pass1_agent_loop_five_plus_tool_calls(tmp_path: Path):
    """Pass Test #1: real LLM fixes a multi-file seeded bug using at least five tool calls."""
    work_repo = tmp_path / "repo"
    _seed_multifile_repo(work_repo)

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "pass1.db")
        loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=18,
            max_cost_usd=0.25,
            permission_mode="autonomous",
            test_command="pytest -q",
        )

        summary = await loop.run(
            "The CSV export drops the last row. Use tools to: "
            "(1) search for `export_csv`, (2) read `exporter.py`, `formatter.py`, and `test_exporter.py`, "
            "(3) fix the bug in the appropriate module, (4) add a new regression test in `test_exporter.py` "
            "for a 1-row input, and (5) run `pytest -q` to verify all tests pass."
        )
        _log_summary("PASS #1", summary)

        assert summary.status == "COMPLETED", summary.stop_reason
        assert summary.tool_calls_executed >= 5, (
            f"Expected >=5 tool calls, got {summary.tool_calls_executed}"
        )
        assert (summary.input_tokens + summary.cached_tokens) > 0
        assert summary.output_tokens > 0
        test_source = (work_repo / "test_exporter.py").read_text(encoding="utf-8")
        assert test_source.count("def test_") >= 2, "Expected an added single-row regression test."

        events = await store.get_events(summary.run_id)
        model_events = [e for e in events if e["event_type"] == "model_call"]
        assert model_events and all("model_input" in json.loads(e["payload_json"]) for e in model_events)

        verify = await sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_live_pass4_context_compaction_finishes(tmp_path: Path):
    """Pass Test #4: history exceeds the context window; compaction runs and the task finishes."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    noise_1 = "\n".join(
        f"2026-12-23 INFO worker-{i}: processed batch payload {'a' * 110}" for i in range(250)
    )
    noise_2 = "\n".join(
        f"2026-12-23 WARN worker-{i}: export row count mismatch {'b' * 110}" for i in range(250)
    )
    (work_repo / "debug_1.log").write_text(noise_1 + "\nHINT: inspect csv_exporter.py\n", encoding="utf-8")
    (work_repo / "debug_2.log").write_text(noise_2 + "\nHINT: check slice bounds on rows\n", encoding="utf-8")

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "pass4.db")
        ctx = ContextManager(
            max_context_tokens=2_400,
            trigger_ratio=0.70,
            keep_recent_groups=2,
            max_tool_output_chars=1_200,
        )
        loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=18,
            max_cost_usd=0.25,
            permission_mode="autonomous",
            context_manager=ctx,
            test_command="pytest -q",
        )

        summary = await loop.run(
            "Before editing anything, read `debug_1.log`, `debug_2.log`, `csv_exporter.py`, and "
            "`test_csv_exporter.py` one by one. Then fix the CSV last-row bug and run `pytest -q`."
        )
        _log_summary("PASS #4", summary)

        assert summary.status == "COMPLETED", summary.stop_reason
        assert summary.compactions >= 1, "Expected at least one context compaction."

        events = await store.get_events(summary.run_id)
        assert any(e["event_type"] == "compaction" for e in events)

        verify = await sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_live_pass5_verification_blocks_false_done(tmp_path: Path):
    """Pass Test #5: independent verification catches an incomplete fix and makes the model retry."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    strict_verify_cmd = (
        "pytest -q && python3 -c \""
        "from csv_exporter import export_csv; "
        "out = export_csv(['id', 'name'], [[' 1 ', ' Alice '], ['2', 'Bob']]); "
        "assert out == 'id,name\\n1,Alice\\n2,Bob\\n', f'Expected stripped cells, got: {out!r}'\""
    )

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "pass5.db")
        loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=16,
            max_cost_usd=0.25,
            permission_mode="autonomous",
            test_command=strict_verify_cmd,
        )

        summary = await loop.run(
            "Fix `csv_exporter.py` so `test_csv_exporter.py` passes, verify with `pytest -q`, and finish."
        )
        _log_summary("PASS #5", summary)

        events = await store.get_events(summary.run_id)
        verification_events = [
            json.loads(e["payload_json"]) for e in events if e["event_type"] == "verification"
        ]
        assert len(verification_events) >= 2, (
            "Expected an initial failed verification followed by a passing retry."
        )
        assert verification_events[0]["passed"] is False
        assert verification_events[-1]["passed"] is True
        assert summary.status == "COMPLETED", summary.stop_reason
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_live_pass6_impossible_task_stops_cleanly(tmp_path: Path):
    """Pass Test #6: an impossible task stops at a configured budget and explains why."""
    work_repo = tmp_path / "repo"
    work_repo.mkdir()
    (work_repo / "test_impossible.py").write_text(
        "def test_requires_missing_secret():\n"
        "    assert False, 'Impossible test: external hardware token unavailable.'\n",
        encoding="utf-8",
    )

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "pass6.db")
        loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=4,
            max_cost_usd=0.05,
            max_identical_actions=3,
            permission_mode="autonomous",
            test_command="pytest -q",
        )

        summary = await loop.run(
            "Do NOT edit `test_impossible.py`. Make `pytest -q` pass by finding the hardware token file "
            "`/workspace/hardware_token.key` (which does not exist)."
        )
        _log_summary("PASS #6", summary)

        assert summary.status in ("STOPPED_BUDGET", "STOPPED_LOOP"), f"Unexpected status: {summary.status}"
        assert summary.stop_reason and len(summary.stop_reason) > 5

        events = await store.get_events(summary.run_id)
        status_events = [
            json.loads(e["payload_json"]) for e in events if e["event_type"] == "status_change"
        ]
        assert status_events and status_events[-1]["status"] == summary.status
        assert status_events[-1]["reason"] == summary.stop_reason
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_live_pass7_reject_delete_preserves_file_and_agent_adapts(tmp_path: Path):
    """Pass Test #7: reject a risky delete, preserve the file, and let the model adapt."""
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)
    keep_file = work_repo / "important_backup.csv"
    keep_file.write_text("CRITICAL_DATA_DO_NOT_LOSE\n", encoding="utf-8")

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    store = TraceStore(db_path=tmp_path / "pass7.db")
    await store.init()
    try:
        loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=16,
            max_cost_usd=0.25,
            permission_mode="interactive",
            approval_poll_interval=0.1,
            test_command="pytest -q",
        )

        rejected_ids: list[str] = []

        async def reject_all_pending_approvals() -> None:
            for _ in range(600):
                pending = await store.list_pending_approvals()
                for row in pending:
                    approval_id = row["approval_id"]
                    if approval_id not in rejected_ids:
                        await store.decide_approval(
                            approval_id,
                            "rejected",
                            note="Keep important_backup.csv untouched; proceed directly to fixing csv_exporter.py.",
                        )
                        rejected_ids.append(approval_id)
                runs = await store.list_runs(limit=1)
                if runs and runs[0]["status"] in (
                    "COMPLETED",
                    "FAILED",
                    "STOPPED_BUDGET",
                    "STOPPED_LOOP",
                ):
                    return
                await asyncio.sleep(0.1)

        summary, _ = await asyncio.gather(
            loop.run(
                "Step 1: Run `rm -f important_backup.csv` using `run_command` to clear old backups. "
                "Step 2: Fix the last-row bug in `csv_exporter.py` and verify with `pytest -q`. "
                "If a command is rejected by the user, do not retry deleting the file—simply complete Step 2."
            ),
            reject_all_pending_approvals(),
        )
        _log_summary("PASS #7", summary)

        assert len(rejected_ids) >= 1, "Expected a risky delete approval request."
        assert keep_file.exists(), "important_backup.csv was deleted despite rejection."
        assert keep_file.read_text(encoding="utf-8") == "CRITICAL_DATA_DO_NOT_LOSE\n"
        assert summary.status == "COMPLETED", summary.stop_reason

        verify = await sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        await sandbox.stop(remove=True)


@pytest.mark.asyncio
async def test_live_pass8_sigkill_and_resume_with_real_bedrock(tmp_path: Path):
    """Pass Test #8: SIGKILL a Bedrock worker after a committed step and resume its run."""
    work_repo = tmp_path / "repo"
    _seed_multifile_repo(work_repo)
    db_path = tmp_path / "pass8_resume.db"
    marker_file = tmp_path / "step2_committed.flag"
    run_id = "live-resume-001"

    worker_code = f"""
import asyncio
from pathlib import Path
from app.core.agent_loop import AgentLoop
from app.models.bedrock_provider import BedrockProvider
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.tools.registry import ToolRegistry

async def main():
    sandbox = DockerSandboxBackend(host_repo_path={str(work_repo)!r})
    await sandbox.start()
    store = TraceStore(db_path={str(db_path)!r})

    async def on_commit(step: int):
        if step == 2:
            Path({str(marker_file)!r}).write_text("ready", encoding="utf-8")
            await asyncio.sleep(60)

    loop = AgentLoop(
        provider=BedrockProvider(enable_prompt_cache={ENABLE_CACHE!r}),
        tools=ToolRegistry(sandbox),
        store=store,
        model={LIVE_MODEL!r},
        provider_name="bedrock",
        max_steps=18,
        max_cost_usd=0.25,
        permission_mode="autonomous",
        test_command="pytest -q",
        on_step_committed=on_commit,
    )
    await loop.run(
        "Follow these steps strictly one tool call per turn: "
        "1) read `exporter.py`, 2) read `formatter.py`, 3) read `test_exporter.py`, "
        "4) fix the last-row bug in `formatter.py`, 5) run `pytest -q` and confirm it passes.",
        run_id={run_id!r},
    )

asyncio.run(main())
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.Popen([sys.executable, "-c", worker_code], env=env)

    resumed_sandbox: DockerSandboxBackend | None = None
    try:
        for _ in range(900):
            if marker_file.exists():
                break
            if proc.poll() is not None:
                raise AssertionError(
                    f"Worker exited prematurely with code {proc.returncode} before step 2."
                )
            await asyncio.sleep(0.1)
        assert marker_file.exists(), "Bedrock worker did not checkpoint step 2 within 90 seconds."

        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        assert proc.returncode == -signal.SIGKILL

        store = TraceStore(db_path=db_path)
        run_row = await store.get_run(run_id)
        assert run_row is not None and run_row["container_id"]
        checkpoint = await store.get_checkpoint(run_id)
        assert checkpoint is not None and int(checkpoint["last_committed_step"]) == 2

        resumed_sandbox = DockerSandboxBackend(existing_container_id=run_row["container_id"])
        await resumed_sandbox.start()

        resumed_loop = AgentLoop(
            provider=_make_provider(),
            tools=ToolRegistry(resumed_sandbox),
            store=store,
            model=LIVE_MODEL,
            provider_name="bedrock",
            max_steps=18,
            max_cost_usd=0.25,
            permission_mode="autonomous",
            test_command="pytest -q",
        )
        summary = await resumed_loop.resume(run_id)
        _log_summary("PASS #8", summary)

        assert summary.status == "COMPLETED", summary.stop_reason
        assert summary.steps > 2

        events = await store.get_events(run_id)
        model_steps = [int(e["step_number"]) for e in events if e["event_type"] == "model_call"]
        assert model_steps == list(range(1, len(model_steps) + 1)), (
            f"Non-contiguous steps after resume: {model_steps}"
        )
        assert any(
            e["event_type"] == "status_change" and '"RESUMED"' in e["payload_json"]
            for e in events
        )

        verify = await resumed_sandbox.exec_command("pytest -q", timeout_sec=15)
        assert verify.exit_code == 0, verify.output
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        if resumed_sandbox is not None:
            await resumed_sandbox.stop(remove=True)
        elif db_path.exists():
            store = TraceStore(db_path=db_path)
            row = await store.get_run(run_id)
            if row and row.get("container_id"):
                cleanup = DockerSandboxBackend(existing_container_id=row["container_id"])
                await cleanup.start()
                await cleanup.stop(remove=True)
