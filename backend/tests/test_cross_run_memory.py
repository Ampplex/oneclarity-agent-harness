from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.agent_loop import STATIC_SYSTEM_PROMPT, AgentLoop
from app.main import create_app
from app.memory.store import (
    TfidfNgramScorer,
    _changed_code_fragments,
    build_fts_query,
    derive_repo_key,
    distill_run_memory,
    format_memory_block,
    retrieve_repo_memories,
)
from app.models.base import ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider
from app.persistence.db import TraceStore
from app.sandbox.base import CommandResult, SandboxBackend
from app.tools.registry import ToolRegistry
from app.verification.verifier import Verifier


class MemoryTestSandbox(SandboxBackend):
    def __init__(self, test_exit_code: int = 0) -> None:
        self.test_exit_code = test_exit_code

    @property
    def container_id(self) -> str | None:
        return None

    async def start(self) -> None:
        return None

    async def stop(self, remove: bool = False) -> None:
        return None

    async def exec_command(self, command: str, timeout_sec: int = 30) -> CommandResult:
        if "pytest" in command:
            return CommandResult(self.test_exit_code, "1 passed" if self.test_exit_code == 0 else "1 failed")
        return CommandResult(0, "")

    async def read_file(
        self, rel_path: str, start_line: int = 1, end_line: int | None = None
    ) -> tuple[bool, str]:
        return True, "def export_csv(rows): return rows\n"

    async def write_file(self, rel_path: str, content: str) -> tuple[bool, str]:
        return True, f"Wrote {rel_path}"

    async def edit_file(self, rel_path: str, old_str: str, new_str: str) -> tuple[bool, str]:
        return True, f"Edited {rel_path}"

    async def search(self, query: str, glob: str = "*") -> tuple[bool, str]:
        return True, "exporter.py:1"

    async def git_diff(self) -> str:
        return ""


def test_derive_repo_key_uses_normalized_git_remote_or_resolved_path(tmp_path: Path) -> None:
    plain_dir = tmp_path / "plain_repo"
    plain_dir.mkdir()
    assert derive_repo_key(str(plain_dir)) == str(plain_dir.resolve())

    git_dir = tmp_path / "git_repo"
    git_dir.mkdir()
    subprocess.run(["git", "init"], cwd=git_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "git@github.com:OneClarity/Demo-Repo.git"],
        cwd=git_dir,
        check=True,
        capture_output=True,
    )
    assert derive_repo_key(str(git_dir)) == "git:github.com/oneclarity/demo-repo"


def test_tfidf_ngram_scorer_catches_morphological_variants() -> None:
    scorer = TfidfNgramScorer()
    docs = [
        "Fixed csv_exporter.py off-by-one slice in row serialization.",
        "Updated authentication JWT token refresh middleware.",
    ]
    scores = scorer.score("Fix exporting rows in csv", docs)
    assert scores[0] > scores[1]
    assert scores[0] > 0.05


def test_edit_fact_skips_unchanged_line_when_new_lines_are_added() -> None:
    old_text = "from csv_exporter import export_csv\n\ndef test_existing():\n    pass"
    new_text = old_text + "\n\n\ndef test_added():\n    pass"
    assert _changed_code_fragments(old_text, new_text) is None


def test_edit_fact_preserves_snake_case_identifiers() -> None:
    old_text = "for row in csv_rows[:-1]:  # drops last row\n    writer.writerow(row)"
    new_text = "for row in csv_rows:\n    writer.writerow(row)"
    assert _changed_code_fragments(old_text, new_text) == ("csv_rows[:-1]", "csv_rows")


def test_distill_deduplicates_edit_facts_before_three_item_cap() -> None:
    events = [
        {
            "event_type": "model_call",
            "payload_json": json.dumps(
                {
                    "tool_calls": [
                        {
                            "id": "t1",
                            "name": "edit_file",
                            "arguments": {"path": "a.py", "old_str": "x", "new_str": "x\ny"},
                        },
                        {
                            "id": "t2",
                            "name": "edit_file",
                            "arguments": {"path": "a.py", "old_str": "x", "new_str": "x\nz"},
                        },
                        {
                            "id": "t3",
                            "name": "edit_file",
                            "arguments": {"path": "a.py", "old_str": "x", "new_str": "x\nw"},
                        },
                        {
                            "id": "t4",
                            "name": "edit_file",
                            "arguments": {"path": "b.py", "old_str": "v1", "new_str": "v2"},
                        },
                    ]
                }
            ),
        },
        {
            "event_type": "tool_result",
            "payload_json": json.dumps({"tool_call_id": "t1", "name": "edit_file", "ok": True}),
        },
        {
            "event_type": "tool_result",
            "payload_json": json.dumps({"tool_call_id": "t2", "name": "edit_file", "ok": True}),
        },
        {
            "event_type": "tool_result",
            "payload_json": json.dumps({"tool_call_id": "t3", "name": "edit_file", "ok": True}),
        },
        {
            "event_type": "tool_result",
            "payload_json": json.dumps({"tool_call_id": "t4", "name": "edit_file", "ok": True}),
        },
        {
            "event_type": "verification",
            "payload_json": json.dumps(
                {
                    "passed": True,
                    "skipped": False,
                    "command": "pytest -q",
                    "output": "1 passed",
                }
            ),
        },
    ]

    mem = distill_run_memory(
        run_id="r-dedup",
        repo_key="/repos/app",
        task="Update a.py and b.py",
        events=events,
        status="COMPLETED",
        stop_reason="Verification passed.",
        final_message="Perfect! All done.",
    )

    assert mem is not None
    assert "edited a.py" in mem.summary
    assert "b.py: `v1` -> `v2`" in mem.summary
    assert mem.summary.count("edited a.py") == 1
    assert "Perfect!" not in mem.summary


@pytest.mark.asyncio
async def test_cross_run_memory_saves_verified_fix_and_recalls_at_step_zero(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "mem.db")
    sandbox = MemoryTestSandbox(test_exit_code=0)

    # Run 1 edits exporter.py and passes pytest verification
    run1_provider = ScriptedMockProvider(
        [
            ModelResponse(
                text="Editing exporter.py to fix off-by-one bug.",
                tool_calls=[
                    ToolCall(
                        "tc1",
                        "edit_file",
                        {
                            "path": "exporter.py",
                            "old_str": " for row in rows[:-1]: # Seeded bug: drops the last row\n writer.writerow(row)",
                            "new_str": " for row in rows:\n writer.writerow(row)",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=100, output_tokens=30),
            ),
            ModelResponse(
                text="Perfect! Everything is already fixed and passing!",
                tool_calls=[],
                usage=TokenUsage(input_tokens=120, output_tokens=20),
            ),
        ]
    )
    loop1 = AgentLoop(
        provider=run1_provider,
        tools=ToolRegistry(sandbox),
        store=store,
        model="mock-v1",
        verifier=Verifier(test_command="python3 -m pytest -q"),
        enable_memory=True,
        repo_key="/demo_repos/seeded_repo",
    )
    summary1 = await loop1.run("Fix the CSV export bug that drops the last row.")
    assert summary1.status == "COMPLETED"

    events1 = await store.get_events(summary1.run_id)
    saved_events = [e for e in events1 if e["event_type"] == "memory_saved"]
    assert len(saved_events) == 1
    saved_payload = json.loads(saved_events[0]["payload_json"])
    assert saved_payload["outcome"] == "verified_fix"
    assert saved_payload["test_command"] == "python3 -m pytest -q"
    assert saved_payload["files_touched"] == ["exporter.py"]
    assert "Perfect!" not in saved_payload["summary"]
    assert "`rows[:-1]` -> `rows`" in saved_payload["summary"]

    # Run 2 on the same repo recalls Run 1 at step 0 without changing STATIC_SYSTEM_PROMPT
    run2_provider = ScriptedMockProvider(
        [
            ModelResponse(
                text="Handled empty CSV rows.",
                tool_calls=[],
                usage=TokenUsage(input_tokens=140, output_tokens=20),
            )
        ]
    )
    loop2 = AgentLoop(
        provider=run2_provider,
        tools=ToolRegistry(sandbox),
        store=store,
        model="mock-v1",
        verifier=Verifier(test_command="python3 -m pytest -q"),
        enable_memory=True,
        repo_key="/demo_repos/seeded_repo",
    )
    summary2 = await loop2.run("Handle empty input in csv exporting.")
    assert summary2.status == "COMPLETED"

    events2 = await store.get_events(summary2.run_id)
    recall_events = [e for e in events2 if e["event_type"] == "memory_recall"]
    assert len(recall_events) == 1
    assert recall_events[0]["step_number"] == 0
    recall_payload = json.loads(recall_events[0]["payload_json"])
    assert recall_payload["count"] == 1
    assert recall_payload["memories"][0]["outcome"] == "verified_fix"
    assert "bm25" in recall_payload["memories"][0]["signals"] or "tfidf" in recall_payload["memories"][0]["signals"]

    first_model_call = next(e for e in events2 if e["event_type"] == "model_call")
    model_input = json.loads(first_model_call["payload_json"])["model_input"]
    assert model_input["system_prompt"] == STATIC_SYSTEM_PROMPT
    assert "[CROSS-RUN REPO MEMORY" in model_input["messages"][0]["content"]
    assert "[PRIOR VERIFIED RUN]" in model_input["messages"][0]["content"]
    assert "Perfect!" not in model_input["messages"][0]["content"]
    assert "exporter.py" in model_input["messages"][0]["content"]


@pytest.mark.asyncio
async def test_memory_is_strictly_isolated_by_repo_key(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "iso.db")
    await store.init()
    await store.save_memory(
        memory_id="m_repo_a",
        repo_key="/repos/repo_a",
        run_id="r1",
        task="Fix CSV export",
        outcome="verified_fix",
        test_command="pytest -q",
        files_touched=["exporter.py"],
        summary="Fixed CSV bug in exporter.py.",
    )

    recalled_b = await retrieve_repo_memories(store, repo_key="/repos/repo_b", query="Fix CSV export")
    assert recalled_b == []

    recalled_a = await retrieve_repo_memories(store, repo_key="/repos/repo_a", query="Fix CSV export")
    assert len(recalled_a) == 1
    assert recalled_a[0]["memory_id"] == "m_repo_a"


@pytest.mark.asyncio
async def test_fts5_punctuation_safety_and_verified_provenance_boost(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "rank.db")
    await store.init()
    await store.save_memory(
        memory_id="m_fail",
        repo_key="/repos/app",
        run_id="r_fail",
        task="Fix parser crash on quotes",
        outcome="failed_attempt",
        test_command="pytest -q",
        files_touched=["parser.py"],
        summary="STOPPED_BUDGET: parser.py still failed on quotes.",
    )
    await store.save_memory(
        memory_id="m_pass",
        repo_key="/repos/app",
        run_id="r_pass",
        task="Fix parser crash on quotes",
        outcome="verified_fix",
        test_command="pytest -q",
        files_touched=["parser.py"],
        summary="Fixed parser.py quote escaping and passed pytest.",
    )

    # Punctuation, operators, and quotes must not raise sqlite3.OperationalError
    weird_query = 'parser.py: NOT (broken) "quotes" OR *crash*?'
    assert build_fts_query(weird_query)
    results = await retrieve_repo_memories(store, repo_key="/repos/app", query=weird_query, limit=2)
    assert [r["memory_id"] for r in results] == ["m_pass", "m_fail"]

    block = format_memory_block(results, max_chars=1200)
    assert "[PRIOR VERIFIED RUN]" in block
    assert "[PRIOR FAILED/STOPPED RUN" in block
    assert "prior edits are not carried into this run" in block
    assert len(block) <= 1200

    # Unrelated query still falls back to recent verified repo context
    fallback = await retrieve_repo_memories(
        store,
        repo_key="/repos/app",
        query="completely unrelated xyzzy task",
        limit=1,
    )
    assert len(fallback) == 1
    assert fallback[0]["memory_id"] == "m_pass"
    assert fallback[0]["retrieval_signals"] == ["recent_repo_context"]


@pytest.mark.asyncio
async def test_legacy_seed_db_migrates_memory_tables_and_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "seed_v1.db"
    with sqlite3.connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                repo_path TEXT NOT NULL,
                test_command TEXT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                permission_mode TEXT NOT NULL DEFAULT 'interactive',
                container_id TEXT,
                status TEXT NOT NULL DEFAULT 'CREATED',
                max_steps INTEGER NOT NULL DEFAULT 30,
                max_cost_usd REAL NOT NULL DEFAULT 1.0,
                max_seconds INTEGER NOT NULL DEFAULT 600,
                total_cost_usd REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    store = TraceStore(db_path)
    await store.init()
    await store.create_run(
        "r_migrated",
        "task",
        "/tmp/ws",
        "mock",
        "mock-v1",
        repo_key="/demo_repos/seeded_repo",
        enable_memory=True,
    )
    row = await store.get_run("r_migrated")
    assert row is not None
    assert row["repo_key"] == "/demo_repos/seeded_repo"
    assert row["enable_memory"] == 1


def test_memory_api_list_and_clear(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    app = create_app(
        db_path=tmp_path / "api_mem.db",
        workspaces_root=tmp_path / "ws",
        recover_on_startup=False,
    )
    with TestClient(app) as client:
        store: TraceStore = app.state.store
        import asyncio

        asyncio.run(
            store.save_memory(
                memory_id="m_api_1",
                repo_key=derive_repo_key(str(repo_dir)),
                run_id="run-1",
                task="Fix bug",
                outcome="verified_fix",
                test_command="pytest -q",
                files_touched=["app.py"],
                summary="Fixed bug in app.py.",
            )
        )

        resp = client.get("/api/memories", params={"repo_path": str(repo_dir)})
        assert resp.status_code == 200
        data = resp.json()
        assert data["repo_key"] == str(repo_dir.resolve())
        assert len(data["memories"]) == 1

        # Missing path returns empty list cleanly without 422
        missing = client.get("/api/memories", params={"repo_path": str(tmp_path / "nope")})
        assert missing.status_code == 200
        assert missing.json() == {"repo_key": None, "memories": []}

        cleared = client.delete("/api/memories", params={"repo_key": data["repo_key"]})
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] == 1

        after = client.get("/api/memories", params={"repo_key": data["repo_key"]})
        assert after.json()["memories"] == []


@pytest.mark.asyncio
async def test_harbor_agent_explicitly_disables_cross_run_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from harbor_adapter import custom_agent
    except ImportError:
        pytest.skip("harbor package not installed in offline test environment")

    captured_kwargs: dict[str, Any] = {}

    class DummyLoop:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

        async def run(self, task: str) -> Any:
            from app.core.agent_loop import RunSummary

            return RunSummary(
                run_id="h1",
                status="COMPLETED",
                steps=1,
                tool_calls_executed=0,
                total_cost_usd=0.0,
                stop_reason="ok",
                final_message="done",
            )

    class DummySandbox:
        _workdir = "/app"
        container_id = None

        def __init__(self, env: Any) -> None:
            pass

        async def start(self) -> None:
            return None

    monkeypatch.setattr(custom_agent, "AgentLoop", DummyLoop)
    monkeypatch.setattr(custom_agent, "HarborSandboxBackend", DummySandbox)

    agent = custom_agent.OneClarityHarborAgent(logs_dir=tmp_path, model_name="mock/mock-v1")

    class DummyCtx:
        n_input_tokens = 0
        n_cache_tokens = 0
        n_output_tokens = 0
        cost_usd = 0.0
        metadata: dict[str, Any] = {}

    await agent.run("Solve task", environment=object(), context=DummyCtx())
    assert captured_kwargs["enable_memory"] is False
    assert captured_kwargs["repo_key"] is None
