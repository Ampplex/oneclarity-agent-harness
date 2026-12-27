import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

import docker
import pytest
from fastapi.testclient import TestClient

from app.core.agent_loop import AgentLoop
from app.main import create_app
from app.models.base import BaseModelProvider, ModelResponse, TokenUsage, ToolCall
from app.models.mock_provider import ScriptedMockProvider, csv_bugfix_script
from app.persistence.db import TraceStore
from app.sandbox.docker_backend import DockerSandboxBackend
from app.services import run_manager as run_manager_mod
from app.tools.registry import ToolRegistry


class SlowSearchProvider(BaseModelProvider):
    """Deterministic multi-step provider with a small delay for testing live controls."""

    def __init__(self, delay_sec: float = 0.25, total_steps: int = 20) -> None:
        self.delay_sec = delay_sec
        self.total_steps = total_steps
        self.calls = 0

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        system_prompt: str,
    ) -> ModelResponse:
        await asyncio.sleep(self.delay_sec)
        self.calls += 1
        return ModelResponse(
            text=f"Checking query {self.calls}",
            tool_calls=[ToolCall(f"slow_{self.calls}", "search", {"query": f"needle_{self.calls}"})],
            usage=TokenUsage(input_tokens=150, cached_tokens=50, output_tokens=20),
            latency_ms=int(self.delay_sec * 1000),
        )


def _remove_container_if_present(container_id: str | None) -> None:
    if not container_id:
        return
    try:
        client = docker.from_env()
        client.containers.get(container_id).remove(force=True)
    except Exception:
        pass


@pytest.mark.asyncio
async def test_model_input_logged_on_every_step(tmp_path: Path):
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    work_repo = tmp_path / "repo"
    shutil.copytree(fixture_src, work_repo)

    sandbox = DockerSandboxBackend(host_repo_path=work_repo)
    await sandbox.start()
    try:
        store = TraceStore(db_path=tmp_path / "trace.db")
        loop = AgentLoop(
            provider=ScriptedMockProvider(csv_bugfix_script()),
            tools=ToolRegistry(sandbox),
            store=store,
            model="mock-v1",
            test_command="pytest -q",
        )
        summary = await loop.run("Fix the CSV export bug.")
        assert summary.status == "COMPLETED"

        events = await store.get_events(summary.run_id)
        model_events = [e for e in events if e["event_type"] == "model_call"]
        assert len(model_events) >= 5
        for ev in model_events:
            payload = json.loads(ev["payload_json"])
            assert "model_input" in payload
            assert payload["model_input"]["system_prompt"]
            assert isinstance(payload["model_input"]["messages"], list)
            assert len(payload["model_input"]["messages"]) >= 1
    finally:
        await sandbox.stop(remove=True)


def test_live_pause_resume_and_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    slow_provider = SlowSearchProvider(delay_sec=0.2, total_steps=30)
    monkeypatch.setattr(run_manager_mod, "create_provider", lambda name, **kw: slow_provider)

    app = create_app(db_path=tmp_path / "api.db", workspaces_root=tmp_path / "ws", recover_on_startup=False)
    container_id: str | None = None
    with TestClient(app) as client:
        resp = client.post(
            "/api/runs",
            json={
                "task": "Search repeatedly for control test",
                "repo_path": str(fixture_src),
                "provider": "mock",
                "model": "mock-v1",
                "max_steps": 30,
                "max_cost_usd": 1.0,
                "max_seconds": 60,
            },
        )
        assert resp.status_code == 200, resp.text
        run_id = resp.json()["run_id"]
        try:
            # Wait for step 1 to execute, then pause
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                evs = client.get(f"/api/runs/{run_id}/events").json()
                if any(e["event_type"] == "model_call" for e in evs):
                    break
                time.sleep(0.1)

            pause_resp = client.post(f"/api/runs/{run_id}/pause")
            assert pause_resp.status_code == 200
            time.sleep(0.45)  # allow any in-flight step to finish
            paused_calls = len(
                [e for e in client.get(f"/api/runs/{run_id}/events").json() if e["event_type"] == "model_call"]
            )
            time.sleep(0.65)
            still_paused_calls = len(
                [e for e in client.get(f"/api/runs/{run_id}/events").json() if e["event_type"] == "model_call"]
            )
            assert still_paused_calls == paused_calls

            # Resume and confirm progress restarts
            res_resp = client.post(f"/api/runs/{run_id}/resume")
            assert res_resp.status_code == 200
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                cur_calls = len(
                    [e for e in client.get(f"/api/runs/{run_id}/events").json() if e["event_type"] == "model_call"]
                )
                if cur_calls > paused_calls:
                    break
                time.sleep(0.1)
            assert cur_calls > paused_calls

            # Stop and confirm terminal STOPPED_USER state
            stop_resp = client.post(f"/api/runs/{run_id}/stop")
            assert stop_resp.status_code == 200
            deadline = time.monotonic() + 10.0
            status = ""
            while time.monotonic() < deadline:
                run_data = client.get(f"/api/runs/{run_id}").json()
                container_id = run_data.get("container_id")
                status = run_data["status"]
                if status == "STOPPED_USER":
                    break
                time.sleep(0.1)
            assert status == "STOPPED_USER"
        finally:
            run_data = client.get(f"/api/runs/{run_id}").json()
            _remove_container_if_present(container_id or run_data.get("container_id"))


def test_live_mid_run_budget_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fixture_src = Path(__file__).parent / "fixtures" / "seeded_repo"
    slow_provider = SlowSearchProvider(delay_sec=0.2, total_steps=20)
    monkeypatch.setattr(run_manager_mod, "create_provider", lambda name, **kw: slow_provider)

    app = create_app(db_path=tmp_path / "api.db", workspaces_root=tmp_path / "ws", recover_on_startup=False)
    terminal_statuses_at_publish: list[str] = []
    container_id: str | None = None
    with TestClient(app) as client:
        run_manager = app.state.run_manager
        original_publish = run_manager.bus.publish

        async def publish_after_status_persisted(run_id: str, event: dict[str, Any]) -> None:
            if event["event_type"] == "status_change":
                payload = json.loads(event["payload_json"])
                if payload.get("status") == "STOPPED_BUDGET":
                    row = await run_manager.store.get_run(run_id)
                    terminal_statuses_at_publish.append(row["status"] if row else "")
            await original_publish(run_id, event)

        monkeypatch.setattr(run_manager.bus, "publish", publish_after_status_persisted)
        resp = client.post(
            "/api/runs",
            json={
                "task": "Search until budget is cut",
                "repo_path": str(fixture_src),
                "provider": "mock",
                "model": "mock-v1",
                "max_steps": 20,
                "max_cost_usd": 1.0,
                "max_seconds": 60,
            },
        )
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]
        try:
            patch_resp = client.patch(f"/api/runs/{run_id}/budget", json={"max_steps": 2})
            assert patch_resp.status_code == 200
            assert patch_resp.json()["max_steps"] == 2

            deadline = time.monotonic() + 15.0
            status = ""
            while time.monotonic() < deadline:
                run_data = client.get(f"/api/runs/{run_id}").json()
                container_id = run_data.get("container_id")
                status = run_data["status"]
                if status == "STOPPED_BUDGET":
                    break
                time.sleep(0.1)
            assert status == "STOPPED_BUDGET"

            events = client.get(f"/api/runs/{run_id}/events").json()
            model_calls = [e for e in events if e["event_type"] == "model_call"]
            assert len(model_calls) <= 2
            assert any("max_steps" in e["payload_json"] for e in events if e["event_type"] == "status_change")
            assert terminal_statuses_at_publish == ["STOPPED_BUDGET"]
        finally:
            run_data = client.get(f"/api/runs/{run_id}").json()
            _remove_container_if_present(container_id or run_data.get("container_id"))


@pytest.mark.asyncio
async def test_websocket_cursor_replay_after_refresh(tmp_path: Path):
    db_path = tmp_path / "ws.db"
    store = TraceStore(db_path=db_path)
    await store.init()
    await store.create_run(
        run_id="ws-run-1",
        task="Replay test",
        repo_path=str(tmp_path),
        provider="mock",
        model="mock-v1",
    )
    for i in range(1, 6):
        await store.append_event("ws-run-1", i, "model_call", {"idx": i})

    app = create_app(db_path=db_path, workspaces_root=tmp_path / "ws", recover_on_startup=False)
    with TestClient(app) as client:
        with client.websocket_connect("/api/runs/ws-run-1/ws?after_event_id=2") as ws:
            received = [ws.receive_json() for _ in range(3)]
    assert [ev["event_id"] for ev in received] == [3, 4, 5]


def test_new_run_validation_and_estimate(tmp_path: Path):
    app = create_app(db_path=tmp_path / "val.db", workspaces_root=tmp_path / "ws", recover_on_startup=False)
    with TestClient(app) as client:
        config = client.get("/api/config")
        assert config.status_code == 200
        assert config.json()["suggested_models"]["bedrock"][0] == "qwen.qwen3-coder-480b-a35b-v1:0"

        bad_repo = client.post(
            "/api/runs",
            json={
                "task": "Fix bug",
                "repo_path": str(tmp_path / "does-not-exist"),
                "provider": "mock",
                "model": "mock-v1",
                "max_steps": 5,
                "max_cost_usd": 0.5,
                "max_seconds": 60,
            },
        )
        assert bad_repo.status_code == 422

        bad_budget = client.post(
            "/api/runs",
            json={
                "task": "Fix bug",
                "repo_path": str(tmp_path),
                "provider": "mock",
                "model": "mock-v1",
                "max_steps": -1,
                "max_cost_usd": -0.5,
                "max_seconds": 60,
            },
        )
        assert bad_budget.status_code == 422

        est = client.post(
            "/api/runs/estimate",
            json={"model": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "max_steps": 20, "max_cost_usd": 0.5},
        )
        assert est.status_code == 200
        body = est.json()
        assert body["estimated_step_cost_usd"] > 0
        assert body["effective_max_cost_usd"] <= body["hard_cap_usd"]


def test_benchmark_endpoint_has_zero_mock_data(tmp_path: Path):
    app = create_app(db_path=tmp_path / "bench.db", workspaces_root=tmp_path / "ws", recover_on_startup=False)
    with TestClient(app) as client:
        resp = client.get("/api/benchmarks")
        assert resp.status_code == 200
        data = resp.json()
        assert data["harnesses"] == []
        assert data["tasks"] == []
        assert data["total_rows"] == 0
