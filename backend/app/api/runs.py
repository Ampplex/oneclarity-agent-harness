from __future__ import annotations
import asyncio
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, field_validator

from app.config import DEFAULT_PRICING, MODEL_PRICING, estimate_max_cost_usd
from app.memory.store import derive_repo_key
from app.persistence.db import utc_now
from app.services.repository_importer import (
    MAX_ARCHIVE_BYTES,
    import_github_repository,
    import_zip_archive,
)

router = APIRouter(prefix="/api", tags=["runs"])

ALLOWED_PROVIDERS = ("bedrock", "anthropic", "openai", "mock")

SUGGESTED_MODELS: dict[str, list[str]] = {
    "bedrock": [
        "qwen.qwen3-coder-480b-a35b-v1:0",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    ],
    "anthropic": [
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
    ],
    "openai": [
        "gpt-4.1-mini",
        "gpt-4.1",
    ],
    "mock": [
        "mock-v1",
    ],
}


def _demo_repos() -> list[dict[str, str]]:
    candidates = [
        Path("/demo_repos/seeded_repo"),
        Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "seeded_repo",
    ]
    repos: list[dict[str, str]] = []
    for cand in candidates:
        if cand.is_dir():
            repos.append(
                {
                    "label": "Seeded CSV Bug Repo",
                    "path": str(cand),
                    "default_task": "The CSV export drops the last row. Find the bug, fix it, and verify with pytest.",
                    "default_test_command": "pytest -q",
                }
            )
            break
    return repos


class EstimateRequest(BaseModel):
    model: str = Field(..., min_length=1)
    max_steps: int = Field(25, ge=1, le=500)
    max_cost_usd: float = Field(0.50, gt=0, le=100)


class GitHubImportRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)


class CreateRunRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=8000)
    repo_path: str = Field(..., min_length=1)
    provider: Literal["bedrock", "anthropic", "openai", "mock"]
    model: str = Field(..., min_length=1)
    test_command: str | None = None
    max_steps: int = Field(25, ge=1, le=500)
    max_cost_usd: float = Field(0.50, gt=0, le=100)
    max_seconds: int = Field(300, ge=5, le=7200)
    permission_mode: Literal["interactive", "autonomous"] = "interactive"
    enable_memory: bool = True

    @field_validator("task", "model", "repo_path")
    @classmethod
    def not_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field cannot be empty.")
        return s

    @field_validator("repo_path")
    @classmethod
    def repo_must_exist(cls, v: str) -> str:
        p = Path(v).expanduser().resolve()
        if not p.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {v}")
        return str(p)


class BudgetPatchRequest(BaseModel):
    max_steps: int | None = Field(None, ge=1, le=500)
    max_cost_usd: float | None = Field(None, gt=0, le=100)
    max_seconds: int | None = Field(None, ge=5, le=7200)


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field("", max_length=500)


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/config")
async def get_config() -> dict[str, Any]:
    return {
        "providers": list(ALLOWED_PROVIDERS),
        "suggested_models": SUGGESTED_MODELS,
        "pricing": {
            k: {
                "input_per_m": v.input_per_m,
                "cached_input_per_m": v.cached_input_per_m,
                "output_per_m": v.output_per_m,
            }
            for k, v in MODEL_PRICING.items()
        },
        "default_pricing": {
            "input_per_m": DEFAULT_PRICING.input_per_m,
            "cached_input_per_m": DEFAULT_PRICING.cached_input_per_m,
            "output_per_m": DEFAULT_PRICING.output_per_m,
        },
        "demo_repos": _demo_repos(),
        "default_region": os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2",
    }


@router.post("/runs/estimate")
async def estimate_run_cost(req: EstimateRequest) -> dict[str, float]:
    return estimate_max_cost_usd(req.model, req.max_steps, req.max_cost_usd)


@router.post("/repositories/import/zip")
async def import_zip(request: Request, file: UploadFile = File(...)) -> dict[str, str]:
    if not file.filename or Path(file.filename).suffix.lower() != ".zip":
        await file.close()
        raise HTTPException(status_code=415, detail="Choose a ZIP file to import.")
    archive = await file.read(MAX_ARCHIVE_BYTES + 1)
    if len(archive) > MAX_ARCHIVE_BYTES:
        await file.close()
        raise HTTPException(status_code=413, detail="ZIP uploads are limited to 50 MB.")
    manager = request.app.state.run_manager
    try:
        return await asyncio.to_thread(import_zip_archive, manager.workspaces_root, archive)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()


@router.post("/repositories/import/github")
async def import_github(req: GitHubImportRequest, request: Request) -> dict[str, str]:
    manager = request.app.state.run_manager
    try:
        return await asyncio.to_thread(import_github_repository, manager.workspaces_root, req.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/memories")
async def list_memories(
    request: Request,
    repo_key: str | None = None,
    repo_path: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    resolved_key: str | None = repo_key.strip() if repo_key and repo_key.strip() else None
    if resolved_key is None and repo_path and repo_path.strip():
        candidate = Path(repo_path.strip()).expanduser()
        if not candidate.is_dir():
            return {"repo_key": None, "memories": []}
        resolved_key = derive_repo_key(str(candidate))
    memories = await store.list_memories(repo_key=resolved_key, limit=min(max(limit, 1), 200))
    return {"repo_key": resolved_key, "memories": memories}


@router.delete("/memories/{memory_id}")
async def delete_memory(memory_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    deleted = await store.delete_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return {"memory_id": memory_id, "deleted": True}


@router.delete("/memories")
async def clear_memories(
    request: Request,
    repo_key: str | None = None,
    repo_path: str | None = None,
) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    resolved_key: str | None = repo_key.strip() if repo_key and repo_key.strip() else None
    if resolved_key is None and repo_path and repo_path.strip():
        candidate = Path(repo_path.strip()).expanduser()
        if candidate.is_dir():
            resolved_key = derive_repo_key(str(candidate))
    if not resolved_key:
        raise HTTPException(status_code=422, detail="Provide a valid repo_key or repo_path to clear.")
    deleted = await store.clear_repo_memories(resolved_key)
    return {"repo_key": resolved_key, "deleted": deleted}


@router.post("/runs")
async def create_run(req: CreateRunRequest, request: Request) -> dict[str, Any]:
    manager = request.app.state.run_manager
    try:
        run_id = await manager.start_run(
            task=req.task,
            repo_path=req.repo_path,
            provider_name=req.provider,
            model=req.model,
            max_steps=req.max_steps,
            max_cost_usd=req.max_cost_usd,
            max_seconds=req.max_seconds,
            test_command=(req.test_command.strip() if req.test_command else None) or None,
            permission_mode=req.permission_mode,
            enable_memory=req.enable_memory,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"run_id": run_id, "status": "RUNNING"}


@router.get("/runs")
async def list_runs(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    store = request.app.state.run_manager.store
    return await store.list_runs(limit=min(max(limit, 1), 200))


@router.get("/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    row = await store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    pending = await store.list_pending_approvals(run_id=run_id)
    row["pending_approvals"] = pending
    return row


@router.get("/runs/{run_id}/events")
async def get_run_events(run_id: str, request: Request, after_event_id: int = 0) -> list[dict[str, Any]]:
    store = request.app.state.run_manager.store
    row = await store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return await store.get_events_after(run_id, after_event_id=after_event_id)


@router.get("/runs/{run_id}/diff")
async def get_run_diff(run_id: str, request: Request) -> dict[str, str]:
    manager = request.app.state.run_manager
    row = await manager.store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    diff_text = await manager.get_diff(run_id)
    return {"run_id": run_id, "diff": diff_text}


async def _publish_status(request: Request, run_id: str, status: str, reason: str) -> None:
    manager = request.app.state.run_manager
    eid = await manager.store.append_event(
        run_id=run_id,
        step_number=0,
        event_type="status_change",
        payload={"status": status, "reason": reason},
    )
    import json

    await manager.bus.publish(
        run_id,
        {
            "event_id": eid,
            "run_id": run_id,
            "step_number": 0,
            "event_type": "status_change",
            "payload_json": json.dumps({"status": status, "reason": reason}),
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0,
            "created_at": utc_now(),
        },
    )


@router.post("/runs/{run_id}/pause")
async def pause_run(run_id: str, request: Request) -> dict[str, str]:
    store = request.app.state.run_manager.store
    row = await store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    await store.update_status(run_id, "PAUSED")
    await _publish_status(request, run_id, "PAUSED", "Paused by user.")
    return {"run_id": run_id, "status": "PAUSED"}


@router.post("/runs/{run_id}/resume")
async def resume_run(run_id: str, request: Request) -> dict[str, str]:
    manager = request.app.state.run_manager
    row = await manager.store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    try:
        await manager.resume_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await _publish_status(request, run_id, "RUNNING", "Resumed by user.")
    return {"run_id": run_id, "status": "RUNNING"}


@router.post("/runs/{run_id}/stop")
async def stop_run(run_id: str, request: Request) -> dict[str, str]:
    store = request.app.state.run_manager.store
    row = await store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    await store.update_status(run_id, "STOP_REQUESTED")
    await _publish_status(request, run_id, "STOP_REQUESTED", "Stop requested by user.")
    return {"run_id": run_id, "status": "STOP_REQUESTED"}


@router.patch("/runs/{run_id}/budget")
async def patch_budget(run_id: str, req: BudgetPatchRequest, request: Request) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    row = await store.get_run(run_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    updated = await store.update_budget(
        run_id,
        max_steps=req.max_steps,
        max_cost_usd=req.max_cost_usd,
        max_seconds=req.max_seconds,
    )
    await _publish_status(
        request,
        run_id,
        updated["status"] if updated else row["status"],
        f"Budget updated (max_steps={updated['max_steps']}, max_cost_usd={updated['max_cost_usd']}, max_seconds={updated['max_seconds']}).",
    )
    return updated or row


@router.post("/approvals/{approval_id}/decide")
async def decide_approval(approval_id: str, req: ApprovalDecisionRequest, request: Request) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    existing = await store.get_approval(approval_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Approval '{approval_id}' not found.")
    ok = await store.decide_approval(approval_id, req.decision, note=req.note)
    if not ok:
        raise HTTPException(status_code=409, detail="Approval was already decided.")
    return {"approval_id": approval_id, "decision": req.decision, "note": req.note}
