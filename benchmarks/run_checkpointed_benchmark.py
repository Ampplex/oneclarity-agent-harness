#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPPORTED_PROVIDERS = ("bedrock", "openai", "anthropic", "mock")
FORWARDED_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "BEDROCK_API_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_PROFILE",
    "BENCHMARK_PROVIDER",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def task_key(task_name: str) -> str:
    return task_name.rsplit("/", 1)[-1].split("__", 1)[0]


def normalize_provider_and_model(
    model: str,
    default_provider: str | None = None,
) -> tuple[str, str, str]:
    raw = (model or "").strip()
    if not raw:
        raise ValueError("Model must be a non-empty string.")
    if "/" in raw:
        provider_raw, raw_model = raw.split("/", 1)
    else:
        provider_raw = default_provider or os.environ.get("BENCHMARK_PROVIDER") or "bedrock"
        raw_model = raw

    provider = provider_raw.strip().lower()
    raw_model = raw_model.strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    if not raw_model:
        raise ValueError(f"Model ID cannot be empty in '{model}'.")
    return provider, raw_model, f"{provider}/{raw_model}"


def checkpoint_identity_model(provider: str, raw_model: str, harbor_model: str) -> str:
    return raw_model if provider == "bedrock" else harbor_model


def parse_env_file(env_file: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            parsed[key] = value
    return parsed


def build_subprocess_env(
    env_file: str | Path | None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    if not env_file:
        return env

    loaded = parse_env_file(Path(env_file))
    for key in FORWARDED_ENV_KEYS:
        value = loaded.get(key, "").strip()
        if value and not env.get(key, "").strip():
            env[key] = value
    return env


def load_selected_tasks(path: Path) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    tasks = payload.get("tasks")
    if payload.get("oracle_verification") != "passed" or not isinstance(tasks, list) or len(tasks) != 30:
        raise ValueError("Selected task file must contain exactly 30 Oracle-verified tasks.")
    if any(not isinstance(task, str) or not task.strip() for task in tasks):
        raise ValueError("Selected tasks must be non-empty strings.")
    keys = [task_key(task) for task in tasks]
    if len(set(keys)) != len(keys):
        raise ValueError("Selected task names must be unique.")
    identity = {
        "batch_id": None,
        "harness": None,
        "model": None,
        "dataset": None,
        "selected_tasks_sha256": hashlib.sha256(raw).hexdigest(),
        "tasks": tasks,
        "task_checksums": payload.get("task_checksums", {}),
    }
    return payload, tasks, identity


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def load_or_create_checkpoint(
    checkpoint_path: Path,
    batch_id: str,
    harness: str,
    model: str,
    dataset: str,
    selected_tasks_path: Path,
) -> dict[str, Any]:
    _, tasks, identity = load_selected_tasks(selected_tasks_path)
    identity.update(
        {
            "batch_id": batch_id,
            "harness": harness,
            "model": model,
            "dataset": dataset,
        }
    )
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("identity") != identity:
            raise ValueError(
                f"Checkpoint identity differs from this run. Keep the same batch, model, "
                f"dataset, and selected tasks, or choose a new batch ID: {checkpoint_path}"
            )
        return checkpoint

    checkpoint = {
        "schema_version": 1,
        "identity": identity,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "state": "pending",
        "jobs": [],
        "task_results": {},
    }
    atomic_write_json(checkpoint_path, checkpoint)
    return checkpoint


def scan_completed_results(
    jobs_dir: Path, selected_tasks: list[str]
) -> dict[str, dict[str, Any]]:
    selected_by_key = {task_key(task): task for task in selected_tasks}
    found: dict[str, dict[str, Any]] = {}
    for result_path in sorted(jobs_dir.rglob("result.json")):
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        task_name = result.get("task_name")
        if not task_name:
            continue
        key = task_key(str(task_name))
        if key not in selected_by_key:
            continue
        if not result.get("finished_at"):
            continue
        if key in found:
            first = found[key]["result_json"]
            raise ValueError(
                f"Multiple finished attempts found for {selected_by_key[key]}: "
                f"{first} and {result_path}"
            )
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        passed = bool(result.get("reward_valid")) and reward is not None and float(reward) >= 1.0
        exception = result.get("exception_info") or {}
        found[key] = {
            "task_id": selected_by_key[key],
            "passed": passed,
            "reward": reward,
            "exception_type": exception.get("exception_type"),
            "finished_at": result.get("finished_at"),
            "result_json": str(result_path.relative_to(jobs_dir)),
        }
    return found


def sync_checkpoint(checkpoint: dict[str, Any], checkpoint_path: Path, jobs_dir: Path) -> list[str]:
    tasks = checkpoint["identity"]["tasks"]
    results = scan_completed_results(jobs_dir, tasks)
    checkpoint["task_results"] = results
    checkpoint["updated_at"] = utc_now()
    pending = [task for task in tasks if task_key(task) not in results]
    checkpoint["state"] = "completed" if not pending else "running"
    atomic_write_json(checkpoint_path, checkpoint)
    return pending


def build_command(args: argparse.Namespace, tasks: list[str], job_name: str) -> list[str]:
    _, _, harbor_model = normalize_provider_and_model(
        args.model,
        default_provider=getattr(args, "provider", None),
    )
    command = [
        "harbor",
        "run",
        "--dataset",
        args.dataset,
        "--agent",
        args.agent,
        "--model",
        harbor_model,
        "--n-concurrent",
        str(args.n_concurrent),
        "--n-tasks",
        str(len(tasks)),
        "--jobs-dir",
        str(args.jobs_dir),
        "--job-name",
        job_name,
    ]
    for task in tasks:
        command.extend(["--include-task-name", task])
    if args.env_file:
        command.extend(["--env-file", args.env_file])
    if args.setup_timeout_multiplier is not None:
        command.extend(
            ["--agent-setup-timeout-multiplier", str(args.setup_timeout_multiplier)]
        )
    return command


def run(args: argparse.Namespace) -> int:
    if args.n_concurrent < 1:
        raise ValueError("--n-concurrent must be at least 1.")
    child_env = build_subprocess_env(args.env_file)
    provider, raw_model, harbor_model = normalize_provider_and_model(
        args.model,
        default_provider=getattr(args, "provider", None) or child_env.get("BENCHMARK_PROVIDER"),
    )
    args.provider = provider
    identity_model = checkpoint_identity_model(provider, raw_model, harbor_model)
    args.jobs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.jobs_dir / "checkpoint.json"
    lock_path = args.jobs_dir / ".checkpoint.lock"

    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another benchmark runner holds the checkpoint lock: {lock_path}"
            ) from exc

        checkpoint = load_or_create_checkpoint(
            checkpoint_path,
            args.batch_id,
            args.harness,
            identity_model,
            args.dataset,
            args.tasks_file,
        )
        pending = sync_checkpoint(checkpoint, checkpoint_path, args.jobs_dir)
        completed_count = 30 - len(pending)
        print(
            f"Checkpoint: {completed_count}/30 finished; {len(pending)} tasks remain.",
            flush=True,
        )
        if not pending:
            print("All selected tasks already have finished trial results.", flush=True)
            return 0

        job_name = f"{args.harness}-resume-{uuid.uuid4().hex[:8]}"
        command = build_command(args, pending, job_name)
        checkpoint["jobs"].append(
            {"job_name": job_name, "started_at": utc_now(), "tasks": pending}
        )
        checkpoint["state"] = "running"
        atomic_write_json(checkpoint_path, checkpoint)
        print(
            f"Starting {len(pending)} unfinished tasks at concurrency {args.n_concurrent} "
            f"({harbor_model}).",
            flush=True,
        )
        process = subprocess.Popen(command, env=child_env)
        while process.poll() is None:
            time.sleep(3)
            sync_checkpoint(checkpoint, checkpoint_path, args.jobs_dir)
        exit_code = process.wait()
        pending = sync_checkpoint(checkpoint, checkpoint_path, args.jobs_dir)
        checkpoint["jobs"][-1]["finished_at"] = utc_now()
        checkpoint["jobs"][-1]["exit_code"] = exit_code
        checkpoint["state"] = "completed" if not pending else "interrupted"
        atomic_write_json(checkpoint_path, checkpoint)
        print(
            f"Checkpoint updated: {30 - len(pending)}/30 finished; "
            f"{len(pending)} tasks remain.",
            flush=True,
        )
        return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or resume a Harbor benchmark from completed task checkpoints."
    )
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--n-concurrent", type=int, default=1)
    parser.add_argument("--env-file")
    parser.add_argument("--setup-timeout-multiplier", type=float)
    args = parser.parse_args()
    try:
        exit_code = run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Checkpointed benchmark error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
