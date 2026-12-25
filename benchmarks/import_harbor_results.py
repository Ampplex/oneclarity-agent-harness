#!/usr/bin/env python3
import argparse
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MINI_SWE_FINAL_SUBMISSION_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def duration_seconds(result: dict[str, Any]) -> float:
    started = parse_time(result.get("started_at"))
    finished = parse_time(result.get("finished_at"))
    if started and finished:
        return max(0.0, (finished - started).total_seconds())
    return 0.0


def trial_task_id(result: dict[str, Any], trial_dir: Path) -> str:
    name = str(result.get("task_name") or trial_dir.name).rsplit("/", 1)[-1]
    return name.split("__", 1)[0]


def failure_diagnostics(
    result: dict[str, Any], trial_dir: Path
) -> tuple[str | None, str, bool, bool, bool, bool]:
    exception = result.get("exception_info") or {}
    exception_type = exception.get("exception_type")
    diagnostic_text = " ".join(
        str(value)
        for value in (
            exception_type,
            exception.get("exception_message"),
            ((result.get("agent_result") or {}).get("metadata") or {}).get("stop_reason"),
        )
        if value
    ).lower()
    stopped_for_budget = False
    tool_error = bool(exception)
    final_agent_declared_done = False
    verification_passed = False
    last_tool_result_failed: bool | None = None

    trace_db = native_trace_path(result, trial_dir)
    if trace_db.exists():
        source = sqlite3.connect(trace_db)
        try:
            native_run = source.execute(
                "SELECT status FROM runs ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if native_run and str(native_run[0]).upper() == "COMPLETED":
                final_agent_declared_done = True
            last_model_call = source.execute(
                "SELECT payload_json FROM events WHERE event_type = 'model_call' "
                "ORDER BY event_id DESC LIMIT 1"
            ).fetchone()
            if last_model_call:
                payload = json.loads(last_model_call[0])
                final_agent_declared_done = (
                    final_agent_declared_done or not (payload.get("tool_calls") or [])
                )
            model_calls = source.execute(
                "SELECT payload_json FROM events WHERE event_type = 'model_call' ORDER BY event_id"
            ).fetchall()
            test_call_ids = set()
            for (payload_json,) in model_calls:
                model_payload = json.loads(payload_json)
                for call in model_payload.get("tool_calls") or []:
                    arguments = call.get("arguments") or {}
                    if command_is_test(str(arguments.get("command") or "")):
                        test_call_ids.add(str(call.get("id") or ""))
            events = source.execute(
                "SELECT event_type,payload_json FROM events "
                "WHERE event_type IN ('status_change','error','tool_result','verification') "
                "ORDER BY event_id"
            )
            for event_type, payload_json in events:
                payload = json.loads(payload_json)
                if event_type == "status_change" and str(payload.get("status", "")).upper() in (
                    "STOPPED_BUDGET",
                    "STOPPED_LOOP",
                ):
                    stopped_for_budget = True
                    diagnostic_text += " " + str(payload.get("reason", "")).lower()
                elif event_type == "error":
                    diagnostic_text += " " + str(payload.get("error", "")).lower()
                    tool_error = True
                elif event_type == "tool_result":
                    last_tool_result_failed = payload.get("ok") is False
                    if (
                        str(payload.get("tool_call_id") or "") in test_call_ids
                        and payload.get("ok") is True
                        and successful_tool_output(payload.get("output"), assume_unmarked_success=True)
                    ):
                        verification_passed = True
                elif event_type == "verification" and payload.get("passed") is True:
                    command = str(payload.get("command") or "").strip().lower()
                    if command not in ("", "none", "harbor held-out verifier") and "no tests detected" not in command:
                        verification_passed = True
        finally:
            source.close()

    steps = trial_steps(trial_dir)
    agent_steps = [step for step in steps if step.get("source") == "agent"]
    if agent_steps:
        final_step = agent_steps[-1]
        final_agent_declared_done = (
            final_agent_declared_done or agent_declared_done(final_step)
        )
        test_call_ids: set[str] = set()
        for step in agent_steps:
            for call in step.get("tool_calls") or []:
                if command_is_test(
                    str((call.get("arguments") or {}).get("command") or "")
                ):
                    test_call_ids.add(str(call.get("tool_call_id") or call.get("id") or ""))
        trajectory_tool_result_failed: bool | None = None
        for step in agent_steps:
            for observation in (step.get("observation") or {}).get("results", []):
                extra = observation.get("extra") or {}
                trajectory_tool_result_failed = bool(extra.get("is_error"))
                call_id = str(
                    observation.get("source_call_id") or observation.get("tool_call_id") or ""
                )
                if (
                    call_id in test_call_ids
                    and not extra.get("is_error")
                    and successful_tool_output(
                        observation.get("content", observation.get("output")),
                        assume_unmarked_success=True,
                    )
                ):
                    verification_passed = True
        if trajectory_tool_result_failed is not None:
            last_tool_result_failed = trajectory_tool_result_failed
    if last_tool_result_failed is True:
        tool_error = True

    context_markers = (
        "context length",
        "context window",
        "maximum context",
        "too many tokens",
        "prompt is too long",
    )
    if any(marker in diagnostic_text for marker in context_markers):
        return (
            exception_type, "context lost", stopped_for_budget, tool_error,
            final_agent_declared_done, verification_passed,
        )
    if stopped_for_budget or "timeout" in diagnostic_text:
        return (
            exception_type, "budget", stopped_for_budget, tool_error,
            final_agent_declared_done, verification_passed,
        )
    return (
        exception_type, "", stopped_for_budget, tool_error,
        final_agent_declared_done, verification_passed,
    )


def get_reward(result: dict[str, Any], trial_dir: Path) -> tuple[bool, str, str | None]:
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    passed = bool(result.get("reward_valid")) and reward is not None and float(reward) >= 1.0
    if passed:
        return True, "none", None

    (
        exception_type,
        diagnostic_bucket,
        stopped_for_budget,
        tool_error,
        final_agent_declared_done,
        verification_passed,
    ) = failure_diagnostics(result, trial_dir)
    if diagnostic_bucket:
        return False, diagnostic_bucket, str(exception_type) if exception_type else None
    if stopped_for_budget:
        return False, "budget", str(exception_type) if exception_type else None
    if tool_error:
        return False, "tool error", str(exception_type) if exception_type else None
    if reward is None:
        return False, "tool error", str(exception_type) if exception_type else None

    if final_agent_declared_done and not verification_passed:
        return False, 'false "done"', None
    return False, "wrong fix", None


def model_usage(result: dict[str, Any]) -> tuple[int, int, int]:
    agent_result = result.get("agent_result") or {}
    return (
        int(agent_result.get("n_input_tokens") or 0),
        int(agent_result.get("n_cache_tokens") or 0),
        int(agent_result.get("n_output_tokens") or 0),
    )


def normalized_cost(
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    input_rate: float,
    cached_rate: float,
    output_rate: float,
) -> float:
    uncached_tokens = max(0, input_tokens - cached_tokens)
    return (
        uncached_tokens * input_rate
        + cached_tokens * cached_rate
        + output_tokens * output_rate
    ) / 1_000_000


def trial_steps(trial_dir: Path) -> list[dict[str, Any]]:
    path = trial_dir / "agent" / "trajectory.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data.get("steps", [])
    return steps if isinstance(steps, list) else []


def agent_declared_done(final_step: dict[str, Any]) -> bool:
    tool_calls = final_step.get("tool_calls") or []
    if not tool_calls:
        return True
    return any(
        call.get("function_name") == "bash"
        and MINI_SWE_FINAL_SUBMISSION_MARKER
        in str((call.get("arguments") or {}).get("command") or "")
        for call in tool_calls
        if isinstance(call, dict)
    )


def command_is_test(command: str) -> bool:
    lowered = command.lower()
    return any(
        marker in lowered
        for marker in (
            "pytest",
            "unittest",
            "go test",
            "npm test",
            "pnpm test",
            "yarn test",
            "cargo test",
            "mvn test",
            "gradle test",
            "make test",
            "tox",
        )
    )


def successful_tool_output(value: Any, assume_unmarked_success: bool = False) -> bool:
    if isinstance(value, dict):
        for key in ("returncode", "exit_code", "exitCode"):
            if key in value:
                return value[key] == 0
        output = value.get("output", "")
        value = output
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for key in ("returncode", "exit_code", "exitCode"):
                if key in parsed:
                    return parsed[key] == 0
        match = re.search(r"\[exit=(-?\d+)\b", value)
        if match:
            return int(match.group(1)) == 0
        if assume_unmarked_success:
            lowered = value.lower()
            return not any(
                marker in lowered
                for marker in ("failed", "error:", "traceback", "assertionerror")
            )
    return False


def native_trace_path(result: dict[str, Any], trial_dir: Path) -> Path:
    metadata = ((result.get("agent_result") or {}).get("metadata") or {})
    trace_path = metadata.get("trace_db")
    if trace_path:
        candidate = Path(trace_path)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        if candidate.exists():
            return candidate
    return trial_dir / "agent" / "trace.db"


def copy_native_trace(destination: sqlite3.Connection, trace_path: Path) -> str | None:
    if not trace_path.exists():
        return None
    source = sqlite3.connect(trace_path)
    source.row_factory = sqlite3.Row
    try:
        run = source.execute("SELECT * FROM runs ORDER BY created_at ASC LIMIT 1").fetchone()
        if not run:
            return None
        run_id = str(run["run_id"])
        if destination.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
            return run_id

        destination.execute(
            "INSERT INTO runs (run_id,task,repo_path,test_command,provider,model,permission_mode,"
            "container_id,status,max_steps,max_cost_usd,max_seconds,total_cost_usd,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            tuple(run[key] for key in (
                "run_id", "task", "repo_path", "test_command", "provider", "model",
                "permission_mode", "container_id", "status", "max_steps", "max_cost_usd",
                "max_seconds", "total_cost_usd", "created_at", "updated_at",
            )),
        )
        events = source.execute("SELECT * FROM events ORDER BY event_id").fetchall()
        destination.executemany(
            "INSERT INTO events (run_id,step_number,event_type,payload_json,input_tokens,cached_tokens,"
            "output_tokens,cost_usd,latency_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    event["run_id"], event["step_number"], event["event_type"], event["payload_json"],
                    event["input_tokens"], event["cached_tokens"], event["output_tokens"],
                    event["cost_usd"], event["latency_ms"], event["created_at"],
                )
                for event in events
            ],
        )
        return run_id
    finally:
        source.close()


def import_trajectory_trace(
    destination: sqlite3.Connection,
    trial_dir: Path,
    task_id: str,
    model: str,
    passed: bool,
    failure_cause: str,
    total_cost: float,
    started_at: str | None,
    input_rate: float,
    cached_rate: float,
    output_rate: float,
) -> tuple[str, int]:
    run_id = str(uuid.uuid4())
    created_at = started_at or datetime.now(timezone.utc).isoformat()
    steps = trial_steps(trial_dir)
    model_steps = [step for step in steps if step.get("source") == "agent"]
    status = "COMPLETED" if passed else "FAILED"
    destination.execute(
        "INSERT INTO runs (run_id,task,repo_path,test_command,provider,model,permission_mode,container_id,"
        "status,max_steps,max_cost_usd,max_seconds,total_cost_usd,created_at,updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id, f"Terminal-Bench: {task_id}", str(trial_dir), None, "bedrock", model,
            "autonomous", None, status, max(1, len(model_steps)), 100.0, 0,
            total_cost, created_at, created_at,
        ),
    )

    system_prompt = ""
    history: list[dict[str, Any]] = []
    event_rows: list[tuple[Any, ...]] = []
    step_number = 0
    for item in steps:
        source = str(item.get("source") or "")
        message = item.get("message", "")
        if source == "system":
            system_prompt = str(message)
            continue
        if source in ("user", "tool"):
            role = "user" if source == "user" else "tool"
            history.append({"role": role, "content": message})
            continue
        if source != "agent":
            continue

        step_number += 1
        calls = item.get("tool_calls") or []
        tool_calls = [
            {
                "id": str(call.get("tool_call_id") or call.get("id") or f"call-{step_number}-{i}"),
                "name": str(call.get("function_name") or call.get("name") or "tool"),
                "arguments": call.get("arguments") or {},
            }
            for i, call in enumerate(calls, start=1)
        ]
        metrics = item.get("metrics") or {}
        input_tokens = int(metrics.get("prompt_tokens") or 0)
        cached_tokens = int(metrics.get("cached_tokens") or 0)
        output_tokens = int(metrics.get("completion_tokens") or 0)
        cost = normalized_cost(
            input_tokens, cached_tokens, output_tokens, input_rate, cached_rate, output_rate
        )
        payload = {
            "model_input": {"system_prompt": system_prompt, "messages": history.copy()},
            "text": str(message),
            "tool_calls": tool_calls,
        }
        event_rows.append(
            (
                run_id, step_number, "model_call", json_text(payload), input_tokens, cached_tokens,
                output_tokens, cost, 0, str(item.get("timestamp") or created_at),
            )
        )
        history.append({"role": "assistant", "content": str(message), "tool_calls": tool_calls})

        observation = item.get("observation") or {}
        results = observation.get("results") or []
        for index, result in enumerate(results):
            call_id = str(result.get("source_call_id") or result.get("tool_call_id") or "")
            call = next((candidate for candidate in tool_calls if candidate["id"] == call_id), None)
            output = result.get("content", result.get("output", ""))
            extra = result.get("extra") or {}
            name = str(extra.get("tool_name") or (call["name"] if call else "tool"))
            is_error = bool(extra.get("is_error", False))
            event_rows.append(
                (
                    run_id, step_number, "tool_result",
                    json_text({"tool_call_id": call_id, "name": name, "ok": not is_error, "output": output}),
                    0, 0, 0, 0.0, 0, str(item.get("timestamp") or created_at),
                )
            )
            history.append({"role": "tool", "tool_call_id": call_id, "content": output})

    destination.executemany(
        "INSERT INTO events (run_id,step_number,event_type,payload_json,input_tokens,cached_tokens,"
        "output_tokens,cost_usd,latency_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        event_rows,
    )
    return run_id, step_number


def add_verifier_event(
    destination: sqlite3.Connection,
    run_id: str,
    passed: bool,
    created_at: str,
    step_number: int,
) -> None:
    payload = {
        "passed": passed,
        "command": "Harbor held-out verifier",
        "exit_code": 0 if passed else 1,
    }
    exists = destination.execute(
        "SELECT event_id FROM events WHERE run_id = ? AND event_type = 'verification' "
        "AND payload_json LIKE '%Harbor held-out verifier%' LIMIT 1",
        (run_id,),
    ).fetchone()
    if exists:
        destination.execute(
            "UPDATE events SET step_number = ?, payload_json = ?, created_at = ? WHERE event_id = ?",
            (max(1, step_number), json_text(payload), created_at, exists["event_id"]),
        )
    else:
        destination.execute(
            "INSERT INTO events (run_id,step_number,event_type,payload_json,created_at) "
            "VALUES (?,?,'verification',?,?)",
            (run_id, max(1, step_number), json_text(payload), created_at),
        )


def add_failure_event(
    destination: sqlite3.Connection,
    run_id: str,
    exception_info: dict[str, Any],
    failure_cause: str,
    created_at: str,
    step_number: int,
) -> None:
    payload = {
        "error": str(exception_info.get("exception_message") or failure_cause),
        "exception_type": exception_info.get("exception_type"),
    }
    destination.execute(
        "INSERT INTO events (run_id,step_number,event_type,payload_json,created_at) "
        "VALUES (?,?,'error',?,?)",
        (run_id, max(1, step_number), json_text(payload), created_at),
    )


def count_model_calls(db: sqlite3.Connection, run_id: str) -> int:
    row = db.execute(
        "SELECT COALESCE(MAX(step_number),0) FROM events "
        "WHERE run_id = ? AND event_type = 'model_call'",
        (run_id,),
    ).fetchone()
    return int(row[0] or 0)


def sync_native_run_status(
    db: sqlite3.Connection,
    run_id: str,
    passed: bool,
    updated_at: str,
    total_cost: float,
) -> None:
    db.execute(
        "UPDATE runs SET status = ?, total_cost_usd = ?, updated_at = ? WHERE run_id = ?",
        ("COMPLETED" if passed else "FAILED", total_cost, updated_at, run_id),
    )


def ensure_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, task TEXT NOT NULL, repo_path TEXT NOT NULL, test_command TEXT,
            provider TEXT NOT NULL, model TEXT NOT NULL, permission_mode TEXT NOT NULL DEFAULT 'interactive',
            container_id TEXT, status TEXT NOT NULL DEFAULT 'CREATED', max_steps INTEGER NOT NULL DEFAULT 30,
            max_cost_usd REAL NOT NULL DEFAULT 1.0, max_seconds INTEGER NOT NULL DEFAULT 600,
            total_cost_usd REAL NOT NULL DEFAULT 0.0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, step_number INTEGER NOT NULL,
            event_type TEXT NOT NULL, payload_json TEXT NOT NULL, input_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0.0, latency_ms INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, FOREIGN KEY(run_id) REFERENCES runs(run_id)
        );
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, harness_name TEXT NOT NULL,
            model TEXT NOT NULL, task_id TEXT NOT NULL, trial_num INTEGER NOT NULL DEFAULT 1,
            passed INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0.0,
            input_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0, steps INTEGER NOT NULL DEFAULT 0,
            duration_sec REAL NOT NULL DEFAULT 0.0, failure_cause TEXT NOT NULL DEFAULT 'none',
            trace_run_id TEXT, created_at TEXT NOT NULL
        );
        """
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--db", default="harness.db")
    parser.add_argument("--input-per-million", type=float, default=0.45)
    parser.add_argument("--cached-input-per-million", type=float, default=0.45)
    parser.add_argument("--output-per-million", type=float, default=1.80)
    args = parser.parse_args()

    jobs_root = Path(args.jobs_dir).expanduser().resolve()
    if not jobs_root.is_dir():
        raise SystemExit(f"Jobs directory does not exist: {jobs_root}")
    db_path = Path(args.db).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    try:
        ensure_schema(db)
        trials: list[tuple[Path, dict[str, Any]]] = []
        for result_path in sorted(jobs_root.rglob("result.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if not result.get("task_name") or not result.get("finished_at"):
                continue
            trials.append((result_path.parent, result))
        if not trials:
            raise SystemExit(f"No Harbor trial result.json files found under {jobs_root}")

        db.execute(
            "DELETE FROM benchmark_runs WHERE batch_id = ? AND harness_name = ?",
            (args.batch_id, args.harness),
        )
        imported = []
        task_counts: dict[str, int] = {}
        for trial_dir, result in trials:
            task_id = trial_task_id(result, trial_dir)
            task_counts[task_id] = task_counts.get(task_id, 0) + 1
            trial_num = task_counts[task_id]
            passed, failure_cause, _ = get_reward(result, trial_dir)
            input_tokens, cached_tokens, output_tokens = model_usage(result)
            cost = normalized_cost(
                input_tokens,
                cached_tokens,
                output_tokens,
                args.input_per_million,
                args.cached_input_per_million,
                args.output_per_million,
            )
            trace_path = native_trace_path(result, trial_dir)
            trace_run_id = copy_native_trace(db, trace_path)
            if trace_run_id is None:
                trace_run_id, trajectory_steps = import_trajectory_trace(
                    db,
                    trial_dir,
                    task_id,
                    args.model,
                    passed,
                    failure_cause,
                    cost,
                    result.get("started_at"),
                    args.input_per_million,
                    args.cached_input_per_million,
                    args.output_per_million,
                )
            else:
                trajectory_steps = int(
                    ((result.get("agent_result") or {}).get("metadata") or {}).get("steps") or 0
                )
                if trajectory_steps == 0:
                    trajectory_steps = count_model_calls(db, trace_run_id)
            created_at = result.get("finished_at") or result.get("started_at") or datetime.now(
                timezone.utc
            ).isoformat()
            sync_native_run_status(db, trace_run_id, passed, created_at, cost)
            exception_info = result.get("exception_info") or {}
            if exception_info:
                add_failure_event(
                    db,
                    trace_run_id,
                    exception_info,
                    failure_cause,
                    created_at,
                    trajectory_steps,
                )
            add_verifier_event(db, trace_run_id, passed, created_at, trajectory_steps)
            db.execute(
                "INSERT INTO benchmark_runs (batch_id,harness_name,model,task_id,trial_num,passed,cost_usd,"
                "input_tokens,cached_tokens,output_tokens,steps,duration_sec,failure_cause,trace_run_id,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    args.batch_id, args.harness, args.model, task_id, trial_num, int(passed), cost,
                    input_tokens, cached_tokens, output_tokens, trajectory_steps, duration_seconds(result),
                    failure_cause, trace_run_id,
                    result.get("started_at") or datetime.now(timezone.utc).isoformat(),
                ),
            )
            imported.append(
                {"task_id": task_id, "trial_num": trial_num, "passed": passed, "trace_run_id": trace_run_id}
            )
        db.commit()
        print(json.dumps({"inserted": len(imported), "batch_id": args.batch_id, "harness": args.harness,
                          "trials": imported}, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
