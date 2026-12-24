#!/usr/bin/env python3
import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path


def read_reward(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return bool(value.get("passed", value if isinstance(value, bool) else False))
    except Exception:
        return path.read_text(encoding="utf-8", errors="replace").strip() in ("1", "true", "True")


def utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def infer_task_id(trial_dir: Path) -> str:
    name = trial_dir.name
    return name.split("__", 1)[0] if "__" in name else name


def read_trace(trace_db: Path) -> tuple[str | None, float, int, int, int, int]:
    if not trace_db.exists():
        return None, 0.0, 0, 0, 0, 0
    db = sqlite3.connect(trace_db)
    db.row_factory = sqlite3.Row
    run = db.execute("SELECT * FROM runs ORDER BY created_at ASC LIMIT 1").fetchone()
    totals = db.execute(
        "SELECT COALESCE(SUM(input_tokens),0) input_tokens, "
        "COALESCE(SUM(cached_tokens),0) cached_tokens, "
        "COALESCE(SUM(output_tokens),0) output_tokens, "
        "COALESCE(SUM(cost_usd),0) cost_usd, "
        "COUNT(*) steps "
        "FROM events WHERE event_type IN ('model_call','tool_result')"
    ).fetchone()
    run_id = run["run_id"] if run else None
    return (
        run_id,
        float(totals["cost_usd"] or 0.0),
        int(totals["input_tokens"] or 0),
        int(totals["cached_tokens"] or 0),
        int(totals["output_tokens"] or 0),
        int(totals["steps"] or 0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--db", default=os.environ.get("HARNESS_DB_PATH", "harness.db"))
    args = parser.parse_args()

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS benchmark_runs ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, harness_name TEXT NOT NULL, "
        "model TEXT NOT NULL, task_id TEXT NOT NULL, trial_num INTEGER NOT NULL DEFAULT 1, "
        "passed INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0.0, "
        "input_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0, "
        "output_tokens INTEGER NOT NULL DEFAULT 0, steps INTEGER NOT NULL DEFAULT 0, "
        "duration_sec REAL NOT NULL DEFAULT 0.0, failure_cause TEXT NOT NULL DEFAULT 'none', "
        "trace_run_id TEXT, created_at TEXT NOT NULL)"
    )

    input_rate = float(os.environ.get("MISTRAL_LARGE_3_INPUT_PER_M", "0.50"))
    cached_rate = float(os.environ.get("MISTRAL_LARGE_3_CACHED_INPUT_PER_M", str(input_rate)))
    output_rate = float(os.environ.get("MISTRAL_LARGE_3_OUTPUT_PER_M", "1.50"))
    inserted = 0
    jobs_root = Path(args.jobs_dir)
    reward_files = sorted(jobs_root.rglob("reward.txt"))
    for reward_file in reward_files:
        trial_dir = reward_file.parent.parent
        passed = read_reward(reward_file)
        trace_db = trial_dir / "agent" / "trace.db"
        run_id, trace_cost, input_tokens, cached_tokens, output_tokens, steps = read_trace(trace_db)
        cost = trace_cost
        if cost == 0.0:
            cost = (
                input_tokens * input_rate
                + cached_tokens * cached_rate
                + output_tokens * output_rate
            ) / 1_000_000
        db.execute(
            "INSERT INTO benchmark_runs "
            "(batch_id,harness_name,model,task_id,trial_num,passed,cost_usd,"
            "input_tokens,cached_tokens,output_tokens,steps,duration_sec,failure_cause,trace_run_id,created_at)"
            " VALUES (?,?,?,?,1,?,?,?,?,?,?,0.0,?,?,?)",
            (
                args.batch_id,
                args.harness,
                args.model,
                infer_task_id(trial_dir),
                int(passed),
                cost,
                input_tokens,
                cached_tokens,
                output_tokens,
                steps,
                "none" if passed else "unknown",
                run_id,
                utc_now(),
            ),
        )
        inserted += 1
    db.commit()
    print(json.dumps({"inserted": inserted, "batch_id": args.batch_id, "harness": args.harness}))


if __name__ == "__main__":
    main()
