#!/usr/bin/env python3
import argparse
import json
import random
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def discover_cached_tasks() -> list[tuple[str, str]]:
    root = Path.home() / ".cache" / "harbor" / "tasks" / "packages" / "terminal-bench"
    tasks: list[tuple[str, str]] = []
    for manifest in root.glob("*/*/task.toml"):
        tasks.append((f"terminal-bench/{manifest.parent.parent.name}", manifest.parent.name))
    return sorted(set(tasks))


def load_trial_results(job_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in job_dir.glob("**/result.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("task_name"):
            results.append(data)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oracle-check a deterministic sample and freeze its first passing tasks."
    )
    parser.add_argument("--dataset", default="terminal-bench/terminal-bench-2-1")
    parser.add_argument("--jobs-root", default="jobs/oracle-selection")
    parser.add_argument("--output", default="benchmarks/selected_tasks.json")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--sample-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-concurrent", type=int, default=1)
    args = parser.parse_args()

    candidates = discover_cached_tasks()
    if len(candidates) < args.sample_size:
        raise SystemExit(
            f"Need {args.sample_size} cached tasks, found {len(candidates)}. "
            "Download the dataset with `harbor dataset download terminal-bench/terminal-bench-2-1 --cache`."
        )
    sample = random.Random(args.seed).sample(candidates, args.sample_size)
    job_name = f"oracle-seed-{args.seed}-{uuid.uuid4().hex[:8]}"
    jobs_root = Path(args.jobs_root)
    jobs_root.mkdir(parents=True, exist_ok=True)

    command = [
        "harbor",
        "run",
        "--dataset",
        args.dataset,
        "--agent",
        "oracle",
        "--n-concurrent",
        str(args.n_concurrent),
        "--n-tasks",
        str(args.sample_size),
        "--jobs-dir",
        str(jobs_root),
        "--job-name",
        job_name,
    ]
    for task_id, _ in sample:
        command.extend(["--include-task-name", task_id])

    print(f"Oracle-checking {args.sample_size} fixed candidates (seed={args.seed}).", flush=True)
    result = subprocess.run(command, check=False)
    trial_results = {trial["task_name"]: trial for trial in load_trial_results(jobs_root / job_name)}
    verified: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    for task_id, cached_checksum in sample:
        trial = trial_results.get(task_id)
        if trial is None:
            excluded.append({"task_id": task_id, "reason": "no_trial_result"})
            continue
        reward = (
            trial.get("verifier_result", {})
            .get("rewards", {})
            .get("reward", 0)
        )
        if trial.get("exception_info") is None and float(reward or 0) == 1.0:
            checksum = str(trial.get("task_id", {}).get("ref", cached_checksum))
            verified.append({"task_id": task_id, "task_checksum": checksum})
        else:
            reason = "oracle_exception" if trial.get("exception_info") else f"oracle_reward_{reward}"
            excluded.append({"task_id": task_id, "reason": reason})

    if result.returncode != 0:
        print(f"Harbor exited with {result.returncode}; evaluating all available trial results.", flush=True)
    if len(verified) < args.count:
        raise SystemExit(
            f"Only {len(verified)} of {args.count} required tasks passed Oracle in the "
            f"{args.sample_size}-task sample; no task set was frozen."
        )

    selected = verified[: args.count]
    payload = {
        "dataset": args.dataset,
        "dataset_revision": "terminal-bench-2.1; per-task refs pinned below",
        "seed": args.seed,
        "sample_size": args.sample_size,
        "sampled_tasks": [task_id for task_id, _ in sample],
        "tasks": [item["task_id"] for item in selected],
        "task_checksums": {item["task_id"]: item["task_checksum"] for item in selected},
        "oracle_verification": "passed",
        "oracle_verified_at": datetime.now(timezone.utc).isoformat(),
        "oracle_job_dir": str(jobs_root / job_name),
        "oracle_excluded": excluded,
        "oracle_passed_not_selected": [item["task_id"] for item in verified[args.count :]],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Frozen {len(selected)} Oracle-passing tasks in {output}; "
        f"{len(excluded)} Oracle failures/exceptions recorded.",
        flush=True,
    )


if __name__ == "__main__":
    main()
