#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="terminal-bench@2.1")
    parser.add_argument("--jobs-root", default="jobs")
    parser.add_argument("--output", default="benchmarks/selected_tasks.json")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--task", action="append", default=[], help="Include task name; repeat as needed")
    args = parser.parse_args()

    tasks = list(dict.fromkeys(args.task))
    if not tasks:
        raise SystemExit("Provide at least --task, or extend this script with Harbor task discovery.")

    verified: list[str] = []
    for task in tasks:
        command = [
            "harbor",
            "run",
            "--dataset",
            args.dataset,
            "--task-name",
            task,
            "--agent",
            "oracle",
            "--n-concurrent",
            "1",
            "--jobs-dir",
            args.jobs_root,
        ]
        print("+", " ".join(command))
        result = subprocess.run(command, check=False)
        if result.returncode == 0:
            verified.append(task)
        if len(verified) >= args.count:
            break

    if len(verified) != args.count:
        raise SystemExit(
            f"Only {len(verified)} of {args.count} requested tasks passed Harbor oracle verification."
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "tasks": verified,
        "oracle_verification": "passed",
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
