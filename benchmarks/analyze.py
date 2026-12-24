#!/usr/bin/env python3
import argparse
import json
import sqlite3
from collections import defaultdict


def wilson(successes: int, total: int) -> tuple[float, float]:
    if not total:
        return 0.0, 0.0
    z = 1.959964
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="harness.db")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", default="benchmarks/report.json")
    args = parser.parse_args()

    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT * FROM benchmark_runs WHERE batch_id = ?",
        (args.batch_id,),
    ).fetchall()
    if not rows:
        raise SystemExit("No benchmark rows found.")

    by_harness = defaultdict(list)
    for row in rows:
        by_harness[row["harness_name"]].append(row)

    summary = {}
    for harness, items in sorted(by_harness.items()):
        passed = sum(int(r["passed"]) for r in items)
        total = len(items)
        cost = sum(float(r["cost_usd"]) for r in items)
        low, high = wilson(passed, total)
        summary[harness] = {
            "passed": passed,
            "trials": total,
            "solve_rate": passed / total,
            "solve_rate_ci95": [low, high],
            "cost_per_attempt": cost / total,
            "cost_per_solved": cost / passed if passed else None,
        }

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"batch_id": args.batch_id, "harnesses": summary}, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
