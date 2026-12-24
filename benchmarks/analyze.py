#!/usr/bin/env python3
import argparse
import json
import random
import sqlite3
import statistics
from collections import Counter, defaultdict


FAILURE_BUCKETS = ("wrong fix", "context lost", "tool error", "budget", 'false "done"')
FAILURE_ALIASES = {
    "wrong_fix": "wrong fix",
    "context_lost": "context lost",
    "tool_error": "tool error",
    "runtime_error": "tool error",
    "setup_timeout": "budget",
    "timeout": "budget",
    "false_done": 'false "done"',
    "unknown": "tool error",
}


def canonical_failure(value: str) -> str:
    return FAILURE_ALIASES.get(value, value)


def wilson(successes: int, total: int) -> tuple[float, float]:
    if not total:
        return 0.0, 0.0
    z = 1.959964
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / denom
    return max(0.0, center - half), min(1.0, center + half)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def summarize_harness(items: list[sqlite3.Row]) -> dict[str, object]:
    total = len(items)
    passed = sum(int(row["passed"]) for row in items)
    total_cost = sum(float(row["cost_usd"]) for row in items)
    ci_low, ci_high = wilson(passed, total)
    durations = [float(row["duration_sec"]) for row in items]
    failures = Counter(
        canonical_failure(str(row["failure_cause"]))
        for row in items
        if not int(row["passed"])
    )
    return {
        "passed": passed,
        "total": total,
        "trials": total,
        "solve_rate": passed / total if total else 0.0,
        "ci95": [ci_low, ci_high],
        "solve_rate_ci95": [ci_low, ci_high],
        "cost_per_attempt": total_cost / total if total else 0.0,
        "cost_per_solved": total_cost / passed if passed else None,
        "median_steps": statistics.median(int(row["steps"]) for row in items) if total else 0.0,
        "median_tokens": {
            "input": int(statistics.median(int(row["input_tokens"]) for row in items)) if total else 0,
            "cached": int(statistics.median(int(row["cached_tokens"]) for row in items)) if total else 0,
            "output": int(statistics.median(int(row["output_tokens"]) for row in items)) if total else 0,
        },
        "time_sec": {
            "median": statistics.median(durations) if durations else 0.0,
            "p90": percentile(durations, 0.90),
        },
        "failure_causes": {bucket: failures.get(bucket, 0) for bucket in FAILURE_BUCKETS},
    }


def paired_bootstrap(
    rows_by_task: dict[str, dict[str, list[sqlite3.Row]]],
    harness_a: str,
    harness_b: str,
    samples: int = 10_000,
    seed: int = 42,
) -> dict[str, object] | None:
    paired: list[tuple[float, float, float, float]] = []
    only_ours_solved: list[str] = []
    only_baseline_solved: list[str] = []
    for task, harness_rows in sorted(rows_by_task.items()):
        if harness_a not in harness_rows or harness_b not in harness_rows:
            continue
        a = harness_rows[harness_a]
        b = harness_rows[harness_b]
        a_pass = sum(int(row["passed"]) for row in a) / len(a)
        b_pass = sum(int(row["passed"]) for row in b) / len(b)
        a_cost = sum(float(row["cost_usd"]) for row in a) / len(a)
        b_cost = sum(float(row["cost_usd"]) for row in b) / len(b)
        paired.append((a_pass, b_pass, a_cost, b_cost))
        if a_pass > b_pass:
            only_ours_solved.append(task)
        elif b_pass > a_pass:
            only_baseline_solved.append(task)
    if not paired:
        return None

    n = len(paired)
    solve_diffs = [row[0] - row[1] for row in paired]
    attempt_cost_diffs = [row[2] - row[3] for row in paired]
    a_solved = sum(row[0] for row in paired)
    b_solved = sum(row[1] for row in paired)
    a_total_cost = sum(row[2] for row in paired)
    b_total_cost = sum(row[3] for row in paired)
    cost_per_solved_difference = (
        a_total_cost / a_solved - b_total_cost / b_solved
        if a_solved > 0 and b_solved > 0
        else None
    )

    rng = random.Random(seed)
    solve_samples: list[float] = []
    attempt_cost_samples: list[float] = []
    solved_cost_samples: list[float] = []
    for _ in range(samples):
        sample = [paired[rng.randrange(n)] for _ in range(n)]
        a_rate = sum(row[0] for row in sample) / n
        b_rate = sum(row[1] for row in sample) / n
        a_cost = sum(row[2] for row in sample) / n
        b_cost = sum(row[3] for row in sample) / n
        solve_samples.append(a_rate - b_rate)
        attempt_cost_samples.append(a_cost - b_cost)
        if a_rate > 0 and b_rate > 0:
            solved_cost_samples.append((a_cost / a_rate) - (b_cost / b_rate))

    solve_ci = [percentile(solve_samples, 0.025), percentile(solve_samples, 0.975)]
    attempt_cost_ci = [
        percentile(attempt_cost_samples, 0.025),
        percentile(attempt_cost_samples, 0.975),
    ]
    solved_cost_ci = (
        [percentile(solved_cost_samples, 0.025), percentile(solved_cost_samples, 0.975)]
        if solved_cost_samples
        else None
    )
    if solve_ci[0] > 0:
        verdict = "Solves more"
    elif (
        solved_cost_ci
        and solved_cost_ci[1] < 0
        and (b_solved - a_solved) <= 2.0
    ):
        verdict = "Cheaper"
    else:
        verdict = "No clear difference"

    return {
        "n_paired_tasks": n,
        "only_ours_solved": only_ours_solved,
        "only_baseline_solved": only_baseline_solved,
        "solve_rate_difference_a_minus_b": {
            "estimate": sum(solve_diffs) / n,
            "ci95": solve_ci,
        },
        "cost_per_attempt_difference_a_minus_b": {
            "estimate": sum(attempt_cost_diffs) / n,
            "ci95": attempt_cost_ci,
        },
        "cost_per_solved_difference_a_minus_b": {
            "estimate": cost_per_solved_difference,
            "ci95": solved_cost_ci,
            "valid_bootstrap_samples": len(solved_cost_samples),
        },
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="harness.db")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", default="benchmarks/report.json")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise SystemExit("--bootstrap-samples must be greater than zero.")

    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT * FROM benchmark_runs WHERE batch_id = ?",
        (args.batch_id,),
    ).fetchall()
    if not rows:
        raise SystemExit("No benchmark rows found.")

    by_harness: dict[str, list[sqlite3.Row]] = defaultdict(list)
    rows_by_task: dict[str, dict[str, list[sqlite3.Row]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_harness[row["harness_name"]].append(row)
        rows_by_task[row["task_id"]][row["harness_name"]].append(row)

    summary = {
        harness: summarize_harness(items)
        for harness, items in sorted(by_harness.items())
    }
    paired = {}
    if "oneclarity" in by_harness:
        for baseline in sorted(by_harness):
            if baseline == "oneclarity":
                continue
            comparison = paired_bootstrap(
                rows_by_task,
                "oneclarity",
                baseline,
                samples=args.bootstrap_samples,
                seed=args.seed,
            )
            if comparison is not None:
                paired[f"oneclarity_vs_{baseline}"] = comparison

    report = {
        "batch_id": args.batch_id,
        "primary_harness": "oneclarity",
        "harnesses": summary,
        "paired_95_ci": paired,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
