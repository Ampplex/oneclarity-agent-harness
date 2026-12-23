from __future__ import annotations
import math
import statistics
from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["benchmarks"])


def _wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2 * total)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - idx) + ordered[hi] * (idx - lo))


@router.get("/benchmarks")
async def get_benchmarks(request: Request, batch_id: str | None = None) -> dict[str, Any]:
    store = request.app.state.run_manager.store
    rows = await store.list_benchmark_runs(batch_id=batch_id)
    if not rows:
        return {
            "batch_id": batch_id,
            "available_batches": [],
            "harnesses": [],
            "tasks": [],
            "total_rows": 0,
        }

    batches = sorted({r["batch_id"] for r in rows})
    selected_batch = batch_id or rows[0]["batch_id"]
    filtered = [r for r in rows if r["batch_id"] == selected_batch]

    by_harness: dict[str, list[dict[str, Any]]] = {}
    task_map: dict[str, dict[str, dict[str, Any]]] = {}
    for r in filtered:
        h = r["harness_name"]
        t = r["task_id"]
        by_harness.setdefault(h, []).append(r)
        cell = {
            "passed": bool(r["passed"]),
            "cost_usd": float(r["cost_usd"]),
            "steps": int(r["steps"]),
            "duration_sec": float(r["duration_sec"]),
            "failure_cause": r["failure_cause"],
            "trace_run_id": r.get("trace_run_id"),
            "trial_num": int(r["trial_num"]),
        }
        # Prefer first trial for grid display unless a newer run exists
        task_map.setdefault(t, {})[h] = cell

    harnesses: list[dict[str, Any]] = []
    for name in sorted(by_harness.keys()):
        items = by_harness[name]
        n = len(items)
        passed = sum(1 for x in items if x["passed"])
        ci_lo, ci_hi = _wilson_ci(passed, n)
        total_cost = sum(float(x["cost_usd"]) for x in items)
        failure_causes: dict[str, int] = {}
        for x in items:
            if not x["passed"]:
                cause = x["failure_cause"] or "unknown"
                failure_causes[cause] = failure_causes.get(cause, 0) + 1
        durations = [float(x["duration_sec"]) for x in items]
        harnesses.append(
            {
                "harness_name": name,
                "model": items[0]["model"],
                "n_trials": n,
                "n_passed": passed,
                "solve_rate": round(passed / n, 4) if n else 0.0,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "cost_per_attempt_usd": round(total_cost / n, 5) if n else 0.0,
                "cost_per_solved_task_usd": round(total_cost / passed, 5) if passed > 0 else None,
                "median_input_tokens": int(statistics.median(int(x["input_tokens"]) for x in items)),
                "median_cached_tokens": int(statistics.median(int(x["cached_tokens"]) for x in items)),
                "median_output_tokens": int(statistics.median(int(x["output_tokens"]) for x in items)),
                "median_steps": float(statistics.median(int(x["steps"]) for x in items)),
                "median_duration_sec": round(float(statistics.median(durations)), 2),
                "p90_duration_sec": round(_percentile(durations, 0.9), 2),
                "failure_causes": failure_causes,
            }
        )

    tasks = [{"task_id": tid, "results": task_map[tid]} for tid in sorted(task_map.keys())]
    return {
        "batch_id": selected_batch,
        "available_batches": batches,
        "harnesses": harnesses,
        "tasks": tasks,
        "total_rows": len(filtered),
    }
