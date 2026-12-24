import sqlite3
import unittest
from collections import defaultdict

from benchmarks.analyze import paired_bootstrap, summarize_harness


def row(
    task: str,
    passed: int,
    cost: float,
    failure: str = "none",
    steps: int = 1,
    input_tokens: int = 100,
    cached_tokens: int = 0,
    output_tokens: int = 20,
    duration: float = 10.0,
) -> sqlite3.Row:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE run (task_id TEXT, passed INTEGER, cost_usd REAL, failure_cause TEXT, "
        "steps INTEGER, input_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER, duration_sec REAL)"
    )
    db.execute(
        "INSERT INTO run VALUES (?,?,?,?,?,?,?,?,?)",
        (task, passed, cost, failure, steps, input_tokens, cached_tokens, output_tokens, duration),
    )
    return db.execute("SELECT * FROM run").fetchone()


class AnalyzeTests(unittest.TestCase):
    def test_summary_has_required_token_time_and_failure_metrics(self) -> None:
        items = [
            row("a", 1, 0.1, steps=4, input_tokens=100, cached_tokens=10, output_tokens=20, duration=5),
            row("b", 0, 0.2, "wrong fix", steps=8, input_tokens=200, cached_tokens=20, output_tokens=40, duration=15),
            row("c", 0, 0.3, "budget", steps=12, input_tokens=300, cached_tokens=30, output_tokens=60, duration=25),
        ]
        summary = summarize_harness(items)
        self.assertEqual(summary["median_steps"], 8)
        self.assertEqual(summary["median_tokens"], {"input": 200, "cached": 20, "output": 40})
        self.assertEqual(summary["time_sec"], {"median": 15, "p90": 23.0})
        self.assertEqual(
            summary["failure_causes"],
            {
                "wrong fix": 1,
                "context lost": 0,
                "tool error": 0,
                "budget": 1,
                'false "done"': 0,
            },
        )

    def test_paired_cost_per_solved_is_minus_1_335_not_attempt_difference(self) -> None:
        rows_by_task = defaultdict(dict)
        pairs = {
            "both": (1, 1),
            "ours-only": (1, 0),
            "baseline-only": (0, 1),
        }
        for task, (ours, baseline) in pairs.items():
            rows_by_task[task]["oneclarity"] = [row(task, ours, 0.01)]
            rows_by_task[task]["pi"] = [row(task, baseline, 0.9)]

        result = paired_bootstrap(
            rows_by_task,
            "oneclarity",
            "pi",
            samples=2_000,
            seed=42,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["only_ours_solved"], ["ours-only"])
        self.assertEqual(result["only_baseline_solved"], ["baseline-only"])
        self.assertAlmostEqual(
            result["cost_per_solved_difference_a_minus_b"]["estimate"],
            -1.335,
        )
        self.assertIsNotNone(result["cost_per_solved_difference_a_minus_b"]["ci95"])
        self.assertEqual(result["verdict"], "Cheaper")


if __name__ == "__main__":
    unittest.main()
