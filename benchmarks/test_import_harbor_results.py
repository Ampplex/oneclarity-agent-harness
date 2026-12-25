import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchmarks.import_harbor_results import (
    add_verifier_event,
    copy_native_trace,
    count_model_calls,
    add_failure_event,
    ensure_schema,
    get_reward,
    import_trajectory_trace,
    normalized_cost,
    sync_native_run_status,
)


class ImportHarborResultsTests(unittest.TestCase):
    def test_normalized_cost_uses_uncached_and_cached_rates(self) -> None:
        cost = normalized_cost(1_000_000, 200_000, 100_000, 0.45, 0.45, 1.80)
        self.assertAlmostEqual(cost, 0.63)

    def test_reward_classifies_verifier_and_setup_failures(self) -> None:
        self.assertEqual(
            get_reward(
                {"reward_valid": True, "verifier_result": {"rewards": {"reward": 1.0}}},
                Path("."),
            ),
            (True, "none", None),
        )
        self.assertEqual(
            get_reward(
                {
                    "reward_valid": False,
                    "exception_info": {"exception_type": "AgentSetupTimeoutError"},
                },
                Path("."),
            ),
            (False, "budget", "AgentSetupTimeoutError"),
        )
        self.assertEqual(
            get_reward(
                {"reward_valid": True, "verifier_result": {"rewards": {"reward": 0.0}}},
                Path("."),
            ),
            (False, "wrong fix", None),
        )

    def test_reward_classifies_declared_completion_and_context_loss(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            trajectory_path = trial_dir / "agent" / "trajectory.json"
            trajectory_path.write_text(
                json.dumps({"steps": [{"source": "agent", "message": "Done.", "tool_calls": []}]})
            )
            result = {
                "reward_valid": True,
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
            self.assertEqual(get_reward(result, trial_dir), (False, 'false "done"', None))
            result["exception_info"] = {
                "exception_type": "ValidationException",
                "exception_message": "Prompt exceeds maximum context length",
            }
            self.assertEqual(get_reward(result, trial_dir), (False, "context lost", "ValidationException"))

    def test_mini_swe_submission_marker_counts_as_declared_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            trajectory_path = trial_dir / "agent" / "trajectory.json"
            trajectory_path.write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "message": "Submitting my final result.",
                                "tool_calls": [
                                    {
                                        "function_name": "bash",
                                        "arguments": {
                                            "command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                                        },
                                    }
                                ],
                                "observation": {
                                    "results": [
                                        {
                                            "extra": {"is_error": False},
                                            "content": "action was not executed",
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                )
            )
            result = {
                "reward_valid": True,
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
            self.assertEqual(get_reward(result, trial_dir), (False, 'false "done"', None))
            trajectory = json.loads(trajectory_path.read_text())
            trajectory["steps"][0]["tool_calls"][0]["arguments"]["command"] = "echo finished"
            trajectory_path.write_text(json.dumps(trajectory))
            self.assertEqual(get_reward(result, trial_dir), (False, "wrong fix", None))

    def test_only_final_unrecovered_tool_error_uses_tool_error_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            trajectory_path = trial_dir / "agent" / "trajectory.json"
            base_result = {
                "reward_valid": True,
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
            trajectory_path.write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "tool_calls": [{"tool_call_id": "bad"}],
                                "observation": {
                                    "results": [
                                        {
                                            "source_call_id": "bad",
                                            "extra": {"is_error": True},
                                        }
                                    ]
                                },
                            },
                            {
                                "source": "agent",
                                "message": "Done.",
                                "tool_calls": [],
                                "observation": {
                                    "results": [
                                        {
                                            "source_call_id": "good",
                                            "extra": {"is_error": False},
                                        }
                                    ]
                                },
                            },
                        ]
                    }
                )
            )
            self.assertEqual(get_reward(base_result, trial_dir), (False, 'false "done"', None))
            trajectory = json.loads(trajectory_path.read_text())
            trajectory["steps"][-1]["observation"]["results"][0]["extra"]["is_error"] = True
            trajectory_path.write_text(json.dumps(trajectory))
            self.assertEqual(get_reward(base_result, trial_dir), (False, "tool error", None))

    def test_native_no_tests_verification_does_not_count_as_passing_tests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            trace_path = trial_dir / "agent" / "trace.db"
            db = sqlite3.connect(trace_path)
            ensure_schema(db)
            db.execute(
                "INSERT INTO runs (run_id,task,repo_path,provider,model,status,created_at,updated_at) "
                "VALUES ('run','task','/repo','bedrock','qwen','COMPLETED','now','now')"
            )
            db.execute(
                "INSERT INTO events (run_id,step_number,event_type,payload_json,created_at) "
                "VALUES ('run',4,'model_call',?,'now')",
                (json.dumps({"tool_calls": []}),),
            )
            db.execute(
                "INSERT INTO events (run_id,step_number,event_type,payload_json,created_at) "
                "VALUES ('run',4,'verification',?,'now')",
                (json.dumps({"passed": True, "command": "Completed (no tests detected)"}),),
            )
            db.commit()
            db.close()
            result = {
                "reward_valid": True,
                "verifier_result": {"rewards": {"reward": 0.0}},
                "agent_result": {"metadata": {"trace_db": str(trace_path)}},
            }
            self.assertEqual(get_reward(result, trial_dir), (False, 'false "done"', None))

    def test_unwrapped_successful_atif_test_output_counts_as_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            (trial_dir / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "source": "agent",
                                "tool_calls": [
                                    {
                                        "tool_call_id": "test-call",
                                        "function_name": "bash",
                                        "arguments": {"command": "pytest -q"},
                                    }
                                ],
                                "observation": {
                                    "results": [
                                        {
                                            "source_call_id": "test-call",
                                            "content": "3 passed in 1.2s",
                                            "extra": {"is_error": False},
                                        }
                                    ]
                                },
                            },
                            {"source": "agent", "message": "Done.", "tool_calls": []},
                        ]
                    }
                )
            )
            result = {
                "reward_valid": True,
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
            self.assertEqual(get_reward(result, trial_dir), (False, "wrong fix", None))

    def test_imported_trajectory_trace_is_browsable_and_has_verifier_event(self) -> None:
        steps = [
            {"step_id": 1, "source": "system", "message": "system prompt"},
            {"step_id": 2, "source": "user", "message": "Implement the task."},
            {
                "step_id": 3,
                "timestamp": "2026-01-01T00:00:00Z",
                "source": "agent",
                "message": "Inspecting files.",
                "tool_calls": [
                    {
                        "tool_call_id": "call-1",
                        "function_name": "bash",
                        "arguments": {"command": "ls"},
                    }
                ],
                "metrics": {"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 2},
                "observation": {
                    "results": [
                        {
                            "source_call_id": "call-1",
                            "content": "file.txt",
                            "extra": {"tool_name": "bash", "is_error": False},
                        }
                    ]
                },
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            trial_dir = Path(temp_dir)
            (trial_dir / "agent").mkdir()
            (trial_dir / "agent" / "trajectory.json").write_text(json.dumps({"steps": steps}))
            db = sqlite3.connect(":memory:")
            db.row_factory = sqlite3.Row
            ensure_schema(db)
            run_id, step_count = import_trajectory_trace(
                db,
                trial_dir,
                "sample-task",
                "qwen-test",
                False,
                "wrong_fix",
                0.00001,
                "2026-01-01T00:00:00Z",
                0.45,
                0.45,
                1.80,
            )
            add_verifier_event(db, run_id, False, "2026-01-01T00:01:00Z", step_count)
            events = db.execute(
                "SELECT event_type,payload_json FROM events WHERE run_id = ? ORDER BY event_id",
                (run_id,),
            ).fetchall()
            model_call = json.loads(next(row["payload_json"] for row in events if row["event_type"] == "model_call"))
            self.assertEqual(step_count, 1)
            self.assertEqual(model_call["model_input"]["system_prompt"], "system prompt")
            self.assertEqual(model_call["tool_calls"][0]["name"], "bash")
            self.assertEqual(
                db.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()["status"],
                "FAILED",
            )
            self.assertTrue(
                any(
                    row["event_type"] == "verification"
                    and json.loads(row["payload_json"])["passed"] is False
                    and db.execute(
                        "SELECT step_number FROM events WHERE run_id=? AND event_type='verification'",
                        (run_id,),
                    ).fetchone()["step_number"] == 1
                    for row in events
                )
            )

    def test_native_trace_is_failed_and_verifier_is_at_final_model_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.db"
            source = sqlite3.connect(trace_path)
            source.row_factory = sqlite3.Row
            ensure_schema(source)
            source.execute(
                "INSERT INTO runs (run_id,task,repo_path,provider,model,status,created_at,updated_at) "
                "VALUES ('native-run','task','/repo','bedrock','qwen','COMPLETED','now','now')"
            )
            source.execute(
                "INSERT INTO events (run_id,step_number,event_type,payload_json,created_at) "
                "VALUES ('native-run',7,'model_call','{}','now')"
            )
            source.commit()

            destination = sqlite3.connect(":memory:")
            destination.row_factory = sqlite3.Row
            ensure_schema(destination)
            run_id = copy_native_trace(destination, trace_path)
            self.assertEqual(run_id, "native-run")
            self.assertEqual(count_model_calls(destination, run_id), 7)
            sync_native_run_status(destination, run_id, False, "later", 0.25)
            add_failure_event(
                destination,
                run_id,
                {"exception_type": "ToolSchemaError", "exception_message": "bad schema"},
                "tool error",
                "later",
                7,
            )
            add_verifier_event(destination, run_id, False, "later", 7)
            run = destination.execute(
                "SELECT status,total_cost_usd FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            verifier = destination.execute(
                "SELECT step_number FROM events WHERE run_id = ? AND event_type = 'verification'",
                (run_id,),
            ).fetchone()
            self.assertEqual(run["status"], "FAILED")
            self.assertEqual(run["total_cost_usd"], 0.25)
            self.assertEqual(verifier["step_number"], 7)
            failure = destination.execute(
                "SELECT payload_json FROM events WHERE run_id=? AND event_type='error'",
                (run_id,),
            ).fetchone()
            self.assertEqual(json.loads(failure["payload_json"])["exception_type"], "ToolSchemaError")


if __name__ == "__main__":
    unittest.main()
