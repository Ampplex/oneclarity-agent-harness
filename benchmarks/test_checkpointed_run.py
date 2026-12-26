import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.run_checkpointed_benchmark import (
    load_or_create_checkpoint,
    run,
    sync_checkpoint,
)


class CheckpointedRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.tasks = [f"terminal-bench/task-{index:02d}" for index in range(30)]
        self.tasks_file = self.root / "selected_tasks.json"
        self.tasks_file.write_text(
            json.dumps(
                {
                    "oracle_verification": "passed",
                    "tasks": self.tasks,
                    "task_checksums": {task: f"checksum-{index}" for index, task in enumerate(self.tasks)},
                }
            )
        )
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir()
        self.checkpoint_path = self.jobs_dir / "checkpoint.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def checkpoint(self):
        return load_or_create_checkpoint(
            self.checkpoint_path,
            "batch-a",
            "oneclarity",
            "qwen-test",
            "terminal-bench/terminal-bench-2-1",
            self.tasks_file,
        )

    def write_result(self, trial_name: str, task: str, **fields) -> Path:
        result_dir = self.jobs_dir / "job-a" / trial_name
        result_dir.mkdir(parents=True)
        path = result_dir / "result.json"
        path.write_text(json.dumps({"task_name": task, **fields}))
        return path

    def test_resume_skips_only_finished_trials_and_records_failures(self) -> None:
        self.write_result(
            "task-00__a",
            self.tasks[0],
            finished_at="2026-01-01T00:01:00Z",
            reward_valid=True,
            verifier_result={"rewards": {"reward": 1.0}},
        )
        self.write_result(
            "task-01__b",
            self.tasks[1],
            finished_at="2026-01-01T00:01:00Z",
            reward_valid=False,
            exception_info={"exception_type": "AgentSetupTimeoutError"},
        )
        self.write_result(
            "task-02__partial",
            self.tasks[2],
            finished_at=None,
            reward_valid=False,
        )

        checkpoint = self.checkpoint()
        pending = sync_checkpoint(checkpoint, self.checkpoint_path, self.jobs_dir)

        self.assertEqual(len(pending), 28)
        self.assertNotIn(self.tasks[0], pending)
        self.assertNotIn(self.tasks[1], pending)
        self.assertIn(self.tasks[2], pending)
        saved = json.loads(self.checkpoint_path.read_text())
        self.assertEqual(saved["task_results"]["task-00"]["passed"], True)
        self.assertEqual(saved["task_results"]["task-01"]["exception_type"], "AgentSetupTimeoutError")

    def test_checkpoint_refuses_model_or_task_set_changes(self) -> None:
        self.checkpoint()
        with self.assertRaisesRegex(ValueError, "identity differs"):
            load_or_create_checkpoint(
                self.checkpoint_path,
                "batch-a",
                "oneclarity",
                "different-model",
                "terminal-bench/terminal-bench-2-1",
                self.tasks_file,
            )
        changed = json.loads(self.tasks_file.read_text())
        changed["tasks"][0] = "terminal-bench/changed-task"
        self.tasks_file.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "identity differs"):
            self.checkpoint()

    def test_checkpoint_rejects_duplicate_finished_attempts(self) -> None:
        for suffix in ("a", "b"):
            self.write_result(
                f"task-00__{suffix}",
                self.tasks[0],
                finished_at="2026-01-01T00:01:00Z",
                reward_valid=True,
                verifier_result={"rewards": {"reward": 1.0}},
            )
        with self.assertRaisesRegex(ValueError, "Multiple finished attempts"):
            sync_checkpoint(self.checkpoint(), self.checkpoint_path, self.jobs_dir)

    def test_interrupted_run_resumes_only_tasks_without_finished_results(self) -> None:
        invocations = []

        class FakeProcess:
            def __init__(self, command, env=None):
                tasks = [
                    command[index + 1]
                    for index, value in enumerate(command[:-1])
                    if value == "--include-task-name"
                ]
                invocations.append(tasks)
                attempted = tasks[:1] if len(invocations) == 1 else tasks
                job_name = command[command.index("--job-name") + 1]
                for index, task in enumerate(attempted):
                    trial_dir = self.jobs_dir / job_name / f"task__{index}"
                    trial_dir.mkdir(parents=True)
                    (trial_dir / "result.json").write_text(
                        json.dumps(
                            {
                                "task_name": task,
                                "finished_at": "2026-01-01T00:01:00Z",
                                "reward_valid": True,
                                "verifier_result": {"rewards": {"reward": 1.0}},
                            }
                        )
                    )
                self.exit_code = 17 if len(invocations) == 1 else 0

            def poll(self):
                return self.exit_code

            def wait(self):
                return self.exit_code

        FakeProcess.jobs_dir = self.jobs_dir
        args = argparse.Namespace(
            n_concurrent=1,
            jobs_dir=self.jobs_dir,
            batch_id="batch-a",
            harness="oneclarity",
            model="qwen-test",
            dataset="terminal-bench/terminal-bench-2-1",
            tasks_file=self.tasks_file,
            agent="oneclarity-agent",
            env_file=None,
            setup_timeout_multiplier=None,
        )
        with patch("benchmarks.run_checkpointed_benchmark.subprocess.Popen", FakeProcess):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run(args), 17)
                self.assertEqual(run(args), 0)
                self.assertEqual(run(args), 0)

        self.assertEqual(len(invocations[0]), 30)
        self.assertEqual(len(invocations[1]), 29)
        self.assertNotIn(invocations[0][0], invocations[1])
        self.assertEqual(len(invocations), 2)

    def test_run_uses_provider_from_env_file(self) -> None:
        env_file = self.root / ".env"
        env_file.write_text(
            "BENCHMARK_PROVIDER=anthropic\nANTHROPIC_API_KEY=test-key\n"
        )
        captured = {}

        class FakeProcess:
            def __init__(self, command, env=None):
                captured["command"] = command
                captured["env"] = env

            def poll(self):
                return 0

            def wait(self):
                return 0

        args = argparse.Namespace(
            n_concurrent=1,
            jobs_dir=self.jobs_dir,
            batch_id="anthropic-batch",
            harness="oneclarity",
            model="claude-sonnet-4-5-20250929",
            dataset="terminal-bench/terminal-bench-2-1",
            tasks_file=self.tasks_file,
            agent="oneclarity-agent",
            env_file=str(env_file),
            setup_timeout_multiplier=None,
        )
        with (
            patch.dict("os.environ", {"BENCHMARK_PROVIDER": ""}),
            patch("benchmarks.run_checkpointed_benchmark.subprocess.Popen", FakeProcess),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run(args), 0)

        command = captured["command"]
        env = captured["env"]
        self.assertEqual(command[command.index("--model") + 1], "anthropic/claude-sonnet-4-5-20250929")
        self.assertEqual(env["ANTHROPIC_API_KEY"], "test-key")


if __name__ == "__main__":
    unittest.main()
