# AI-use note

AI assistance was used to inspect the assignment and repository, implement and refine the Python harness and benchmark utilities, add focused tests, and draft these notes. Recent AI-assisted changes include Bedrock transient-error retries, Qwen3-Coder pricing and cache-marker handling, the general contract-checking system prompt, the Harbor smoke runner, Oracle task selection, and provider tests. No agent framework was used for the control loop.

The owner supplied the assignment and selected Qwen3-Coder on AWS Bedrock, configured the existing local credential source, and authorized the live tests and smoke runs. Credential values were loaded in-process and were not printed, copied into source, or committed.

Checks performed:

- The focused Bedrock/provider test file passed: 10 tests.
- The benchmark importer and analysis tests passed: 10 tests total. The paired cost-per-solved regression case explicitly asserts `oneclarity - pi = -$1.335` on its three-task fixture.
- Live Qwen Bedrock Pass #1 and Pass #4 passed; Pass #4 compacted the context five times.
- Harbor Terminal-Bench 2.1 smoke results on the same `kv-store-grpc` task: OneClarity passed its single retest after initially failing; Pi passed 1/1; mini-swe-agent passed 1/1 after its setup timeout was doubled.
- The smoke traces and held-out verifier output were inspected. The first OneClarity failure was a protobuf request-field mismatch (`val` vs. expected `value`), not a repository-access or server-start failure.

These are focused and smoke checks, not the final benchmark. The deterministic seed-42 sample from Harbor's `terminal-bench/terminal-bench-2-1` dataset is complete: 35 of 40 candidates passed Oracle, and the first 30 passing tasks are frozen with per-task SHA-256 references in `benchmarks/selected_tasks.json`. Seven trials that failed because the Docker daemon was unavailable and three unfinished trials were rerun after the laptop restart; all ten reruns passed. The five exclusions were two verifier timeouts, one Oracle reward 0, one Oracle process error, and one environment-start timeout. An initial OneClarity v1 sweep was stopped after 11 tasks (2 passed, 9 failed) when trace review exposed 35-step and 480-second limits, short command timeouts, and an absolute-path handling issue. The clean v2 uses Harbor-only caps of 80 steps, 840 seconds, $1.00, and a 120-second default/300-second maximum command timeout, with the three-identical-call guard retained. Local/UI limits remain unchanged. The task set remains unchanged; v1 results are archived separately. The final report must use the complete per-task traces and failures and must not describe smoke outcomes as benchmark conclusions.
