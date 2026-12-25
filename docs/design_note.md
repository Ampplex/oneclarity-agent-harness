# OneClarity Agent Harness: Design Note

## Summary

OneClarity is a pure-Python coding-agent harness built without an agent framework. Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks ([task list](../benchmarks/selected_tasks.json)), it was statistically **Cheaper** than Pi ($0.348 vs. $1.025 per solved task) and statistically tied with `mini-swe-agent`, at 26% lower total cost ($4.53 vs. $6.15). Runtime is frozen at `2185f80`. Following HarnessTax (Pan et al., [arXiv:2612.05657v1](https://arxiv.org/abs/2612.05657v1)), the design prioritizes execution control, isolation, and cost discipline.

## Architecture and key decisions

The harness retains the reference architecture, extending the sandbox into a dual `SandboxBackend` (`DockerSandboxBackend`, `HarborSandboxBackend`) so UI runs and benchmarks share one `AgentLoop`:

* **Control loop and provider interface:** `AgentLoop` handles context, `BaseModelProvider` calls, strict Pydantic schemas (`extra="forbid"`), permissions, execution, checkpoints, budgets, and verification. `TokenUsage` normalizes input, cached, and output tokens across OpenAI, Anthropic, and Bedrock. Same-role turns merge; malformed tool JSON returns a validation error for correction; `STATIC_SYSTEM_PROMPT` stays fixed for KV-cache stability, with a `cachePoint` fallback for Qwen3-Coder.
* **Hardened sandbox and in-container file operations:** Five tools (`read_file`, `write_file`, `edit_file`, `search`, `run_command`) run in isolated containers with networking disabled, CPU/memory/PID limits, swap disabled, dropped capabilities, no-new-privileges, and uid `1000`. File tools use base64 JSON and `python3 -c` inside the container, with `Path.resolve()` confinement against symlink and `..` escapes. Commands use `timeout -k 2` plus host `asyncio.wait_for`; Compose shares a named volume across sibling containers.
* **Context, loop guards, and verification:** Outputs retain 60% head / 40% tail while full output persists in SQLite. Compaction triggers at 75%, preserves the task and atomic tool-call/result groups, and uses zero-cost deterministic summaries. `BudgetManager` detects step, cost, time, three-identical-action, and two-step oscillation limits with canonical SHA-256 hashes. Interactive mode gates risky commands; local runs detect tests, Harbor uses its held-out verifier.
* **SQLite traces and crash resume:** WAL stores runs, events (including exact `model_input`), checkpoints, approvals, and benchmark results. WebSocket `after_event_id` replay survives refreshes. Containers persist so `AgentLoop.resume()` can reattach after `SIGKILL` and continue from a checkpoint.

## Alternatives rejected

| Alternative | Reason rejected |
|---|---|
| Agent frameworks | The rubric assesses the loop; handwritten code keeps context, budgets, permissions, and resume explicit. |
| Host-side file I/O | Path-string checks allow symlink escapes; in-container `Path.resolve()` confines paths. |
| Subagent fan-out | HarnessTax found 3.0x cost with no detectable solve-rate gain. |
| Per-turn trimming / early compaction | Can disrupt prompt caching; HarnessTax found early compaction can raise cost and reduce success. |
| Polling / external trace database | WebSockets and SQLite WAL keep live updates self-contained. |

## Known weaknesses and next steps

Frozen Harbor caps (80 steps, 840 seconds because `AgentContext` omits per-task timeouts, $1.00, and 120/300-second command timeouts) replaced tighter 35-step / 480-second caps from an archived 11-task run; local/UI limits were unchanged. Weaknesses in frozen runtime `2185f80`:

1. **Timeout and transport:** The 840-second cap checks between turns (three builds ran 878-944 seconds); Bedrock lacked DNS/connectivity backoff (10 raw transport exceptions).
2. **Input overhead:** Median input was 228,755 tokens/task vs. 197,103 (Pi) and 191,558 (`mini-swe-agent`); uncached context bills at full rate.
3. **Heuristics and test-free repos:** Harbor has no pre-stop self-check gate when test detection is disabled (11 `false "done"` classifications). Compaction can drop nuance; `len(json)//4` estimates tokens with 10-25% variance; regex permissions are not a shell AST parser; loop hashing misses three-step cycles; `start_monotonic` resets on resume.
4. **Evaluation scope:** One run/task at concurrency 1 on an 8 GB Apple Silicon host widens confidence intervals; omitting the Claude/GPT baseline is a documented departure.

**Next steps (v2, separate from frozen v1):** Test a ~2K-token head/tail cap and stale-output masking when prompt caching is unsupported; add a pre-stop self-check nudge; clamp shell timeouts to remaining budget; persist elapsed time across resume; add Bedrock backoff; then ablate v2 on the same 30 tasks.
