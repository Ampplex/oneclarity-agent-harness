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

## Known weaknesses, v2 ablation, and next steps

Frozen Harbor caps (80 steps, 840s fallback since `AgentContext` omits task timeouts, $1.00, 120s/300s cmd timeout) replaced 35-step / 480s caps from an archived 11-task run; local/UI limits were unchanged. Weaknesses in `2185f80`:

1. **Timeouts & transport:** Checked 840s between turns (three builds hit 878-944s) and lacked Bedrock retry backoff (10 raw transport exceptions).
2. **Input overhead at 0% caching:** Median input was 228,755 tokens/task vs. 197,103 (Pi) and 191,558 (`mini-swe-agent`); uncached context bills at full rate.
3. **Heuristics & test-free repos:** Harbor disables test auto-detection with no pre-stop self-check gate (11 `false "done"` misses). Deterministic compaction drops nuance, `len(json)//4` has ~10-25% variance, regex permissions are not an AST parser, and loop hashing misses 3-step cycles.
4. **Evaluation scope:** Concurrency 1, 1x/task on an 8 GB Mac widens CIs; omitting the Claude/GPT baseline is a documented departure under Bedrock Qwen3-Coder.

**v2 ablation (`6badc48`) & next steps:** Testing Bedrock backoff, active timeout clamping, persisted resume time, stale-output masking, and a one-shot self-check nudge cut exceptions (10 to 0), stopped wall-clock overshoots, and lowered median input (183,776), but regressed solves to 9/30 ($4.47 total, $0.497/solved). Only the reliability fixes were ported to `main`; next steps are isolated self-check tuning and cross-run memory.
