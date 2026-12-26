# OneClarity Agent Harness: Design Note

## Summary

OneClarity is a pure-Python coding-agent harness built without an agent framework. Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks ([task list](../benchmarks/selected_tasks.json)), frozen v1 (`2185f80`) earned a statistically verified **Cheaper** verdict over Pi ($0.348 vs. $1.025 per solved task) and tied `mini-swe-agent` at 26% lower total cost ($4.53 vs. $6.15). Guided by HarnessTax (Pan et al., [arXiv:2612.05657v1](https://arxiv.org/abs/2612.05657v1)), the design prioritizes execution control, isolation, and cost discipline. Post-freeze reliability fixes from a 30-task v2 ablation (`6badc48`) are merged on `main` (`bb38f18`) without altering the v1 prompt or context policy.

## Architecture and key decisions

OneClarity keeps the reference architecture and splits the sandbox into a dual `SandboxBackend` (`DockerSandboxBackend`, `HarborSandboxBackend`) so the live UI and Terminal-Bench share one `AgentLoop`:

* **Control loop and provider interface:** `AgentLoop` owns context assembly, `BaseModelProvider` calls, strict Pydantic tool validation (`extra="forbid"`), permissions, execution, checkpoints, budgets, and verification. `TokenUsage` splits input, cached, and output tokens across OpenAI, Anthropic, and Bedrock Converse. Same-role turns merge automatically; malformed tool JSON returns a validation error for self-correction; `STATIC_SYSTEM_PROMPT` stays immutable for KV-cache stability, with `cachePoint` / `cache_control` support and automatic fallback for Qwen3-Coder.
* **Hardened sandbox and in-container file ops:** Five tools (`read_file`, `write_file`, `edit_file`, `search`, `run_command`) run inside isolated containers (`network_mode="none"`, CPU/memory/PID caps, no swap, `cap_drop=["ALL"]`, `no-new-privileges`, uid `1000`). File tools run inside the container via base64 JSON and `python3 -c` with `Path.resolve()` confinement against symlink and `..` escapes. Commands use `timeout -k 2` plus host `asyncio.wait_for`; Compose shares one named volume across sibling containers.
* **Context, loop guards, and verification:** Tool outputs truncate 60% head / 40% tail (`6,000` chars) at ingestion while full outputs persist in SQLite. Compaction fires at 75%, keeping the task and atomic tool-call/result groups via zero-cost deterministic summaries. `BudgetManager` enforces step, cost, wall-clock, 3x identical-action, and 2-step oscillation limits using SHA-256 hashes. Interactive mode gates risky commands in SQLite `approvals`; local runs detect tests while Harbor runs its held-out verifier.
* **SQLite WAL traces and crash resume:** WAL stores runs, events (including exact `model_input`), checkpoints, approvals, and benchmark results. WebSockets replay via `after_event_id` across refreshes. Persistent containers let `AgentLoop.resume()` reattach after `SIGKILL` with persisted `elapsed_seconds` (`bb38f18`).

## Alternatives rejected

| Alternative | Reason rejected |
|---|---|
| Agent frameworks | Disallowed by rubric; a handwritten loop keeps tool pairing, budgets, permissions, and resume explicit. |
| Host-side file I/O | Path-string checks allow symlink escapes; in-container `Path.resolve()` enforces confinement. |
| Subagent fan-out | HarnessTax TB2 ablations showed 3.0x cost with no solve-rate gain and repeated file reads. |
| LLM-based compaction | Adds API latency and cost per compaction; deterministic Python summaries are instant and free. |
| Stale masking & unconditional nudges | Tested in 30-task v2 ablation (`6badc48`): cut median input (183,776) but caused re-reads and destructive edits, dropping solves 13/30 -> 9/30 ($0.497/solved); also breaks prompt caching. |
| Other Bedrock benchmark models | Mistral Large 3 lacks explicit `cachePoint` on Converse and Nova skips tool caching with higher coding floor-effect risk; Claude multiplies 120-trial spend. Qwen3-Coder hits the 37-47% signal band. |
| Polling / external trace DB | WebSockets and SQLite WAL deliver sub-second streaming and single-command `docker compose up`. |

## Known weaknesses, v2 ablation, and next steps

Frozen Harbor caps (80 steps, 840s fallback since `AgentContext` omits task timeouts, $1.00, 120s/300s cmd timeout) replaced 35-step / 480s caps from an archived 11-task run; local/UI limits were unchanged.

* **Resolved post-freeze (`6badc48` -> `bb38f18`):** Frozen v1 (`2185f80`) checked 840s only between turns (3 builds hit 878-944s), reset elapsed time on resume, and lacked Bedrock transport backoff (10 raw exceptions). In the 30-task `6badc48` ablation, `httpx`/botocore transport retries, active timeout clamping (`remaining - 5s`, `<10s` guard, `check_time_limit()`), and persisted `elapsed_seconds` cut exceptions 10 -> 0 and overshoots 3 -> 0; only these reliability fixes were ported to `main` (`bb38f18`).
* **Remaining weaknesses:** (1) At 0% caching, v1 median input (228,755) exceeded Pi (197,103) and `mini-swe-agent` (191,558). (2) Harbor disables test auto-detection, yielding 11 `false "done"` misses without a safe verification gate. (3) Deterministic compaction drops nuance, `len(json)//4` has ~10-25% variance, regex permissions are not an AST parser, and loop hashing misses 3-step cycles. (4) 1x/task at concurrency 1 on an 8 GB Mac widens CIs; omitting Claude Code / Codex CLI is a documented departure under Bedrock Qwen3-Coder.
* **Next steps:** Test an isolated, edit-free self-check gate (without masking), benchmark a cached Claude/OpenAI model using existing cache breakpoints, and add SQLite cross-run repo memory (disabled in Harbor).
