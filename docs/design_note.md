# OneClarity Agent Harness: Design Note

## Summary

OneClarity is a pure-Python coding-agent harness built without an agent framework. Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks ([task list](../benchmarks/selected_tasks.json)), frozen v1 (`2185f80`) earned a statistically verified **Cheaper** verdict over Pi ($0.348 vs. $1.025/solved) and tied `mini-swe-agent` at 26% lower total spend ($4.53 vs. $6.15). Guided by HarnessTax (Pan et al., [arXiv:2612.05657v1](https://arxiv.org/abs/2612.05657v1)), it prioritizes execution control, isolation, and cost discipline. Post-freeze reliability fixes (`bb38f18`) and config-driven benchmark provider routing are on `main` without altering v1's prompt or context policy.

## Architecture and key decisions

OneClarity keeps the reference architecture and splits the sandbox into a dual `SandboxBackend` (`DockerSandboxBackend`, `HarborSandboxBackend`) so the UI and Terminal-Bench share one `AgentLoop`:

* **Control loop & provider interface:** `AgentLoop` owns context assembly, `BaseModelProvider` calls, strict Pydantic schemas (`extra="forbid"`), permissions, execution, checkpoints, budgets, and verification. `TokenUsage` splits input, cached, and output tokens across OpenAI, Anthropic, and Bedrock; provider switching is config-driven in the UI and Harbor runner (`BENCHMARK_PROVIDER` or `provider/model`). Same-role turns merge; malformed tool JSON returns a validation error; `STATIC_SYSTEM_PROMPT` stays fixed for KV-cache stability, with `cachePoint`/`cache_control` support and Qwen3-Coder fallback.
* **Hardened sandbox & file ops:** Five tools (`read_file`, `write_file`, `edit_file`, `search`, `run_command`) run inside isolated containers (`network_mode="none"`, CPU/memory/PID caps, no swap, `cap_drop=["ALL"]`, `no-new-privileges`, uid `1000`). File tools run in-container via base64 JSON and `python3 -c` with `Path.resolve()` confinement against symlink/`..` escapes. Commands use `timeout -k 2` plus host `asyncio.wait_for`; Compose shares one named volume across sibling containers.
* **Context, loop guards, & verification:** Tool outputs truncate 60% head / 40% tail (`6,000` chars) while full outputs persist in SQLite. Compaction fires at 75%, keeping the task and atomic tool-call/result groups via zero-cost deterministic summaries. `BudgetManager` enforces step, cost, wall-clock, 3x identical-action, and 2-step oscillation limits via SHA-256 hashes. Interactive mode gates risky commands in SQLite `approvals`; local runs detect tests while Harbor runs its held-out verifier.
* **SQLite WAL traces & crash resume:** WAL stores runs, events (including exact `model_input`), checkpoints, approvals, and benchmarks. WebSockets replay via `after_event_id` across refreshes. Persistent containers let `AgentLoop.resume()` reattach after `SIGKILL` with persisted `elapsed_seconds` (`bb38f18`).

## Alternatives rejected

| Alternative | Reason rejected |
|---|---|
| Agent frameworks | Disallowed by rubric; handwritten code keeps tool pairing, budgets, permissions, and resume explicit. |
| Host-side file I/O | Path-string checks miss symlink escapes; in-container `Path.resolve()` enforces confinement. |
| Subagent fan-out | HarnessTax TB2 ablations showed 3.0x cost with no solve-rate gain and repeated reads. |
| LLM compaction | Adds latency and API cost per compaction; deterministic Python summaries are instant and free. |
| Stale masking & nudges | Tested in 30-task v2 ablation (`6badc48`): cut median input (183,776) but caused re-reads/destructive edits, dropping solves 13/30 -> 9/30 ($0.497/solved); breaks prompt caching. |
| Trace RAG & SLM routing | Per-turn trace RAG breaks KV caches and risks stale-file poisoning; SLM exploration breaks the fixed-model benchmark control. |
| Other Bedrock models | Mistral lacks Converse `cachePoint` and Nova skips tool caching with higher floor-effect risk; Claude multiplies 120-trial spend. Qwen3-Coder hits the 37-47% signal band. |
| Polling / external DB | WebSockets and SQLite WAL deliver sub-second streaming and single-command `docker compose up`. |

## Known weaknesses, v2 ablation, and next steps

Frozen Harbor caps (80 steps, 840s fallback since `AgentContext` omits task timeouts, $1.00, 120s/300s cmd) replaced 35-step/480s caps from an archived 11-task run; local limits were unchanged.

* **Resolved (`6badc48` -> `bb38f18`):** v1 (`2185f80`) checked 840s between turns (3 builds hit 878-944s), reset elapsed time on resume, and lacked Bedrock backoff (10 exceptions). In the 30-task `6badc48` ablation, retries, timeout clamping (`remaining - 5s`, `<10s` guard), and persisted `elapsed_seconds` cut exceptions 10 -> 0 and overshoots 3 -> 0; only these fixes were ported to `main` (`bb38f18`).
* **Remaining weaknesses:** (1) At 0% caching, v1 median input (228,755) exceeded Pi (197,103) and `mini-swe-agent` (191,558). (2) Harbor disables test auto-detection (11 `false "done"` misses). (3) Deterministic compaction drops nuance, `len(json)//4` has ~10-25% variance, regex permissions are not an AST parser, and loop hashing misses 3-step cycles. (4) 1x/task on an 8 GB Mac widens CIs; omitting Claude Code/Codex CLI is documented under Bedrock Qwen3-Coder.
* **Next steps:** *Solve rate:* isolated conditional edit-free self-check gate, per-task time caps, LLM compaction, or parallel best-of-N selection (cost trade-off). *Cost:* cached Claude/OpenAI run via `BENCHMARK_PROVIDER`, cleaner outputs, 3-step loop guards, and tiered routing outside fixed-model benchmarks. *Stretch:* SQLite FTS5/TF-IDF cross-run repo memory injecting distilled step-0 notes (disabled in Harbor).
