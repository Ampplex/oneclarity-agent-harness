# OneClarity Agent Harness: Design Note

## Summary

OneClarity is a coding-agent harness built from scratch in Python without an agent framework. Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks, it earned a statistically supported **Cheaper** verdict over Pi ($0.348 vs. $1.025 per solved task) and no clear difference from `mini-swe-agent`, while spending 26% less total. The tested runtime is frozen at `2185f80`; the later importer/report correction did not change runtime code. HarnessTax (Pan et al., [arXiv:2612.05657v1](https://arxiv.org/abs/2612.05657v1)) motivates the design focus: for a fixed model, harness choices can change cost substantially even when solve rates are similar.

The frozen 30-task evaluation set is `constraints-scheduling`, `headless-terminal`, `gcode-to-text`, `fix-code-vulnerability`, `custom-memory-heap-crash`, `configure-git-webserver`, `query-optimize`, `code-from-image`, `sam-cell-seg`, `openssl-selfsigned-cert`, `build-pmars`, `vulnerable-secret`, `sqlite-db-truncate`, `fix-git`, `pypi-server`, `sparql-university`, `feal-linear-cryptanalysis`, `nginx-request-logging`, `train-fasttext`, `path-tracing`, `video-processing`, `adaptive-rejection-sampler`, `dna-assembly`, `make-doom-for-mips`, `dna-insert`, `circuit-fibsqrt`, `write-compressor`, `model-extraction-relu-logits`, `polyglot-rust-c`, and `caffe-cifar-10`.

## Architecture and decisions

* **Handwritten control loop and provider interface:** `AgentLoop` assembles context, calls `BaseModelProvider`, validates tool arguments, checks permissions, runs tools in a sandbox, persists events/checkpoints, applies budgets, verifies, and continues or stops. Bedrock Converse is behind the same provider interface; the Qwen adapter omits unsupported cache markers and records normalized list-price cost with raw usage.
* **Strict tools and dual sandbox backend:** Five tools use Pydantic schemas, returning readable validation errors without ending a run. `SandboxBackend` supports local Docker and Harbor's Terminal-Bench environment. Reusing the same loop across both avoids measuring a separate benchmark-only agent.
* **Durable traces and live UI:** SQLite WAL persists turns, tool calls, usage, cost, latency, and checkpoints. A WebSocket event bus streams to the four React screens. Run state stays server-side, so refresh does not own or erase it; checkpoints support crash resume.
* **Context, permissions, and verification:** Tool output is capped and older turns are compacted while keeping tool-call/result pairs intact. Step, cost, time, and repeated-action guards stop runaway runs. Interactive mode gates risky commands. Local/UI runs use configured or detected tests; Harbor mode disables local test auto-detection and uses the held-out Harbor verifier as the score.

## Alternatives rejected

| Alternative | Reason |
|---|---|
| Agent frameworks | The assignment assesses the loop itself; a handwritten loop keeps context, budget, permission, and resume boundaries explicit. |
| Subagent fan-out | HarnessTax's controlled TB2 ablation found a 3.0x cost increase without a detectable solve-rate gain; it was not justified for v1. |
| Aggressive early compaction | HarnessTax reports that earlier compaction can increase cost and aggressive compaction can reduce success; v1 uses compaction as a high-threshold safety valve. |
| Polling and external trace service | WebSockets provide live updates; SQLite WAL keeps the single-machine demo self-contained. |
| Separate benchmark loop | Sharing `AgentLoop` through `SandboxBackend` keeps evaluation on the production control path. |

## Evidence, limitations, and next steps

The frozen OneClarity run used Harbor-only limits of 80 steps, 840 seconds (Harbor does not expose per-task timeouts through `AgentContext`), $1.00, and 120-second default / 300-second maximum command timeouts. These were product guardrails; Pi ran with its shipped uncapped turn/command defaults. An initial partial run was archived after 11 tasks (2 passed, 9 failed) exposed 35-step / 480-second limits, short command timeouts, and a path check that rejected valid absolute paths inside the workspace. Local/UI limits were not changed.

Four measured weaknesses remain in frozen runtime `2185f80`:

1. **In-flight command timeout overshoots:** The 840-second wall-clock budget is checked between turns, not used to clamp each active command. Three heavy builds ran 878-944 seconds.
2. **Transport resilience:** The Bedrock adapter had no backoff for the DNS/connectivity exceptions seen in the raw sweep, producing 10 transport exceptions before the documented replacement policy.
3. **Input overhead:** OneClarity's median input was 228,755 tokens/task vs. 197,103 for Pi and 191,558 for `mini-swe-agent`. With zero cached input tokens, repeated context is billed at the full input rate.
4. **No standard test runner:** Eleven OneClarity failures ended without a detected standard passing test. Custom self-checks are not reliably covered by the `false "done"` heuristic.

The comparison used one run per task at concurrency 1 on an 8 GB Apple Silicon host, rather than HarnessTax's three TB2 repetitions; confidence intervals are consequently wider and small solve-rate differences harder to detect. The assignment's Claude/GPT provider-matched third baseline was omitted because Qwen3-Coder on Bedrock was held constant across harnesses; this is a documented departure, not a completed third-baseline comparison.

**V2 roadmap, separate from the frozen baseline:** test a roughly 2K-token head/tail tool-output cap and stale-output masking; add a bounded end-to-end self-check nudge when no standard tests are detected; clamp shell timeouts to remaining wall-clock budget and add transport backoff; then run a controlled ablation on the same frozen tasks. HarnessTax finds output caps can reduce cost and warns that compaction effects depend on how aggressively it is applied; these are hypotheses to test, not v1 results.
