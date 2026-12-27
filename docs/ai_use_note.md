# AI-Use Note

## Ownership and tools

I designed the harness architecture, selected Qwen3-Coder-480B on AWS Bedrock, set the evaluation method, and ran and monitored the 90 Terminal-Bench 2.1 trials. **Gemini Hydrogen Antigravity CLI** was the AI coding assistant used during implementation and analysis. **Copilot CLI** assisted with final documentation revision, cross-checking against local artifacts, and benchmark provider-routing updates. Claude Code and Codex were benchmark candidates discussed in the report, not the AI coding assistants used for this project. No agent framework was used for the control loop.

Credentials were loaded from local environment configuration. Values were not printed, copied into source, or committed.

## AI-assisted work and verification

| Area | AI assistance | How I checked it |
|---|---|---|
| Agent loop, tools, sandbox, persistence | Scaffolding and refinement of `AgentLoop`, Pydantic schemas, Docker/Harbor backends, context compaction, and SQLite checkpoints. | Reviewed loop transitions and tool/result pairing; exercised multi-step work, compaction, permission rejection, budget stopping, and `SIGKILL` resume. |
| Bedrock provider | Converse integration, Qwen pricing/cache-marker handling, and focused tests. | Provider/Bedrock tests passed; audited live Qwen passes and normalized token-cost math against published rates. |
| UI and streaming | FastAPI endpoints, event streaming, and the four React screens. | Verified the Compose UI against a disposable snapshot of `harness.db` containing the 90 real benchmark rows: all screens rendered, all 90 trace links resolved, and an active no-cost mock-provider run retained status/history across browser refresh. The mock run was not part of the benchmark rows; the source database remained unchanged. |
| Benchmark utilities | Task selection, Harbor importer, paired analysis, and regression tests. | 9 importer tests passed; paired analysis tests checked task-level comparisons. Audited raw trajectories and usage against SQLite rows. |
| Post-freeze reliability fixes (`bb38f18`) | Bedrock transport retry/backoff, active command-timeout clamping, and persistence of elapsed budget time across resume. | Focused reliability/provider tests and offline suite passed (`71 passed, 6 skipped` at `bb38f18`); a live Qwen request through the Compose backend using local `.env` returned the expected response. Audited v2 Harbor results (9/30 vs. frozen v1's 13/30; transport exceptions 10 to 0; wall-clock overshoots 3 to 0) and kept the reliability fixes separate from v1's context policy. |
| Configurable benchmark provider routing | Added `BENCHMARK_PROVIDER` and explicit `provider/model` support in `benchmarks/run_benchmarks.sh`, `benchmarks/run_checkpointed_benchmark.py`, and `harbor_adapter/custom_agent.py`, plus allowlisted credential forwarding and offline adapter tests. | Full offline suite passed (**89 passed, 6 skipped**), verifying provider/model normalization, Bedrock checkpoint compatibility, token/tool-call parsing across Bedrock/OpenAI/Anthropic adapters, and shell/Python syntax checks. Live API calls were verified on AWS Bedrock; OpenAI and Anthropic adapters were verified offline. |
| Documentation | Drafting, restructuring, and factual consistency review. | Checked report metrics, task names, retry records, confidence intervals, and paths against `harness.db`, `benchmarks/report.json`, and raw Harbor artifacts. |

## Human review caught these issues

1. **Smoke-test root cause:** The initial `kv-store-grpc` OneClarity failure was a protobuf field mismatch (`val` vs. expected `value`), not a sandbox/server-start failure. I rejected a task-specific prompt hack, added a general exact-contract/end-to-end instruction, and confirmed the permitted retest passed.
2. **Cap/path calibration:** An initial 11-task run (2 passed, 9 failed) exposed tight limits and an absolute-path validation bug. Harbor-only limits and workspace-bound path handling were adjusted before freezing runtime commit `2185f80`; that partial run was kept separate.
3. **Outlier cost accounting:** Before comparing cost, I reconciled Pi's `circuit-fibsqrt` and `mini-swe-agent`'s `caffe-cifar-10` across raw `result.json`, usage totals, trajectories, and SQLite. This confirmed the outlier cost and showed Pi had lower median input tokens, avoiding an incorrect typical-token-efficiency claim.
4. **Importer completion classification:** The initial `mini-swe-agent` failure-bucket split showed its `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel was not recognized as completion. I corrected the importer, added a regression test distinguishing the sentinel from ordinary Bash calls, re-imported the same clean trials, and regenerated the report without changing the frozen runtime.
5. **Benchmark runner provider lock-in:** A pre-submission audit showed that while the UI and `BaseModelProvider` supported config-driven switching across Bedrock, OpenAI, and Anthropic, `run_benchmarks.sh` and `run_checkpointed_benchmark.py` still hardcoded `bedrock/`. I added `BENCHMARK_PROVIDER` and `provider/model` routing plus offline adapter tests without altering `AgentLoop` or frozen v1 checkpoint compatibility.
