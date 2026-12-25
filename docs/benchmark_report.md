# Terminal-Bench 2.1 Benchmark Report

Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks, **OneClarity earns a statistically supported "Cheaper" verdict over Pi** ($0.348 vs. $1.025/solved; paired 95% CI -$2.187 to -$0.060) while solving two more tasks, and **ties `mini-swe-agent`** at 26% lower total spend ($4.528 vs. $6.154).

## Method and controls

* **Tasks, runs, & stats:** 30 Oracle-verified `terminal-bench/terminal-bench-2-1` tasks (seed 42; all 30 IDs/SHA-256 in [`benchmarks/selected_tasks.json`](../benchmarks/selected_tasks.json)), run 1x/task at concurrency 1 (90 trials) on an 8 GB Mac. Vs. HarnessTax's 3x runs, 1x yields wider CIs, so zero-crossing intervals are inconclusive. Solve rates use Wilson 95% CIs; head-to-head differences use 10,000 paired bootstrap draws (seed 42).
* **Model & pricing:** Bedrock `us-west-2` Qwen3-Coder-480B at list rates ($0.45/1M input & cached, $1.80/1M output; 0% cached). Failed runs count; zero-call setup fails cost $0.
* **Harnesses & baselines:** Frozen OneClarity (`2185f80`) used Harbor caps (80 steps, 840s, $1.00, 120s/300s cmd timeout); `mini-swe-agent` used a 2x setup timeout (720s); Pi ran shipped defaults (no turn cap or bash timeout, HarnessTax Table 38). Omitting Claude Code / Codex CLI is a documented limitation under Bedrock Qwen3-Coder (HarnessTax RQ2 notes models perform competitively outside provider harnesses).

## Results

| Harness | Pass | Solve rate (95% CI) | Total | /run | /solved | Med. in/out tok | Steps | Med./p90 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OneClarity** | 13/30 | 43.3% (27.4-60.8%) | **$4.528** | **$0.151** | **$0.348** | 228,755 / 3,655 | 27.0 | **221.9 / 909.1** |
| `mini-swe-agent` | **14/30** | 46.7% (30.2-63.9%) | $6.154 | $0.205 | $0.440 | 191,558 / 5,363 | 27.5 | 498.2 / 1,060.3 |
| Pi | 11/30 | 36.7% (21.9-54.5%) | $11.275 | $0.376 | $1.025 | 197,103 / 3,760 | 23.0 | 335.2 / 1,121.6 |

*Cached = 0. Exact USD: OneClarity $4.528203 ($0.150940, $0.348323); `mini-swe-agent` $6.153910 ($0.205130, $0.439565); Pi $11.274907 ($0.375830, $1.024992). `p90` = 90th-percentile latency cutoff.*

| Harness | Wrong fix | Context lost | Tool error | Budget | False "done" | Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **OneClarity** | 0 | 0 | **0** | 6 | 11 | 3 time caps, 2 step caps, 1 verifier timeout (`query-optimize`) |
| `mini-swe-agent` | 0 | 0 | **0** | 1 | 15 | 1 setup timeout (`sparql-university`); sentinel treated as done |
| Pi | 0 | 0 | 2 | 0 | 17 | Includes Debian mirror error (`train-fasttext`) |

*Uniform heuristic: `context lost` = explicit limit errors; `false "done"` = declared completion (incl. `mini-swe-agent`'s `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel) without a passing standard test command; custom self-checks are missed, and the 43 cases were not manually adjudicated.*

## Paired comparisons and cost mechanism

* **OneClarity vs. Pi (Cheaper):** Solve rate +6.7 pp (-10.0 to +26.7); cost/solved -$0.677 (-$2.187 to -$0.060); cost/run -$0.225 (-$0.533 to -$0.023). OneClarity-only (5): `code-from-image`, `constraints-scheduling`, `custom-memory-heap-crash`, `fix-code-vulnerability`, `headless-terminal`. Pi-only (3): `adaptive-rejection-sampler`, `model-extraction-relu-logits`, `query-optimize`.
* **OneClarity vs. `mini-swe-agent` (No clear difference):** Solve rate -3.3 pp (-13.3 to +6.7); cost/solved -$0.091 (-$0.340 to +$0.101). OneClarity-only: `code-from-image`; `mini-swe-agent`-only: `model-extraction-relu-logits`, `query-optimize`.
* **Cost driver:** Pi's `circuit-fibsqrt` spent $4.074498 (8.69M in / 90.4k out, 135 steps) vs. OneClarity's $0.291874 (547k in / 25.4k out, 30 steps). Excluding it, Pi spent $7.200 across 29 tasks ($0.248/run) vs. OneClarity's $4.528 across 30 ($0.151/run). Pi had lower median input tokens (197k vs. 229k), so OneClarity's win reflects tail-cost control under 0% caching.

## Retry policy, audit, and artifacts

Only confirmed local connectivity/download faults were retried, unconditionally replacing trials with raw dirs preserved. **OneClarity:** raw 9/30 had 10 transport exceptions (9 `ConnectError` [8 DNS, 1 unreachable], 1 `ReadTimeout`; no backoff vs. Pi's 3 retries); all 10 replaced (incl. passing `build-pmars`) -> 20+10 = 13/30 (`query-optimize` timeout kept as budget fail). **`mini-swe-agent`:** 4 DNS fails (`dna-assembly`, `model-extraction-relu-logits`, `openssl-selfsigned-cert`, `pypi-server`) replaced (3 passed); `sparql-university` kept as budget fail (26+4). **Pi:** `train-fasttext` mirror mismatch stayed `tool error`.

**Audit & artifacts:** `result.json`, trajectories, and SQLite match on Pi `circuit-fibsqrt` ($4.074498) and `mini-swe-agent` `caffe-cifar-10` ($0.889578; 1,951,040 in / 6,450 out). Per-task CSV: [`benchmarks/raw_results.csv`](../benchmarks/raw_results.csv) (`/trace/<trace_run_id>`). Seed DB and raw jobs: [`v1-frozen-benchmark`](https://github.com/Ampplex/oneclarity-agent-harness/releases/tag/v1-frozen-benchmark) (full SHA-256 in [`README.md`](../README.md)); Compose verifies and installs seed if missing (`SKIP_SEED_DOWNLOAD=1`).
