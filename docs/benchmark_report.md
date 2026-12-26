# Terminal-Bench 2.1 Benchmark Report

Holding `qwen.qwen3-coder-480b-a35b-v1:0` constant across 30 frozen Terminal-Bench 2.1 tasks, **OneClarity (`2185f80`) earns a statistically supported "Cheaper" verdict over Pi** ($0.348 vs. $1.025/solved; paired 95% CI -$2.187 to -$0.060) while solving two more tasks, and **ties `mini-swe-agent`** at 26% lower total spend ($4.528 vs. $6.154).

## Method and controls

* **Tasks & stats:** 30 Oracle-verified `terminal-bench/terminal-bench-2-1` tasks (seed 42; [`benchmarks/selected_tasks.json`](../benchmarks/selected_tasks.json)), run 1x/task at concurrency 1 (90 trials) on an 8 GB Mac. 1x widens CIs vs. HarnessTax's 3x runs; zero-crossing CIs are inconclusive. Solve rates use Wilson 95% CIs; deltas use 10,000 paired bootstrap draws (seed 42).
* **Model & pricing:** Bedrock `us-west-2` Qwen3-Coder-480B ($0.45/1M in & cached, $1.80/1M out; 0% cached). Chosen over Mistral/Nova (floor-effect risk; incomplete `cachePoint`) and Claude (multiplied 120-trial cost) for a 37-47% signal band. Failed runs count; zero-call setup fails cost $0.
* **Harnesses:** Frozen OneClarity (`2185f80`) used Harbor caps (80 steps, 840s, $1.00, 120s/300s cmd); `mini-swe-agent` used 2x setup timeout (720s); Pi ran defaults (no turn/bash cap, HarnessTax Table 38). Omitting Claude Code / Codex CLI is documented under Bedrock Qwen3-Coder (HarnessTax RQ2).

## Results (primary 90-trial benchmark)

| Harness | Pass | Solve rate (95% CI) | Total | /run | /solved | Med. in/cache/out | Steps | Med./p90 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OneClarity** | 13/30 | 43.3% (27.4-60.8%) | **$4.528** | **$0.151** | **$0.348** | 228,755 / 0 / 3,655 | 27.0 | **221.9 / 909.1** |
| `mini-swe-agent` | 14/30 | 46.7% (30.2-63.9%) | $6.154 | $0.205 | $0.440 | 191,558 / 0 / 5,363 | 27.5 | 498.2 / 1,060.3 |
| Pi | 11/30 | 36.7% (21.9-54.5%) | $11.275 | $0.376 | $1.025 | 197,103 / 0 / 3,760 | 23.0 | 335.2 / 1,121.6 |

*Exact USD: OneClarity $4.528203 ($0.150940, $0.348323); `mini-swe-agent` $6.153910 ($0.205130, $0.439565); Pi $11.274907 ($0.375830, $1.024992). `p90` = slowest 10% cutoff.*

| Harness | Wrong fix | Context lost | Tool error | Budget | False "done" | Breakdown |
|---|---:|---:|---:|---:|---:|---|
| **OneClarity** | 0 | 0 | **0** | 6 | 11 | 3 time caps, 2 step caps, 1 verifier timeout (`query-optimize`) |
| `mini-swe-agent` | 0 | 0 | **0** | 1 | 15 | 1 setup timeout (`sparql-university`); sentinel treated as done |
| Pi | 0 | 0 | 2 | 0 | 17 | Includes Debian mirror error (`train-fasttext`) |

*Heuristic: `context lost` = limit errors; `false "done"` = completion (incl. `mini-swe-agent` sentinel) without a passing standard test command; custom self-checks are missed (43 cases not manually adjudicated).*

## Paired comparisons, cost driver, and v2 ablation

* **OneClarity vs. Pi (Cheaper):** Solve +6.7 pp (-10.0 to +26.7); cost/solved -$0.677 (-$2.187 to -$0.060); cost/run -$0.225 (-$0.533 to -$0.023). OneClarity-only (5): `code-from-image`, `constraints-scheduling`, `custom-memory-heap-crash`, `fix-code-vulnerability`, `headless-terminal`. Pi-only (3): `adaptive-rejection-sampler`, `model-extraction-relu-logits`, `query-optimize`.
* **OneClarity vs. `mini-swe-agent` (No clear difference):** Solve -3.3 pp (-13.3 to +6.7); cost/solved -$0.091 (-$0.340 to +$0.101). OneClarity-only (1): `code-from-image`; `mini-swe-agent`-only (2): `model-extraction-relu-logits`, `query-optimize`.
* **Cost driver:** Pi's `circuit-fibsqrt` cost $4.074498 (8.69M in / 90.4k out, 135 steps) vs. OneClarity's $0.291874 (547k in / 25.4k out, 30 steps). Without it, Pi spent $7.200/29 ($0.248/run) vs. OneClarity's $4.528/30 ($0.151/run); lower Pi median input confirms tail-cost control drives the win.
* **v2 ablation (`6badc48`, 30 trials):** Retries, timeout clamping, masking, and a self-check nudge cut exceptions (10->0), >840s overshoots (3->0), and median input (183,776), but regressed solves to 9/30 ($4.470, $0.497/solved). Frozen v1 (`2185f80`) stays primary; only reliability fixes ported to `main` (`bb38f18`).

## Retry policy, audit, and artifacts

Confirmed local connectivity faults were retried, replacing trials with raw dirs kept. **OneClarity (`2185f80`):** 10 transport errors (9 `ConnectError`, 1 `ReadTimeout`; no backoff vs. Pi's 3 retries) replaced -> 13/30 (`query-optimize` stayed budget fail). **`mini-swe-agent`:** 4 DNS fails (`dna-assembly`, `model-extraction-relu-logits`, `openssl-selfsigned-cert`, `pypi-server`) replaced (3 passed); `sparql-university` stayed budget fail. **Pi:** `train-fasttext` stayed `tool error`. **Audit & artifacts:** `result.json`, trajectories, and SQLite match on Pi `circuit-fibsqrt` ($4.074498) and `mini-swe-agent` `caffe-cifar-10` ($0.889578; 1,951,040 in / 6,450 out). CSV: [`benchmarks/raw_results.csv`](../benchmarks/raw_results.csv) (`/trace/<trace_run_id>`); seed DB & jobs: [`v1-frozen-benchmark`](https://github.com/Ampplex/oneclarity-agent-harness/releases/tag/v1-frozen-benchmark) (SHA-256 in [`README.md`](../README.md), `SKIP_SEED_DOWNLOAD=1`).
