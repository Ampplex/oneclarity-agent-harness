# Terminal-Bench 2.1 Benchmark Report

## Verdict

With `qwen.qwen3-coder-480b-a35b-v1:0` held constant across 30 frozen tasks, OneClarity earns a statistically supported **Cheaper** verdict over Pi: cost per solved task is $0.348 vs. $1.025 (paired 95% CI for the difference: -$2.187 to -$0.060), while OneClarity solves two more tasks. OneClarity statistically ties `mini-swe-agent` on solve rate and cost per solved task, while spending 26% less total.

## Method and controls

- **Tasks and repetitions:** 30 Oracle-verified tasks from `terminal-bench/terminal-bench-2-1`, selected with seed 42 and frozen with hashes in `benchmarks/selected_tasks.json`. Each harness ran once per task (90 trials total), at concurrency 1. HarnessTax used three repetitions per task on Terminal-Bench 2.0; this take-home used one paired outcome per task to fit the seven-day schedule and 8 GB Apple Silicon environment, while matching the assignment's 30-task rubric. This gives wider confidence intervals and less power to detect small solve-rate differences, so intervals crossing zero are reported as inconclusive rather than as wins.
- **Frozen task IDs:** `constraints-scheduling`, `headless-terminal`, `gcode-to-text`, `fix-code-vulnerability`, `custom-memory-heap-crash`, `configure-git-webserver`, `query-optimize`, `code-from-image`, `sam-cell-seg`, `openssl-selfsigned-cert`, `build-pmars`, `vulnerable-secret`, `sqlite-db-truncate`, `fix-git`, `pypi-server`, `sparql-university`, `feal-linear-cryptanalysis`, `nginx-request-logging`, `train-fasttext`, `path-tracing`, `video-processing`, `adaptive-rejection-sampler`, `dna-assembly`, `make-doom-for-mips`, `dna-insert`, `circuit-fibsqrt`, `write-compressor`, `model-extraction-relu-logits`, `polyglot-rust-c`, and `caffe-cifar-10`.
- **Model and cost:** All three harnesses used Qwen3-Coder-480B on AWS Bedrock in `us-west-2`. Costs use published Bedrock rates ($0.45/1M input and cached tokens; $1.80/1M output), not Free Tier billing. Failed attempts are included; setup failures with no model calls cost $0.
- **Runtime limits:** OneClarity's frozen runtime (`2185f80`) used Harbor caps of 80 steps, 840 seconds, and $1.00, with 120-second default / 300-second maximum command timeouts. Pi ran with its shipped defaults: HarnessTax Table 38 reports no built-in turn cap or default Bash timeout. These are harness defaults, not a bespoke handicap; the comparison still favors OneClarity on cost after removing Pi's largest outlier (below).
- **Third baseline:** The assignment's provider-matched third baseline is Claude Code with a Claude model or Codex CLI with a GPT model. Because this experiment held Qwen3-Coder on Bedrock fixed across harnesses, neither provider-matched pairing fit the experiment; the third baseline is omitted and this remains a limitation. HarnessTax RQ2 also finds that models can perform competitively outside their provider's harness.
- **Statistics:** Solve-rate intervals are Wilson 95% CIs. Head-to-head intervals use 10,000 paired task-bootstrap draws (seed 42). A conclusion of "Cheaper" requires the cost-per-solved interval to exclude zero and no more than two fewer solves.

## Results

| Harness | Passed | Solve rate (95% CI) | Total cost | Cost / attempt | Cost / solved |
|---|---:|---:|---:|---:|---:|
| OneClarity | 13/30 | 43.3% (27.4-60.8%) | $4.528203 | $0.150940 | $0.348323 |
| `mini-swe-agent` | 14/30 | 46.7% (30.2-63.9%) | $6.153910 | $0.205130 | $0.439565 |
| Pi | 11/30 | 36.7% (21.9-54.5%) | $11.274907 | $0.375830 | $1.024992 |

| Harness | Median input / cached / output tokens | Median steps | Median time / p90 (seconds) |
|---|---:|---:|---:|
| OneClarity | 228,755 / 0 / 3,655 | 27 | 221.9 / 909.1 |
| `mini-swe-agent` | 191,558 / 0 / 5,363 | 27.5 | 498.2 / 1,060.3 |
| Pi | 197,103 / 0 / 3,760 | 23 | 335.2 / 1,121.6 |

The p90 is the 90th-percentile latency (the slowest-decile cutoff), not the mean of the slowest 10%.

| Harness | Wrong fix | Context lost | Tool error | Budget | False "done" |
|---|---:|---:|---:|---:|---:|
| OneClarity | 0 | 0 | 0 | 6 | 11 |
| `mini-swe-agent` | 0 | 0 | 0 | 1 | 15 |
| Pi | 0 | 0 | 2 | 0 | 17 |

The same automated completion heuristic was applied to all three harnesses: `false "done"` means the agent declared completion without a detected passing standard test command. Terminal-Bench often uses custom shell self-checks that this detector does not recognize, so failures can land in `false "done"` rather than `wrong fix`. The 43 `false "done"` cases were not manually adjudicated one by one; zero `wrong fix` is a classifier result, not a claim of manual review. `context lost` counts explicit context-window/token-limit errors only.

## Paired results and cost mechanism

- **OneClarity vs. Pi:** Solve-rate difference is +6.7 percentage points (95% CI -10.0 to +26.7; inconclusive). Cost per solved task differs by -$0.677 (95% CI -$2.187 to -$0.060); cost per attempt differs by -$0.225 (95% CI -$0.533 to -$0.023). OneClarity-only passes: `code-from-image`, `constraints-scheduling`, `custom-memory-heap-crash`, `fix-code-vulnerability`, `headless-terminal`. Pi-only passes: `adaptive-rejection-sampler`, `model-extraction-relu-logits`, `query-optimize`.
- **OneClarity vs. `mini-swe-agent`:** Solve-rate difference is -3.3 points (95% CI -13.3 to +6.7; inconclusive). Cost-per-solved difference is -$0.091 (95% CI -$0.340 to +$0.101); neither cost nor solve rate shows a clear difference. OneClarity-only pass: `code-from-image`; mini-swe-agent-only passes: `model-extraction-relu-logits`, `query-optimize`. OneClarity spent $4.528 vs. $6.154 total.

Pi's `circuit-fibsqrt` failure cost $4.074498 (8,692,901 input tokens, 90,385 output tokens, 135 steps); OneClarity used 547,133 input tokens, 25,369 output tokens, 30 steps, and $0.291874. Excluding that one Pi attempt leaves $7.200 across the other 29 tasks ($0.248/run), still above OneClarity's $4.528 across all 30 ($0.151/run). Thus the cost gap is not solely the outlier or merely the presence of OneClarity's caps. Pi's median input tokens were lower, so the result is about tail-cost control, not typical-task input efficiency.

## Retry policy and accounting audit

Only confirmed local connectivity/download faults were eligible for retry; each selected trial was replaced unconditionally, regardless of its initial verifier result, and raw directories were preserved. OneClarity's frozen Bedrock adapter lacked backoff for the connectivity failures seen here, while Pi's shipped client uses three retries; different observed outage exceptions account for the different replacement counts.

- **OneClarity:** The raw 30-trial sweep scored 9/30 and contained 10 transport exceptions (9 `ConnectError`: 8 DNS failures and 1 "Network is unreachable"; plus 1 `ReadTimeout`). All 10 were replaced, including `build-pmars` despite its initial passing verifier result. The clean 30 uses 20 unaffected originals plus 10 retries and scores 13/30. The `query-optimize` replacement then hit a 1,800-second `VerifierTimeoutError`; it was retained as a budget failure and not retried again.
- **`mini-swe-agent`:** The raw sweep had 11 passes, 14 verifier failures, and 5 setup exceptions. Four confirmed DNS/package-download failures (`dna-assembly`, `model-extraction-relu-logits`, `openssl-selfsigned-cert`, `pypi-server`) were replaced; three retries passed and `dna-assembly` failed verification. The `sparql-university` `AgentSetupTimeoutError` was not a network fault and was retained as a budget failure. The clean import uses 26 originals plus 4 replacements.
- **Pi:** `train-fasttext` failed setup on a Debian mirror package-size mismatch (`libldap-common`). It was not a confirmed local DNS/connectivity fault, so it was retained as a tool error without retry.

Raw `result.json`, trajectory usage, and SQLite accounting were checked on the largest-cost trials: Pi's `circuit-fibsqrt` is $4.074498 and `mini-swe-agent`'s `caffe-cifar-10` is $0.889578 (1,951,040 input / 6,450 output tokens). The flat 90-row export is committed as [`benchmarks/raw_results.csv`](../benchmarks/raw_results.csv); trace IDs map to `/trace/<trace_run_id>` in the UI.

## Reproducibility artifacts

The [v1-frozen-benchmark release](https://github.com/Ampplex/oneclarity-agent-harness/releases/tag/v1-frozen-benchmark) contains the 90-row SQLite seed and complete raw jobs archive (including failures and retries). SHA-256: [`harness_seed_tb21_v1.db.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/harness_seed_tb21_v1.db.gz), `46f384b81814b60f4b166dcb0b7d71d185611473c069804849647b74fbfe10db`; [`tb21_qwen3_coder_480b_raw_jobs.tar.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/tb21_qwen3_coder_480b_raw_jobs.tar.gz), `2be9fbba7230ed6c63b439f41a1ed1cfa34834e8ba8b20ae4be12b6ca43d263b`. Compose verifies and atomically installs the seed only if the DB is missing; `SKIP_SEED_DOWNLOAD=1` skips it, and offline startup warns and continues empty. Per-attempt data is in [`benchmarks/raw_results.csv`](../benchmarks/raw_results.csv); startup instructions are in the [README](../README.md).
