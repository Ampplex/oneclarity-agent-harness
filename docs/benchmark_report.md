# Terminal-Bench 2.1 benchmark report

## Method

All harnesses used the frozen 30-task `terminal-bench/terminal-bench-2-1` set, Qwen3-Coder-480B (`qwen.qwen3-coder-480b-a35b-v1:0`), and concurrency 1. The OneClarity runtime remained frozen at commit `2185f80`. Costs are normalized at Bedrock list rates ($0.45/M input and cached tokens; $1.80/M output), not actual Free Tier billing. Failed runs are included in total cost and cost per attempt; setup failures with no model usage contribute zero token cost. Solve-rate intervals are Wilson 95% CIs; head-to-head intervals use 10,000 paired bootstrap samples (seed 42).

## Results

| Harness | Passed | Solve rate (95% CI) | Total cost | Cost/attempt | Cost/solved |
|---|---:|---:|---:|---:|---:|
| OneClarity | 13/30 | 43.3% (27.4–60.8%) | $4.528203 | $0.150940 | $0.348323 |
| mini-swe-agent | 14/30 | 46.7% (30.2–63.9%) | $6.153910 | $0.205130 | $0.439565 |
| Pi | 11/30 | 36.7% (21.9–54.5%) | $11.274907 | $0.375830 | $1.024992 |

| Harness | Median input / cached / output tokens per task | Median steps | Median time / p90 (seconds) |
|---|---:|---:|---:|
| OneClarity | 228,755 / 0 / 3,655 | 27 | 221.9 / 909.1 |
| mini-swe-agent | 191,558 / 0 / 5,363 | 27.5 | 498.2 / 1,060.3 |
| Pi | 197,103 / 0 / 3,760 | 23 | 335.2 / 1,121.6 |

The p90 is the 90th-percentile time (the slowest-decile cutoff), not the mean time of the slowest 10%.

| Harness | Wrong fix | Context lost | Tool error | Budget | False “done” |
|---|---:|---:|---:|---:|---:|
| OneClarity | 0 | 0 | 0 | 6 | 11 |
| mini-swe-agent | 0 | 0 | 0 | 1 | 15 |
| Pi | 0 | 0 | 2 | 0 | 17 |

`context lost` identifies explicit recorded context-window/token-limit errors; silent forgetting is not reliably distinguishable and may be categorized as `wrong fix`. `false “done”` is an importer rule for a completed agent run without detected successful standard test execution; custom self-checks can be missed. For mini-swe-agent, the importer recognizes its `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel as declared completion, so verifier failures are classified as `false “done”` rather than `wrong fix`.

## Paired comparisons

**OneClarity vs. Pi:** OneClarity solved two more tasks (13 vs. 11), but its solve-rate difference (+6.7 percentage points; 95% CI −10.0 to +26.7) is not statistically conclusive. The cost-per-solved difference (OneClarity − Pi) is −$0.677 (95% CI −$2.187 to −$0.060), supporting the rubric's **Cheaper** verdict. The cost-per-attempt difference is −$0.225 (95% CI −$0.533 to −$0.023). OneClarity-only passes: `code-from-image`, `constraints-scheduling`, `custom-memory-heap-crash`, `fix-code-vulnerability`, `headless-terminal`. Pi-only passes: `adaptive-rejection-sampler`, `model-extraction-relu-logits`, `query-optimize`.

**OneClarity vs. mini-swe-agent:** mini-swe-agent solved one more task (14 vs. 13), but the solve-rate difference (−3.3 percentage points; 95% CI −13.3 to +6.7) is not conclusive. The cost-per-solved difference is −$0.091 (95% CI −$0.340 to +$0.101), and the cost-per-attempt difference is −$0.054 (95% CI −$0.128 to +$0.013); both intervals include zero, so the verdict is **No clear difference**. OneClarity-only pass: `code-from-image`. mini-swe-agent-only passes: `model-extraction-relu-logits`, `query-optimize`.

Pi's `circuit-fibsqrt` failure is a notable cost outlier: 8,692,901 input tokens, 135 steps, and $4.074; OneClarity used 547,133 input tokens, 30 steps, and $0.292 on that task. Pi's median input tokens were lower than OneClarity's, so the total-cost gap is not evidence that Pi is typically more input-token-heavy.

## Retry and accounting audit

OneClarity's original raw 30-trial run scored 9/30 and contained 10 transport exceptions (9 `ConnectError`, 1 `ReadTimeout`; eight connection errors were DNS failures and one was “Network is unreachable”). Those 10 exception-marked trials were unconditionally replaced; the clean import uses 20 unaffected originals plus 10 retries. Raw artifacts remain under `jobs/tb21_qwen3_coder_480b/oneclarity/full` and `.../oneclarity/retry_bedrock`.

mini-swe-agent's raw 30-trial run had 11 passes, 14 verifier failures, and five setup exceptions. Four confirmed DNS/package-download failures (`dna-assembly`, `model-extraction-relu-logits`, `openssl-selfsigned-cert`, `pypi-server`) were unconditionally replaced with same-model, concurrency-1 retries; three retries passed and `dna-assembly` failed verification. The fifth exception, `sparql-university`'s `AgentSetupTimeoutError`, was retained as a budget failure and not retried. The clean import contains 26 unaffected originals plus the four retry replacements, with 30 distinct tasks. Raw `full` and `retry_outage` artifacts remain preserved.

The most expensive mini-swe-agent trial, `caffe-cifar-10`, was audited against its raw `result.json`: 1,951,040 input tokens and 6,450 output tokens yield $0.889578 at the normalized rates, matching both the agent-reported cost and the imported `benchmark_runs` row.

Pi's `train-fasttext` trial failed during setup after a Debian mirror package-size mismatch; this was not a Bedrock error and was not retried. Both OneClarity and Pi failed the task.
