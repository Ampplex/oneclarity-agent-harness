# OneClarity Agent Harness

A framework-free coding-agent runtime with a web UI for new runs, live runs, trace inspection, and Terminal-Bench results.

## Run locally

With Docker and the Docker Compose plugin installed:

```sh
docker compose up
```

Open [http://localhost:3000](http://localhost:3000). On first boot, the backend downloads the benchmark database seed from the public release only if `/data/harness.db` is missing, verifies its SHA-256, and installs it atomically. Existing databases are never replaced. Set `SKIP_SEED_DOWNLOAD=1` to skip this step for offline or custom database boots. If GitHub is unreachable, the backend logs a warning and starts with an empty database.

## Frozen v1 benchmark artifacts

The [v1-frozen-benchmark release](https://github.com/Ampplex/oneclarity-agent-harness/releases/tag/v1-frozen-benchmark) provides the database seed and full raw Harbor jobs. The seed includes all 90 benchmark attempts and linked traces; the archive includes all raw attempts, failures, and retries. The compact 90-row result table is tracked in [`benchmarks/raw_results.csv`](benchmarks/raw_results.csv).

The same 30 frozen task IDs are listed in [`benchmarks/selected_tasks.json`](benchmarks/selected_tasks.json), the benchmark report, and design note: `constraints-scheduling`, `headless-terminal`, `gcode-to-text`, `fix-code-vulnerability`, `custom-memory-heap-crash`, `configure-git-webserver`, `query-optimize`, `code-from-image`, `sam-cell-seg`, `openssl-selfsigned-cert`, `build-pmars`, `vulnerable-secret`, `sqlite-db-truncate`, `fix-git`, `pypi-server`, `sparql-university`, `feal-linear-cryptanalysis`, `nginx-request-logging`, `train-fasttext`, `path-tracing`, `video-processing`, `adaptive-rejection-sampler`, `dna-assembly`, `make-doom-for-mips`, `dna-insert`, `circuit-fibsqrt`, `write-compressor`, `model-extraction-relu-logits`, `polyglot-rust-c`, and `caffe-cifar-10`.

| Release asset | Size | SHA-256 |
|---|---:|---|
| [`harness_seed_tb21_v1.db.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/harness_seed_tb21_v1.db.gz) | 35.3 MiB | `46f384b81814b60f4b166dcb0b7d71d185611473c069804849647b74fbfe10db` |
| [`tb21_qwen3_coder_480b_raw_jobs.tar.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/tb21_qwen3_coder_480b_raw_jobs.tar.gz) | 44.9 MiB | `2be9fbba7230ed6c63b439f41a1ed1cfa34834e8ba8b20ae4be12b6ca43d263b` |

See [`docs/benchmark_report.md`](docs/benchmark_report.md) for methodology, head-to-head results, and limitations.
