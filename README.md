# OneClarity Agent Harness

An agent-framework-free Python coding harness with a four-screen React/TypeScript UI (New Run, Live Run, Trace, and Benchmark), isolated Docker sandboxes, SQLite WAL persistence with crash resume, and Terminal-Bench 2.1 evaluation via Harbor.

## Quick start

**Target: under 10 minutes** on a machine with Docker already installed and running and a normal internet connection. The first build pulls base images and Python/Node packages; on a fresh data volume, the backend also downloads the 35 MiB benchmark seed. Time depends on network speed. No host Python, Node.js, or Harbor installation is needed to start the UI.

### 1. Configure live model access

```sh
cp .env.example .env
```

Edit `.env` and configure **one** provider for live model runs. The UI can start without credentials, but live runs cannot.

- **AWS Bedrock API key:** set `BEDROCK_API_KEY` and `AWS_REGION` (default: `us-west-2`).
- **AWS Bedrock IAM:** set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_REGION`; set `AWS_SESSION_TOKEN` too if using temporary credentials.
- **OpenAI or Anthropic:** set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

Keep `.env` local; do not commit or share it.

### 2. Build and start the app

From the repository root, run:

```sh
docker compose up --build
```

Wait for the backend and frontend containers to start, then open [http://localhost:3000](http://localhost:3000). The backend API is at [http://localhost:8000](http://localhost:8000); check it with `curl http://localhost:8000/api/health`. The seeded fixture repository is mounted read-only inside the backend at `/demo_repos/seeded_repo`.

On first boot, the backend downloads the frozen v1 benchmark SQLite seed from the public GitHub Release only if `/data/harness.db` is missing, verifies its SHA-256, and installs it atomically. Existing databases are never overwritten. Set `SKIP_SEED_DOWNLOAD=1` for offline or empty-database boots. If GitHub is unreachable, the backend logs a warning and starts with an empty database.

To test a live model call, open **New Run**, select the configured provider, and enter a model ID your account can invoke. For the benchmark model, use `qwen.qwen3-coder-480b-a35b-v1:0`. Click **Load Demo Repo** to use the mounted fixture.

To stop the foreground Compose stack, press `Ctrl+C`.

## Deliverables

## Architecture

![OneClarity Agent Harness architecture](docs/architecture.png)

| Artifact | Path |
|---|---|
| Design note (2-page limit) | [`docs/design_note.md`](docs/design_note.md) |
| Benchmark report (2-page limit) | [`docs/benchmark_report.md`](docs/benchmark_report.md) |
| AI-use note | [`docs/ai_use_note.md`](docs/ai_use_note.md) |
| Frozen 30-task manifest and SHA-256 checksums | [`benchmarks/selected_tasks.json`](benchmarks/selected_tasks.json) |
| Raw 90-trial results CSV | [`benchmarks/raw_results.csv`](benchmarks/raw_results.csv) |

The task IDs are listed in the manifest; the design note and benchmark report link to that canonical list.

## Benchmark summary

On 30 frozen Terminal-Bench 2.1 tasks, holding `qwen.qwen3-coder-480b-a35b-v1:0` constant on AWS Bedrock, frozen OneClarity (`2185f80`) solved 13/30 tasks. It was statistically **Cheaper** than Pi ($0.348 vs. $1.025 per solved task; 11/30 solved) and statistically tied with `mini-swe-agent` (14/30, $0.440 per solved task), with 26% lower total spend ($4.528 vs. $6.154). See the [benchmark report](docs/benchmark_report.md) for methodology, paired bootstrap intervals, retry accounting, and limitations.

### Commit lineage

- `2185f80`: Frozen v1 runtime used for the primary benchmark.
- `6badc48` (`oneclarity-v2`): Separate 30-task ablation of reliability and context-management changes; 9/30 solved, with zero transport exceptions and zero wall-clock overshoots.
- `bb38f18` (`main`): Reliability fixes ported onto frozen v1: Bedrock transport retries, active shell timeout clamping, and elapsed-time persistence across resume. The current `main` branch includes this commit.

## Tests

Requires Python 3.11 or later. Install the project and development dependencies, then run the offline test suite:

```sh
python3 -m pip install -e ".[dev]"
pytest
```

Live Bedrock tests are skipped by default. To run them, set `BEDROCK_TEST_MODEL` and make valid Bedrock credentials available in the test process.

To run only the eight harness-requirement checks:

```sh
pytest -q backend/tests/harness_requirements
```

See [the harness requirement test README](backend/tests/harness_requirements/README.md) for the test-to-requirement mapping.

## Running benchmarks

Benchmark sweeps require Harbor CLI, a model ID, and provider credentials configured in `.env`. After creating and filling in `.env`, set the model and Harbor environment-file path in your shell:

```sh
export BENCHMARK_PROVIDER=bedrock
export BENCHMARK_MODEL_ID=qwen.qwen3-coder-480b-a35b-v1:0
export HARNESS_ENV_FILE=.env
./benchmarks/run_benchmarks.sh oneclarity
./benchmarks/run_benchmarks.sh mini-swe-agent
./benchmarks/run_benchmarks.sh pi
```

To switch providers, set `BENCHMARK_PROVIDER` to `openai` or `anthropic` and use a model ID accepted by that provider. Alternatively, prefix `BENCHMARK_MODEL_ID` with `bedrock/`, `openai/`, or `anthropic/`; an explicit prefix takes precedence. Provider/model combinations use separate default benchmark batch directories; the frozen Bedrock Qwen path remains unchanged.

## Frozen v1 benchmark artifacts

The [v1-frozen-benchmark release](https://github.com/Ampplex/oneclarity-agent-harness/releases/tag/v1-frozen-benchmark) hosts the SQLite seed database (all 90 primary attempts and linked step traces) and the raw Harbor job archive (all raw attempts, failures, and retries). All 30 frozen task IDs are in [`benchmarks/selected_tasks.json`](benchmarks/selected_tasks.json).

| Release asset | Size | SHA-256 |
|---|---:|---|
| [`harness_seed_tb21_v1.db.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/harness_seed_tb21_v1.db.gz) | 35.3 MiB | `46f384b81814b60f4b166dcb0b7d71d185611473c069804849647b74fbfe10db` |
| [`tb21_qwen3_coder_480b_raw_jobs.tar.gz`](https://github.com/Ampplex/oneclarity-agent-harness/releases/download/v1-frozen-benchmark/tb21_qwen3_coder_480b_raw_jobs.tar.gz) | 44.9 MiB | `2be9fbba7230ed6c63b439f41a1ed1cfa34834e8ba8b20ae4be12b6ca43d263b` |
