#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HARNESS="${1:-}"
MODEL="${BENCHMARK_MODEL_ID:-${MODEL:-qwen.qwen3-coder-480b-a35b-v1:0}}"
N_CONCURRENT="${N_CONCURRENT:-1}"
DATASET="${DATASET:-terminal-bench/terminal-bench-2-1}"
BATCH_ID="${BATCH_ID:-tb21_qwen3_coder_480b}"
if [[ -n "${HARNESS_ENV_FILE:-}" ]]; then
  ENV_FILE="$HARNESS_ENV_FILE"
elif [[ -f "$REPO_ROOT/.env" ]]; then
  ENV_FILE="$REPO_ROOT/.env"
else
  ENV_FILE=""
fi

if [[ -z "$HARNESS" || ! "$HARNESS" =~ ^(oneclarity|oneclarity-v2|mini-swe-agent|pi)$ ]]; then
  echo "Usage: $0 {oneclarity|oneclarity-v2|mini-swe-agent|pi}" >&2
  exit 2
fi
OUTPUT_DIR_HARNESS="$HARNESS"
if [[ "$HARNESS" == "oneclarity-v2" ]]; then
  OUTPUT_DIR_HARNESS="oneclarity_v2"
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AWS_REGION="${AWS_REGION:-us-west-2}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$AWS_REGION}"

case "$HARNESS" in
  oneclarity|oneclarity-v2)
    agent="harbor_adapter.custom_agent:OneClarityHarborAgent"
    model="bedrock/$MODEL"
    ;;
  mini-swe-agent)
    agent="mini-swe-agent"
    model="bedrock/$MODEL"
    ;;
  pi)
    agent="pi"
    model="bedrock/$MODEL"
    ;;
esac

echo "Harbor smoke=$([[ "${SMOKE:-0}" == "1" ]] && echo yes || echo no) harness=$HARNESS model=$MODEL batch=$BATCH_ID"
if [[ "${SMOKE:-0}" == "1" ]]; then
  args=(
    --dataset "$DATASET"
    --n-concurrent "$N_CONCURRENT"
    --jobs-dir "jobs/$BATCH_ID/$OUTPUT_DIR_HARNESS"
    --include-task-name "terminal-bench/kv-store-grpc"
  )
  if [[ -n "$ENV_FILE" ]]; then
    args+=(--env-file "$ENV_FILE")
  fi
  if [[ "$HARNESS" == "mini-swe-agent" ]]; then
    args+=(--agent-setup-timeout-multiplier "${AGENT_SETUP_TIMEOUT_MULTIPLIER:-2}")
  fi
  exec harbor run "${args[@]}" --agent "$agent" --model "$model"
fi

TASKS_FILE="${TASKS_FILE:-benchmarks/selected_tasks.json}"
checkpoint_args=(
  --jobs-dir "jobs/$BATCH_ID/$OUTPUT_DIR_HARNESS/full"
  --tasks-file "$TASKS_FILE"
  --batch-id "$BATCH_ID"
  --harness "$HARNESS"
  --model "$MODEL"
  --dataset "$DATASET"
  --agent "$agent"
  --n-concurrent "$N_CONCURRENT"
)
if [[ -n "$ENV_FILE" ]]; then
  checkpoint_args+=(--env-file "$ENV_FILE")
fi
if [[ "$HARNESS" == "mini-swe-agent" ]]; then
  checkpoint_args+=(--setup-timeout-multiplier "${AGENT_SETUP_TIMEOUT_MULTIPLIER:-2}")
fi
exec python3 benchmarks/run_checkpointed_benchmark.py "${checkpoint_args[@]}"
