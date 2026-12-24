#!/usr/bin/env bash
set -euo pipefail

HARNESS="${1:-}"
MODEL="${BENCHMARK_MODEL_ID:-${MODEL:-}}"
N_CONCURRENT="${N_CONCURRENT:-1}"
DATASET="${DATASET:-terminal-bench/terminal-bench-2-1}"
BATCH_ID="${BATCH_ID:-tb21_qwen3_coder_480b}"
ENV_FILE="${HARNESS_ENV_FILE:-}"

if [[ -z "$HARNESS" || ! "$HARNESS" =~ ^(oneclarity|mini-swe-agent|pi)$ ]]; then
  echo "Usage: $0 {oneclarity|mini-swe-agent|pi}" >&2
  exit 2
fi
if [[ -z "$MODEL" ]]; then
  echo "BENCHMARK_MODEL_ID is required." >&2
  exit 2
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AWS_REGION="${AWS_REGION:-us-west-2}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$AWS_REGION}"

case "$HARNESS" in
  oneclarity)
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
    --jobs-dir "jobs/$BATCH_ID/$HARNESS"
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
  --jobs-dir "jobs/$BATCH_ID/$HARNESS/full"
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
