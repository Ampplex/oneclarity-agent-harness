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

args=(
  --dataset "$DATASET"
  --n-concurrent "$N_CONCURRENT"
  --jobs-dir "jobs/$BATCH_ID/$HARNESS"
)

if [[ "${SMOKE:-0}" == "1" ]]; then
  args+=(--include-task-name "terminal-bench/kv-store-grpc")
else
  TASKS_FILE="${TASKS_FILE:-benchmarks/selected_tasks.json}"
  if [[ ! -f "$TASKS_FILE" ]]; then
    echo "Missing $TASKS_FILE; freeze tasks before a full run." >&2
    exit 2
  fi
  while IFS= read -r task; do
    [[ -n "$task" ]] && args+=(--include-task-name "$task")
  done < <(python3 - "$TASKS_FILE" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("oracle_verification") != "passed" or len(payload.get("tasks", [])) != 30:
    raise SystemExit("Selected task file must contain 30 oracle-verified tasks.")
print("\n".join(payload["tasks"]))
PY
)
fi

if [[ -n "$ENV_FILE" ]]; then
  args+=(--env-file "$ENV_FILE")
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
    args+=(--agent-setup-timeout-multiplier "${AGENT_SETUP_TIMEOUT_MULTIPLIER:-2}")
    ;;
  pi)
    agent="pi"
    model="bedrock/$MODEL"
    ;;
esac

echo "Harbor smoke=$([[ "${SMOKE:-0}" == "1" ]] && echo yes || echo no) harness=$HARNESS model=$MODEL batch=$BATCH_ID"
harbor run "${args[@]}" --agent "$agent" --model "$model"
