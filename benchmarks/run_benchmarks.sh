#!/usr/bin/env bash
set -euo pipefail

TASKS_FILE="${TASKS_FILE:-benchmarks/selected_tasks.json}"
MODEL="${MODEL:-}"
N_CONCURRENT="${N_CONCURRENT:-1}"
BATCH_ID="${BATCH_ID:-mistral-large-3-$(date -u +%Y%m%dT%H%M%SZ)}"

if [[ -z "$MODEL" ]]; then
  echo "MODEL is required (for example an exact Bedrock model ID)." >&2
  exit 2
fi
if [[ ! -f "$TASKS_FILE" ]]; then
  echo "Missing $TASKS_FILE; freeze tasks with benchmarks/select_tasks.py first." >&2
  exit 2
fi

python3 - <<'PY'
import json
payload = json.load(open("benchmarks/selected_tasks.json", encoding="utf-8"))
assert len(payload["tasks"]) == 30
assert payload["oracle_verification"] == "passed"
PY

export BEDROCK_TEST_MODEL="$MODEL"
export BATCH_ID

for harness in oneclarity-harness mini-swe-agent pi claude-code; do
  echo "=== Harness: $harness ==="
  case "$harness" in
    oneclarity-harness)
      harbor run --dataset terminal-bench@2.1 --agent oneclarity-harness \
        --model "$MODEL" --n-concurrent "$N_CONCURRENT" --jobs-dir "jobs/$BATCH_ID/$harness"
      ;;
    mini-swe-agent)
      harbor run --dataset terminal-bench@2.1 --agent mini-swe-agent \
        --model "bedrock/$MODEL" --n-concurrent "$N_CONCURRENT" --jobs-dir "jobs/$BATCH_ID/$harness"
      ;;
    pi)
      harbor run --dataset terminal-bench@2.1 --agent pi \
        --model "bedrock/$MODEL" --n-concurrent "$N_CONCURRENT" --jobs-dir "jobs/$BATCH_ID/$harness"
      ;;
    claude-code)
      harbor run --dataset terminal-bench@2.1 --agent claude-code \
        --model "$MODEL" --n-concurrent "$N_CONCURRENT" --jobs-dir "jobs/$BATCH_ID/$harness"
      ;;
  esac
done
