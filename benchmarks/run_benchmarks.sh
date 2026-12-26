#!/usr/bin/env bash
set -euo pipefail

HARNESS="${1:-}"
ENV_FILE="${HARNESS_ENV_FILE:-}"
BATCH_ID_OVERRIDE="${BATCH_ID:-}"

load_env_credentials() {
  local env_file="$1"
  if [[ -z "$env_file" ]]; then
    return 0
  fi
  if [[ ! -f "$env_file" ]]; then
    echo "HARNESS_ENV_FILE does not exist: $env_file" >&2
    return 2
  fi

  local line key val first last
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    line="${line#export }"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    key="${key%"${key##*[![:space:]]}"}"
    val="${line#*=}"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    if [[ ${#val} -ge 2 ]]; then
      first="${val:0:1}"
      last="${val: -1}"
      if [[ "$first" == '"' && "$last" == '"' ]] || [[ "$first" == "'" && "$last" == "'" ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    case "$key" in
      BENCHMARK_PROVIDER|BENCHMARK_MODEL_ID|OPENAI_API_KEY|OPENAI_BASE_URL|ANTHROPIC_API_KEY|ANTHROPIC_BASE_URL|BEDROCK_API_KEY|AWS_BEARER_TOKEN_BEDROCK|AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|AWS_REGION|AWS_DEFAULT_REGION|AWS_PROFILE)
        if [[ -z "${!key:-}" && -n "$val" ]]; then
          export "$key=$val"
        fi
        ;;
    esac
  done < "$env_file"
}

load_env_credentials "$ENV_FILE"

RAW_MODEL="${BENCHMARK_MODEL_ID:-${MODEL:-}}"
DEFAULT_PROVIDER="${BENCHMARK_PROVIDER:-bedrock}"
N_CONCURRENT="${N_CONCURRENT:-1}"
DATASET="${DATASET:-terminal-bench/terminal-bench-2-1}"

if [[ -z "$HARNESS" || ! "$HARNESS" =~ ^(oneclarity|mini-swe-agent|pi)$ ]]; then
  echo "Usage: $0 {oneclarity|mini-swe-agent|pi}" >&2
  exit 2
fi
if [[ -z "$RAW_MODEL" ]]; then
  echo "BENCHMARK_MODEL_ID is required." >&2
  exit 2
fi

if [[ "$RAW_MODEL" == */* ]]; then
  PROVIDER_RAW="${RAW_MODEL%%/*}"
  MODEL_ID="${RAW_MODEL#*/}"
else
  PROVIDER_RAW="$DEFAULT_PROVIDER"
  MODEL_ID="$RAW_MODEL"
fi

PROVIDER="$(printf '%s' "$PROVIDER_RAW" | tr '[:upper:]' '[:lower:]')"
if [[ -z "$MODEL_ID" ]]; then
  echo "Invalid BENCHMARK_MODEL_ID: '$RAW_MODEL'." >&2
  exit 2
fi
if [[ ! "$PROVIDER" =~ ^(bedrock|openai|anthropic|mock)$ ]]; then
  echo "Unsupported provider '$PROVIDER'. Expected one of: bedrock, openai, anthropic, mock." >&2
  exit 2
fi

HARBOR_MODEL="${PROVIDER}/${MODEL_ID}"
if [[ -n "$BATCH_ID_OVERRIDE" ]]; then
  BATCH_ID="$BATCH_ID_OVERRIDE"
elif [[ "$PROVIDER" == "bedrock" && "$MODEL_ID" == "qwen.qwen3-coder-480b-a35b-v1:0" ]]; then
  BATCH_ID="tb21_qwen3_coder_480b"
else
  MODEL_SLUG="$(printf '%s' "$MODEL_ID" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '_' | cut -c1-64)"
  BATCH_ID="tb21_${PROVIDER}_${MODEL_SLUG}"
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$PROVIDER" == "bedrock" ]]; then
  export AWS_REGION="${AWS_REGION:-us-west-2}"
  export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$AWS_REGION}"
fi

case "$HARNESS" in
  oneclarity)
    agent="harbor_adapter.custom_agent:OneClarityHarborAgent"
    ;;
  mini-swe-agent)
    agent="mini-swe-agent"
    ;;
  pi)
    agent="pi"
    ;;
esac

echo "Harbor smoke=$([[ "${SMOKE:-0}" == "1" ]] && echo yes || echo no) harness=$HARNESS model=$HARBOR_MODEL batch=$BATCH_ID"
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
  exec harbor run "${args[@]}" --agent "$agent" --model "$HARBOR_MODEL"
fi

TASKS_FILE="${TASKS_FILE:-benchmarks/selected_tasks.json}"
checkpoint_args=(
  --jobs-dir "jobs/$BATCH_ID/$HARNESS/full"
  --tasks-file "$TASKS_FILE"
  --batch-id "$BATCH_ID"
  --harness "$HARNESS"
  --provider "$PROVIDER"
  --model "$RAW_MODEL"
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
