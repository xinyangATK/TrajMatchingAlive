#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL_PATH=Qwen/Qwen3-4B
STYLE=Qwen3-4B-NonThinking
ARGS=()
while (( $# )); do
  case "$1" in
    -m|--model) STYLE=$2; shift 2 ;;
    -l|--local_model_path) MODEL_PATH=$2; shift 2 ;;
    -g|--gpu) ARGS+=(--gpus "$2"); shift 2 ;;
    -n|--n) ARGS+=(--code-n "$2"); shift 2 ;;
    -t|--temperature) ARGS+=(--temperature "$2"); shift 2 ;;
    -p|--top_p) ARGS+=(--top-p "$2"); shift 2 ;;
    -b|--batch_size) ARGS+=(--lcb-batch-size "$2"); shift 2 ;;
    -k|--max_tokens) ARGS+=(--max-tokens "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [[ "$STYLE" != Qwen3-4B-NonThinking ]]; then
  echo "Use --model Qwen3-4B-NonThinking and --local_model_path for the checkpoint" >&2
  exit 1
fi
cd "$REPO_ROOT"
exec python3 -m evaluation.run_eval --model "$MODEL_PATH" --suites lcb \
  --out "${EVAL_OUT:-$REPO_ROOT/lcb_outputs}" \
  --lcb-version "${LCB_VERSION:-v6}" --max-tokens "${EVAL_MAX_TOKENS:-16384}" \
  --code-tp "${CODE_TP:-1}" --code-seed "${CODE_SEED:-0}" "${ARGS[@]}"
