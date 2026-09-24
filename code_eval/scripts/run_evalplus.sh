#!/usr/bin/env bash
# Original positional interface: dataset model greedy temperature top_p n_samples.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATASET=${1:-humaneval}
MODEL_PATH=${2:-Qwen/Qwen3-4B}
GREEDY=${3:-1}
TEMP=${4:-0.8}
TOP_P=${5:-0.9}
N_SAMPLES=${6:-1}
if [[ "$GREEDY" == 1 ]]; then TEMP=0.0; N_SAMPLES=1; fi
if (( $# > 6 )); then shift 6; else set --; fi
cd "$REPO_ROOT"
exec python3 -m evaluation.run_eval --model "$MODEL_PATH" --suites "$DATASET" \
  --out "${EVAL_OUT:-$REPO_ROOT/evalplus_results}" \
  --code-n "$N_SAMPLES" --temperature "$TEMP" --top-p "$TOP_P" \
  --max-tokens "${EVAL_MAX_TOKENS:-16384}" --code-tp "${CODE_TP:-1}" \
  --code-seed "${CODE_SEED:-0}" "$@"
