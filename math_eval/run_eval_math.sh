#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
exec python3 -m evaluation.run_eval \
  --model "${MODEL_PATH:-Qwen/Qwen3-4B}" \
  --suites "${MATH_BENCHMARKS:-aime24,aime25,aime26,hmmt25_feb,hmmt25_nov}" \
  --out "${EVAL_OUT:-$REPO_ROOT/math_eval/eval_outputs}" \
  --math-n "${EVAL_N:-32}" --max-tokens "${EVAL_MAX_TOKENS:-16384}" \
  --math-tp "${MATH_TP:-2}" --math-seed "${EVAL_SEED:-42}" "$@"
