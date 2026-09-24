#!/usr/bin/env bash
# Run inside a dedicated Python 3.10 environment on Linux x86-64 / CUDA 12.4.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
USE_MEGATRON=0 USE_SGLANG=0 bash verl/scripts/install_vllm_sglang_mcore.sh
python3 -m pip install --no-deps -e ./verl
python3 -m pip install -r evaluation/requirements.txt
