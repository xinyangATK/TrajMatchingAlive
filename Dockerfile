# Training and evaluation runtime: Python 3.10 / CUDA 12.4.
# Build from the repository root: docker build -t traj-matching-alive .
FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    git wget curl build-essential \
    python3.10 python3.10-dev python3.10-venv python3-pip \
    libgl1-mesa-glx libglib2.0-0 \
    rdma-core ibverbs-providers libibverbs1 librdmacm1 ibverbs-utils \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && pip install --upgrade pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install deps first (versions pinned inside the script). Copy ONLY the installer
# so this slow layer stays cached unless the installer itself changes.
COPY verl/scripts/install_vllm_sglang_mcore.sh ./verl/scripts/install_vllm_sglang_mcore.sh
RUN USE_MEGATRON=0 USE_SGLANG=0 bash verl/scripts/install_vllm_sglang_mcore.sh

# verl from source WITHOUT deps (deps installed above; --no-deps keeps the pinned
# versions instead of letting verl's setup.py bump them).
COPY . .
RUN python3 -m pip install --no-deps -e ./verl \
    && python3 -m pip install -r evaluation/requirements.txt
