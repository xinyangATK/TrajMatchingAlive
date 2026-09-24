#!/usr/bin/env bash
set -euo pipefail
set -x

export PYTHONUNBUFFERED=1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
export PYTHONPATH="${REPO_ROOT}/verl:${PYTHONPATH:-}"

{ set +x; } 2>/dev/null
export WANDB_API_KEY="${WANDB_API_KEY:-}"
set -x
export WANDB_MODE="${WANDB_MODE:-offline}"
export USED_MODEL="${USED_MODEL:-no_api}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"

student_model="${STUDENT_MODEL:-Qwen/Qwen3-4B}"
base_model="${BASE_MODEL:-${student_model}}"
math_teacher="${MATH_TEACHER_MODEL:-Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step1200}"
code_teacher="${CODE_TEACHER_MODEL:-Keven16/Qwen3-4B-Non-Thinking-RL-Code-Step1200}"
LAMBDA_VALS="${LAMBDA_VALS:-1.0}"
COXOPD_ENABLED="${COXOPD_ENABLED:-true}"
COXOPD_BETA="${COXOPD_BETA:-3.0}"
COXOPD_P="${COXOPD_P:-2.0}"

model_tag=$(basename "${student_model}" | tr '[:upper:]' '[:lower:]' | sed -E 's/^qwen[0-9.]*-//')
PROJECT_NAME="${PROJECT_NAME:-opd_mt_${model_tag}}"
EXP_NAME="${EXP_NAME:-cox_mt_opd}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$(echo -n "${PROJECT_NAME}/${EXP_NAME}" | md5sum | cut -c1-16)}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/training}"
DATASET_DIR="${DATA_ROOT}/G-OPD-Training-Data"
train_file="${TRAIN_FILE:-${DATASET_DIR}/math_and_code/train.parquet}"
test_files="${VAL_FILES:-['${DATASET_DIR}/AIME2024/test.parquet', '${DATASET_DIR}/AIME2025/test.parquet', '${DATASET_DIR}/Eurus/code_validation.parquet']}"
test -f "${train_file}" || { echo "Training data not found: ${train_file}" >&2; exit 2; }
if [ -z "${VAL_FILES+x}" ]; then
    for val_file in "${DATASET_DIR}/AIME2024/test.parquet" "${DATASET_DIR}/AIME2025/test.parquet" "${DATASET_DIR}/Eurus/code_validation.parquet"; do
        test -f "${val_file}" || { echo "Validation data not found: ${val_file}" >&2; exit 2; }
    done
fi

VAL_N="${VAL_N:-1}"
[[ "${VAL_N}" =~ ^[1-9][0-9]*$ ]] || { echo "VAL_N must be a positive integer" >&2; exit 2; }
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-$(( 1024 / VAL_N > 0 ? 1024 / VAL_N : 1 ))}"
NCCL_TIMEOUT="${NCCL_TIMEOUT:-3600}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-2}"
TOTAL_STEPS="${TOTAL_STEPS:-null}"
N_GPUS="${N_GPUS:-$(nvidia-smi -L | wc -l)}"
NNODES="${NNODES:-1}"

echo "[multi-teacher] student=${student_model} math=${math_teacher} code=${code_teacher}"
echo "[multi-teacher] Cox-OPD=${COXOPD_ENABLED} beta=${COXOPD_BETA} p=${COXOPD_P} lambda=${LAMBDA_VALS}"

if [ "${NNODES}" -gt 1 ]; then
    HEAD="${MASTER_ADDR}:6379"
    TOTAL_GPUS=$(( N_GPUS * NNODES ))
    if [ "${NODE_RANK:-0}" -ne 0 ]; then
        until ray start --address="${HEAD}" --num-gpus="${N_GPUS}" --block; do sleep 5; done
        exit 0
    fi
    ray start --head --port=6379 --num-gpus="${N_GPUS}" --disable-usage-stats
    export RAY_ADDRESS="${HEAD}"
    until ray status 2>/dev/null | grep -q "/${TOTAL_GPUS}.0 GPU"; do sleep 5; done
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=5.0 \
    algorithm.rollout_correction.rollout_rs=null \
    algorithm.rollout_correction.bypass_mode=false \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    data.train_files=${train_file} \
    data.val_files="${test_files}" \
    data.train_batch_size=1024 \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.max_prompt_length=2048 \
    data.max_response_length=16384 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=True \
    data.seed=42 \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.nccl_timeout=${NCCL_TIMEOUT} \
    actor_rollout_ref.model.path=${student_model} \
    +actor_rollout_ref.model.base_model_path=${base_model} \
    +actor_rollout_ref.ref.model.path=${math_teacher} \
    +actor_rollout_ref.ref.model.base_model_path=${code_teacher} \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
    actor_rollout_ref.actor.policy_loss.multi_teacher_distill=true \
    actor_rollout_ref.actor.policy_loss.lambda_vals=${LAMBDA_VALS} \
    actor_rollout_ref.actor.policy_loss.coxopd_enabled=${COXOPD_ENABLED} \
    actor_rollout_ref.actor.policy_loss.coxopd_beta=${COXOPD_BETA} \
    actor_rollout_ref.actor.policy_loss.coxopd_p=${COXOPD_P} \
    actor_rollout_ref.actor.ppo_mini_batch_size=1024 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=naive \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.logger='["console","wandb"]' \
    trainer.log_val_generations=10 \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXP_NAME} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=10 \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.default_local_dir="${CKPT_DIR:-${REPO_ROOT}/checkpoints/${EXP_NAME}}" \
    trainer.test_freq=10 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.total_training_steps=${TOTAL_STEPS} \
    "$@"
