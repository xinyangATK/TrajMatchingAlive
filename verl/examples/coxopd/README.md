# Cox-OPD Training

[Project home](../../../README.md) · [Evaluation](../../../evaluation/README.md)

Run all commands from the **repository root** after [installation and data preparation](../../../README.md#quick-start). Both launchers generate student responses, score them with frozen teachers, apply survival weighting, and save student checkpoints.

## Launch modes

The root wrappers forward arguments to [`run_single_teacher.sh`](run_single_teacher.sh) and [`run_multi_teacher.sh`](run_multi_teacher.sh).

```bash
# Single math teacher
DOMAIN=math EXP_NAME=single_math bash scripts/train_single_teacher.sh

# Single code teacher
DOMAIN=code EXP_NAME=single_code bash scripts/train_single_teacher.sh

# Per-row math/code teacher routing
EXP_NAME=multi_teacher bash scripts/train_multi_teacher.sh
```

### Model selection

| Variable | Use |
| :--- | :--- |
| `STUDENT_MODEL` | Student Hugging Face ID or local directory |
| `TEACHER_MODEL` | Single teacher; the default depends on `DOMAIN` |
| `MATH_TEACHER_MODEL`, `CODE_TEACHER_MODEL` | Multi-teacher sources, selected by `extra_info.opd_teacher` |
| `BASE_MODEL` | Multi-teacher frozen base; defaults to `STUDENT_MODEL` |

For example:

```bash
DOMAIN=math \
STUDENT_MODEL=/path/to/student \
TEACHER_MODEL=/path/to/teacher \
EXP_NAME=single_math_custom \
bash scripts/train_single_teacher.sh
```

The launchers use non-thinking chat templates. Replacement models need compatible response-token vocabularies and prompt handling. Multi-teacher training loads both teachers and the frozen base, including when `LAMBDA_VALS=1.0`.

## Data contract

`python3 scripts/prepare_data.py --domain all` prepares every mode; use `math`, `code`, or `multi` for one mode. Paths below are relative to `DATA_ROOT/G-OPD-Training-Data/`. `DATA_ROOT` defaults to `<repository>/data/training`; export it before both preparation and training when using another location.

| Mode | Training file | Validation files |
| :--- | :--- | :--- |
| Single math | `DeepMath-103K/train_filtered_level6.parquet` | `AIME2024/test.parquet`, `AIME2025/test.parquet` |
| Single code | `Eurus/code_train.parquet` | `Eurus/code_validation.parquet` |
| Multi teacher | `math_and_code/train.parquet` | Both AIME files and the Eurus validation file |

For custom inputs, set `TRAIN_FILE` and supply `VAL_FILES` as a **Hydra list expression**:

```bash
TRAIN_FILE=/path/to/train.parquet \
VAL_FILES="['/path/to/validation.parquet']" \
DOMAIN=math EXP_NAME=single_math_custom_data \
bash scripts/train_single_teacher.sh
```

Parquet rows must follow the bundled RL dataset schema, including chat prompts and scorer metadata. Mixed data must carry `extra_info.opd_teacher` with `math` or `code` on each row. The preparation utility validates routing tags in downloaded mixed data; custom files need the same validation before launch.

## Configuration

Launcher settings override trainer defaults; Hydra arguments appended to the command override launcher settings. Use environment variables for data paths so the shell's input checks see the intended files.

### Weighting controls

| Variable | Default | Function |
| :--- | :--- | :--- |
| `COXOPD_ENABLED` | `true` | Enable survival weighting; `false` uses unweighted distillation |
| `COXOPD_BETA` | `3.0` | Sensitivity to student–teacher deviation; accepts nonnegative values |
| `COXOPD_P` | `2.0` | Depth-prior shape; accepts positive values |
| `LAMBDA_VALS` | `1.0` | Multi-teacher base-model correction; one uses the standard student–teacher signal |

`COXOPD_BETA=0` keeps position-dependent weighting. Set `COXOPD_ENABLED=false` to disable weighting entirely. Larger `COXOPD_P` values shift baseline risk toward later tokens.

### Run controls

| Variable | Function |
| :--- | :--- |
| `EXP_NAME`, `CKPT_DIR` | Run name and checkpoint path; default path is `checkpoints/<EXP_NAME>` |
| `TOTAL_EPOCHS`, `TOTAL_STEPS` | Training duration; `TOTAL_STEPS=null` uses the epoch-derived limit |
| `VAL_N`, `VAL_BATCH_SIZE` | Validation samples per prompt and batch size |
| `N_GPUS`, `NNODES` | GPUs per node and node count |
| `PROJECT_NAME`, `WANDB_MODE` | Logging group and W&B mode; W&B defaults to `offline` |
| `HF_HOME`, `NCCL_TIMEOUT` | Model cache path and communication timeout in seconds |

Set `TOTAL_EPOCHS` and `TOTAL_STEPS` consistently: the epoch count bounds the training loop even with an explicit step limit. Remaining defaults are defined in the launchers.

For console-only logging, append `'trainer.logger=["console"]'`. For online W&B logging, authenticate in the runtime environment and set `WANDB_MODE=online`.

## Resource configuration

Rollout tensor parallelism defaults to **4**. `N_GPUS` is inferred from `nvidia-smi`; set it explicitly when restricting visible GPUs. The allocation must fit the student, frozen models, batches, and generation cache.

| Resource | Hydra override |
| :--- | :--- |
| Rollout tensor parallelism | `actor_rollout_ref.rollout.tensor_model_parallel_size` |
| Rollout memory fraction | `actor_rollout_ref.rollout.gpu_memory_utilization` |
| Response length | `data.max_response_length` |
| Global training batch | `data.train_batch_size` |
| Actor minibatch | `actor_rollout_ref.actor.ppo_mini_batch_size` |
| Actor microbatch per GPU | `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` |
| Parameter / optimizer offload | `actor_rollout_ref.actor.fsdp_config.param_offload` / `optimizer_offload` |

If all models and batches fit on one GPU, override parallelism as follows:

```bash
CUDA_VISIBLE_DEVICES=0 N_GPUS=1 \
DOMAIN=math EXP_NAME=single_math_tp1 \
bash scripts/train_single_teacher.sh \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

Changing parallelism alone does not reduce batch sizes or response lengths.

## Checkpoints and resume

Checkpoints are saved every **10 steps**, with the latest **3** retained. Validation runs before training and every **10 steps**. Checkpoints live under `checkpoints/<EXP_NAME>/global_step_<N>/`; the root's `latest_checkpointed_iteration.txt` records the latest saved step.

| Goal | Setting |
| :--- | :--- |
| Resume automatically | Reuse the same checkpoint directory; `trainer.resume_mode=auto` is the default |
| Start a fresh run | Choose a new name/directory and append `trainer.resume_mode=disable` |
| Resume a chosen step | Append `trainer.resume_mode=resume_path` and `trainer.resume_from_path=/path/to/global_step_N` |
| Keep all saved steps | Append `trainer.max_actor_ckpt_to_keep=null` |
| Change save / validation intervals | Set `trainer.save_freq` / `trainer.test_freq` |

Resume takes the **step directory**. Model export takes its **`actor/` subdirectory**. Keep the original training state when exporting a student for inference.

## Multi-node training

Use matching code, dependencies, model/data paths, and accessible checkpoint storage on all nodes. Run the same launcher with a shared `MASTER_ADDR`, consistent `NNODES` and `N_GPUS`, and a distinct `NODE_RANK`.

Example for two nodes with four GPUs each:

```bash
# Head node
MASTER_ADDR="<head-address>" NNODES=2 NODE_RANK=0 N_GPUS=4 \
EXP_NAME=multi_teacher_distributed bash scripts/train_multi_teacher.sh
```

```bash
# Worker node
MASTER_ADDR="<head-address>" NNODES=2 NODE_RANK=1 N_GPUS=4 \
EXP_NAME=multi_teacher_distributed bash scripts/train_multi_teacher.sh
```

Replace `<head-address>` with the reachable head-node address. Rank zero starts Ray on port **6379**, waits for the full GPU allocation, and launches training; the other nodes join as workers.

## Inference and evaluation

Follow [student export and generation](../../../README.md#inference) to create and use a Hugging Face model. For checkpoint evaluation, `scripts/evaluate.sh --checkpoint-root` performs the merge automatically; use `--model` for an existing export and `scripts/evaluate_checkpoints.sh` for multiple steps.

Inference and evaluation use the student alone. See the [evaluation guide](../../../evaluation/README.md) for complete commands, benchmark selection, sampling, GPU allocation, and outputs. In-training validation has separate sampling and scheduling controls.
