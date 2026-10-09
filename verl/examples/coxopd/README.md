<div align="center">

# Cox-OPD Training

**Training launcher guide · Trajectory Matching While Alive**

[Project home](../../../README.md) · [Algorithm](../../../docs/PIPELINE.md) · [Evaluation](../../../evaluation/README.md)

</div>

---

Cox-OPD gives teacher matching a latent lifetime within each student rollout. Marginalizing that lifetime produces token weights that combine a depth prior with accumulated student–teacher deviations. The full response is generated; the weights determine its distillation credit.

Both launchers sample student responses, score them with frozen teachers, apply detached survival weights, and save FSDP actor checkpoints. Weight computation uses the existing token scores and realized response lengths, with no additional teacher continuations, outcome labels, or lifetime samples. See the [method overview](../../../README.md#method) for the research motivation and the [algorithm reference](../../../docs/PIPELINE.md#matching-lifetime) for the lifetime model.

**Run every command in this guide from the repository root.** Complete the [installation and data preparation](../../../README.md#quick-start) first.

[Launch modes](#launch-modes) · [Data contract](#data-contract) · [Configuration](#configuration) · [Resources](#resource-configuration) · [Checkpoints](#checkpoints-and-resume) · [Multi-node](#multi-node-training) · [Inference and evaluation](#inference-and-evaluation)

## Launch modes

| Mode | Root entry point | Local launcher |
| :--- | :--- | :--- |
| Single teacher | [`scripts/train_single_teacher.sh`](../../../scripts/train_single_teacher.sh) | [`run_single_teacher.sh`](run_single_teacher.sh) |
| Multi teacher | [`scripts/train_multi_teacher.sh`](../../../scripts/train_multi_teacher.sh) | [`run_multi_teacher.sh`](run_multi_teacher.sh) |

The root wrappers set the working directory and forward all arguments. The local launchers invoke `python3 -m verl.trainer.main_ppo`.

### Single teacher

`DOMAIN` selects the math or code data path and its teacher. The student scores its own sampled responses against that teacher.

```bash
DOMAIN=math EXP_NAME=single_math bash scripts/train_single_teacher.sh
DOMAIN=code EXP_NAME=single_code bash scripts/train_single_teacher.sh
```

Override model sources with Hugging Face IDs or local model directories:

```bash
DOMAIN=math \
STUDENT_MODEL=/path/to/student \
TEACHER_MODEL=/path/to/teacher \
EXP_NAME=single_math_custom \
bash scripts/train_single_teacher.sh
```

### Multi teacher

Each data row carries a routing tag. The actor selects the corresponding frozen teacher before computing its distillation signal and survival weights.

```bash
EXP_NAME=multi_teacher bash scripts/train_multi_teacher.sh
```

| Data tag | Teacher source | Batch log-probability field |
| :--- | :--- | :--- |
| `math` | `MATH_TEACHER_MODEL` | `ref_log_prob` |
| `code` | `CODE_TEACHER_MODEL` | `base_ref_log_prob` |

`BASE_MODEL` supplies a separate frozen base distribution through `base_log_prob`. It defaults to `STUDENT_MODEL` and is loaded by the multi-teacher launcher even when the correction coefficient is one.

```bash
STUDENT_MODEL=/path/to/student \
MATH_TEACHER_MODEL=/path/to/math-teacher \
CODE_TEACHER_MODEL=/path/to/code-teacher \
BASE_MODEL=/path/to/base \
EXP_NAME=multi_teacher_custom \
bash scripts/train_multi_teacher.sh
```

The current launchers use non-thinking chat templates. Teacher scores must correspond to the student's response token IDs; use compatible token vocabularies and prompt handling when substituting models. Additional reference-context utilities are described in the [pipeline reference](../../../docs/PIPELINE.md#reference-context-support).

## Data contract

Prepare the files required by the chosen mode:

```bash
python3 scripts/prepare_data.py --domain math
python3 scripts/prepare_data.py --domain code
python3 scripts/prepare_data.py --domain multi
```

Alternatively, `--domain all` prepares all three paths. Paths below are relative to `$DATA_ROOT/G-OPD-Training-Data/`; `DATA_ROOT` defaults to `<repository>/data/training`.

| Mode | Training input | Validation inputs |
| :--- | :--- | :--- |
| Single math | `DeepMath-103K/train_filtered_level6.parquet` | `AIME2024/test.parquet`, `AIME2025/test.parquet` |
| Single code | `Eurus/code_train.parquet` | `Eurus/code_validation.parquet` |
| Multi teacher | `math_and_code/train.parquet` | Both AIME files and the Eurus validation file |

The preparation utility resolves the dataset revision, checks nonempty Parquet files, and writes per-domain manifests containing file hashes and row counts. For the mixed training file, it requires `extra_info.opd_teacher` to be `math` or `code` on every row and verifies that both groups are present.

### Custom inputs

`TRAIN_FILE` replaces the training file. `VAL_FILES` is a **Hydra list expression** of validation files:

```bash
TRAIN_FILE=/path/to/train.parquet \
VAL_FILES="['/path/to/validation.parquet']" \
DOMAIN=math EXP_NAME=single_math_custom_data \
bash scripts/train_single_teacher.sh
```

Custom data must follow the bundled RL dataset and reward-manager schema, including chat prompts and the metadata required by its scorer. Mixed training data must retain the teacher tags. The launchers check input paths but do not run the preparation utility's routing validation on custom files.

## Configuration

### How overrides are applied

Configuration is assembled in this order:

1. The trainer loads its Hydra configuration.
2. The launcher sets its fields, using environment variables where exposed.
3. Additional command-line Hydra overrides are appended to the training invocation.

Use environment variables for paths checked by the shell launcher, especially `TRAIN_FILE` and `VAL_FILES`. Appended Hydra overrides are processed after those checks.

### Survival weighting

Both launchers enable `only_reverse_kl_advantages`. Within that path, survival weighting changes the advantage to `A_t = -stop_gradient(w_t) * ell_t`. At a fixed realized length, the weight of token `t` depends on deviations before `t`; its own deviation first changes the weight of token `t + 1`.

| Environment variable | Launcher default | Meaning |
| :--- | :--- | :--- |
| `COXOPD_ENABLED` | `true` | Apply detached survival weights; `false` uses the unweighted distillation advantage |
| `COXOPD_BETA` | `3.0` | Nonnegative sensitivity to deviation in the Cox risk multiplier |
| `COXOPD_P` | `2.0` | Positive depth-prior shape; larger values shift baseline risk toward later tokens |
| `LAMBDA_VALS` | `1.0` | Multi-teacher correction coefficient relative to the frozen base model |

These map to `actor_rollout_ref.actor.policy_loss.{coxopd_enabled,coxopd_beta,coxopd_p,lambda_vals}`. `LAMBDA_VALS` is read by the multi-teacher launcher.

**Depth prior and uniform credit are different modes.** Setting `COXOPD_BETA=0` retains `w_t = 1 - ((t - 1) / L)^p` on valid tokens, up to numerical clamps. Use `COXOPD_ENABLED=false` for unweighted distillation. The implementation accepts `p > 0`; the paper's Cox construction uses `p >= 1`.

For standard distillation, `ell_t = log pi_student - log pi_teacher`. With base-model correction, it becomes:

```text
ell_t = log pi_student - log pi_base
        - lambda_vals * (log pi_teacher - log pi_base)
```

A coefficient of one reduces this to the student-teacher difference. The survival function consumes the resulting signal after teacher selection. See [the full equations](../../../docs/PIPELINE.md#survival-weighted-advantage).

### Model, data, and runtime controls

| Variable | Scope | Function |
| :--- | :--- | :--- |
| `DOMAIN` | Single teacher | Select `math` or `code` |
| `STUDENT_MODEL` | Both | Student model source |
| `TEACHER_MODEL` | Single teacher | Teacher model source |
| `MATH_TEACHER_MODEL`, `CODE_TEACHER_MODEL`, `BASE_MODEL` | Multi teacher | Frozen teacher and base-model sources |
| `DATA_ROOT` | Both | Parent of the prepared dataset directory |
| `TRAIN_FILE`, `VAL_FILES` | Both | Training file and validation file list |
| `VAL_N`, `VAL_BATCH_SIZE` | Both | Validation samples per prompt and validation batch size |
| `TOTAL_EPOCHS`, `TOTAL_STEPS` | Both | Training duration; `TOTAL_STEPS=null` uses the epoch-derived limit |
| `PROJECT_NAME`, `EXP_NAME` | Both | Logging group and run identity |
| `CKPT_DIR` | Both | Checkpoint directory; defaults to `<repository>/checkpoints/<EXP_NAME>` |
| `N_GPUS`, `NNODES` | Both | GPUs per node and node count |
| `NCCL_TIMEOUT` | Both | Distributed communication timeout in seconds |
| `HF_HOME`, `WANDB_MODE` | Both | Model cache location and W&B logging mode |

The executable launchers define model selections and remaining defaults. Use local model snapshots and the preparation utility's `--revision` option when fixed model/data revisions are needed.

`TOTAL_STEPS` sets the step limit and optimizer schedule; `TOTAL_EPOCHS` also bounds the outer training loop. Set both consistently when choosing a step-based duration.

## Resource configuration

Training rollout TP is set to **4** by both launchers. `N_GPUS` is inferred from `nvidia-smi` unless supplied, so set it explicitly when using a restricted allocation. The worker allocation must be compatible with the selected tensor-parallel size.

| Resource | Hydra field |
| :--- | :--- |
| Rollout tensor parallelism | `actor_rollout_ref.rollout.tensor_model_parallel_size` |
| Rollout memory fraction | `actor_rollout_ref.rollout.gpu_memory_utilization` |
| Response length limit | `data.max_response_length` |
| Global training batch | `data.train_batch_size` |
| Actor minibatch | `actor_rollout_ref.actor.ppo_mini_batch_size` |
| Actor microbatch per GPU | `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` |
| Actor parameter / optimizer offload | `actor_rollout_ref.actor.fsdp_config.param_offload` / `optimizer_offload` |

For an allocation where the models and batches fit on one GPU, the parallelism override is:

```bash
CUDA_VISIBLE_DEVICES=0 N_GPUS=1 \
DOMAIN=math EXP_NAME=single_math_tp1 \
bash scripts/train_single_teacher.sh \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

Changing TP alone does not reduce response lengths or batch sizes. Account for the student, frozen models, activation memory, and rollout cache when sizing the job. Multi-teacher training loads two teachers and the frozen base.

## Checkpoints and resume

Both launchers save actor checkpoints every **10 steps**, retain the latest **3**, and inherit the trainer's `resume_mode=auto`. Validation runs before training and every **10 steps**.

```text
checkpoints/<EXP_NAME>/
├── latest_checkpointed_iteration.txt
└── global_step_<N>/
    ├── actor/
    │   ├── fsdp_config.json
    │   ├── model_world_size_<W>_rank_<R>.pt
    │   ├── optim_world_size_<W>_rank_<R>.pt
    │   ├── extra_state_world_size_<W>_rank_<R>.pt
    │   └── huggingface/
    └── data.pt                     Data-loader state
```

Reusing `EXP_NAME` with the same checkpoint directory resumes available training state. Choose a distinct name and directory for an independent run. To start fresh explicitly:

```bash
DOMAIN=math EXP_NAME=single_math_fresh \
bash scripts/train_single_teacher.sh trainer.resume_mode=disable
```

For a chosen checkpoint, set `trainer.resume_mode=resume_path` and `trainer.resume_from_path=/path/to/global_step_N`. This path names the step directory; the model-export command instead takes its `actor/` subdirectory.

To retain every actor checkpoint for later sweeps, append `trainer.max_actor_ckpt_to_keep=null`. Saving and validation frequencies are controlled by `trainer.save_freq` and `trainer.test_freq`.

### Logging

The launchers enable console and W&B logging, with `WANDB_MODE=offline`. For online logging, authenticate in the runtime environment and set `WANDB_MODE=online`. The W&B run ID is derived from `PROJECT_NAME/EXP_NAME` unless `WANDB_RUN_ID` is supplied.

For console-only logging, append:

```bash
DOMAIN=math EXP_NAME=single_math_console \
bash scripts/train_single_teacher.sh 'trainer.logger=["console"]'
```

## Multi-node training

Run the same launcher on every node with a shared `MASTER_ADDR`, consistent `NNODES` and `N_GPUS`, and a distinct `NODE_RANK`. Rank zero starts the Ray head on port **6379**, waits for the full GPU allocation, and starts the trainer; other nodes join as workers.

For a two-node allocation with four GPUs per node:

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

Replace `<head-address>` with the reachable head-node address before running. Nodes need matching code and dependencies, compatible model/data paths, and access to checkpoint storage. The launcher performs local input-file checks on each node before joining Ray.

## Inference and evaluation

The saved **student actor** is the input to both downstream paths:

| Goal | Next step |
| :--- | :--- |
| Generate answers or reuse the model | [Export to Hugging Face and run student inference](../../../README.md#inference) |
| Evaluate a saved checkpoint | Pass `--checkpoint-root` and optional `--step` to `scripts/evaluate.sh` |
| Evaluate an exported model | Pass `--model` to `scripts/evaluate.sh` |
| Compare saved steps | Run `scripts/evaluate_checkpoints.sh` with a step selector |

```bash
bash scripts/evaluate.sh \
  --checkpoint-root checkpoints/single_math \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

Evaluation automatically merges checkpoint weights into its cache. It uses the student alone; teacher models and survival-weight parameters are not inference inputs. In-training validation and the standalone evaluator have separate sampling and scheduling controls. See the [evaluation guide](../../../evaluation/README.md) for benchmark selection, GPU grouping, output formats, and resume behavior.
