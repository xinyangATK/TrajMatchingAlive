# Training configuration

The G-OPD training path is retained. With `COXOPD_ENABLED=true`, a detached causal
survival factor weights the reverse-KL advantage:

```text
ell_t = log pi_student(y_t) - log pi_teacher(y_t)
A_t   = -w_t * ell_t
```

`compute_survival_weight_cox` in `verl/verl/trainer/ppo/core_algos.py` computes the
weights; `verl/verl/workers/actor/dp_actor.py` applies them before the existing
policy loss. Each token's mismatch changes subsequent weights; padding has zero
weight. Defaults are `COXOPD_BETA=3.0`, `COXOPD_P=2.0`. `COXOPD_ENABLED=false`
restores the unweighted OPD advantage.

## Entry points and data

After installation and data preparation, run from the repository root:

```bash
DOMAIN=math bash scripts/train_single_teacher.sh
DOMAIN=code bash scripts/train_single_teacher.sh
bash scripts/train_multi_teacher.sh
```

Wrappers delegate to the original launchers under `verl/examples/coxopd/`. All
three use batch size 1024, learning rate 1e-5, prompt length 2048, response length
16384, and one rollout per prompt. Additional Hydra arguments are forwarded.

| Run | Training file under `G-OPD-Training-Data/` | Validation | Run length |
| --- | --- | --- | --- |
| Single math | `DeepMath-103K/train_filtered_level6.parquet` | AIME24/25, n=32 | 2 epochs |
| Single code | `Eurus/code_train.parquet` | Eurus code, n=1 | 100 steps, epoch cap 5 |
| Multi teacher | `math_and_code/train.parquet` | AIME24/25 and Eurus code, n=1 | 2 epochs |

`DATA_ROOT` is the parent of `G-OPD-Training-Data/`, defaulting to
`<repository>/data/training`. `TRAIN_FILE` and `VAL_FILES` override inputs;
`VAL_N`, `VAL_BATCH_SIZE`, `TOTAL_EPOCHS`, and `TOTAL_STEPS` override run settings.
Keep paths consistent between preparation and training.

Multi-teacher data must retain `extra_info.opd_teacher` (`math` or `code`) on every
row. The loader carries it into the batch, and the actor selects the corresponding
teacher before computing survival weights. `LAMBDA_VALS=1.0` uses standard
per-teacher reverse KL. The G-OPD routing path also loads a frozen base model
(`BASE_MODEL`, default `STUDENT_MODEL`). Preparation checks tags and records counts
without altering the mixture.

## Models, hardware, and logging

See the [root README](../README.md) for model defaults and overrides. Supply local
immutable snapshots for fixed revisions; training model IDs are not pinned.
`N_GPUS` defaults to `nvidia-smi`'s GPU count. Rollout TP defaults to 4; use a
compatible allocation or override
`actor_rollout_ref.rollout.tensor_model_parallel_size`. Memory requirements depend
on response length, batch size, and the additional frozen models.

W&B defaults to offline logging. Set `WANDB_MODE=online` after authenticating, or
append `trainer.logger='["console"]'` for console-only logging. `HF_HOME` uses the
normal user cache unless overridden. Never commit credentials.

## Checkpoints and resume

`CKPT_DIR` defaults to `<repository>/checkpoints/<EXP_NAME>`. Training saves every
10 steps, keeps the latest three actor checkpoints, and automatically resumes
from that directory. Use distinct names for independent runs. Increase
`trainer.max_actor_ckpt_to_keep` for longer [evaluation sweeps](../evaluation/README.md).
Choose persistent storage when running on an ephemeral machine; checkpoints are
written directly to the selected directory.

## Multi-node launches

The inherited Ray launch path is retained. Start the same command on every node,
with consistent `NNODES`, `N_GPUS`, and `MASTER_ADDR`, and a distinct `NODE_RANK`
(head: 0). The head uses port 6379 and waits for the complete GPU allocation.
Data/model/checkpoint paths must be accessible where needed; code and dependencies
must match across nodes. Adapt process allocation to your scheduler.
