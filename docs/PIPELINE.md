# Algorithm and training flow

## Survival-weighted advantage

`compute_survival_weight_cox` in
[`core_algos.py`](../verl/verl/trainer/ppo/core_algos.py) computes detached,
causal token weights. For a response with `L` valid tokens, indexed from 1:

```text
ell_t       = log pi_student(y_t) - log pi_teacher(y_t)
delta_t     = 1 - exp(-max(ell_t, 0))
S_0(t)      = 1 - (t / L)^p
lambda_0(t) = log S_0(t - 1) - log S_0(t)
H_t         = sum_{k < t} lambda_0(k) * exp(beta * delta_k)
w_t         = exp(-H_t)
A_t         = -w_t * ell_t
```

The implementation clamps survival probabilities and risk exponents for
numerical stability. The exclusive prefix sum makes a token's mismatch affect
only later weights. Positions count valid response tokens; padding receives zero
weight. Weights do not participate in gradient computation.

[`DataParallelPPOActor.update_policy`](../verl/verl/workers/actor/dp_actor.py)
constructs the distillation signal, applies the survival weights, and passes the
resulting advantages to the selected policy loss.

| Policy-loss field | Function |
| --- | --- |
| `only_reverse_kl_advantages` | Use the negative distillation signal as the advantage |
| `coxopd_enabled` | Apply survival weighting within the reverse-KL advantage path |
| `coxopd_beta` | Nonnegative coefficient controlling mismatch-dependent relative risk |
| `coxopd_p` | Positive shape parameter of the position-based baseline survival |
| `lambda_vals` | Scale the teacher's log-probability correction relative to a frozen base model |
| `multi_teacher_distill` | Select the teacher using each row's `opd_teacher` tag |

These fields live under `actor_rollout_ref.actor.policy_loss`. The launcher
variables `COXOPD_ENABLED`, `COXOPD_BETA`, `COXOPD_P`, and `LAMBDA_VALS` expose the
corresponding fields. Disabling survival weighting uses `A_t = -ell_t`.

## Teacher selection and reference inputs

Single-teacher distillation uses `ref_log_prob`. Multi-teacher data supplies
`extra_info.opd_teacher`, which the dataset loader carries into the batch.
The actor maps `math` to `ref_log_prob` and `code` to `base_ref_log_prob`.

When base-model log probabilities are available and `lambda_vals` differs from
one, the actor uses the corrected signal
`ell_t = log pi_student - log pi_base - lambda_vals * (log pi_teacher - log pi_base)`.
The same survival-weight function is applied to this signal. A coefficient of
one reduces it to the student-teacher log-probability difference.

[`ref_input_utils.py`](../verl/verl/trainer/ppo/ref_input_utils.py) prepares
reference prompts using a reference tokenizer, external critiques, or a supplied
reference solution. It appends the student response tokens and constructs the
corresponding attention masks and position IDs.

## Launch interfaces

The root training wrappers delegate to `verl/examples/coxopd/` and forward
additional Hydra arguments to `verl.trainer.main_ppo`.

| Interface | Function |
| --- | --- |
| `DOMAIN` | Select math or code inputs for single-teacher training |
| `STUDENT_MODEL`, `TEACHER_MODEL` | Select the student and single teacher |
| `MATH_TEACHER_MODEL`, `CODE_TEACHER_MODEL`, `BASE_MODEL` | Select multi-teacher and frozen-base models |
| `DATA_ROOT`, `TRAIN_FILE`, `VAL_FILES` | Select prepared data and override training/validation inputs |
| `VAL_N`, `VAL_BATCH_SIZE`, `TOTAL_EPOCHS`, `TOTAL_STEPS` | Control validation sampling, batching, and training duration |
| `PROJECT_NAME`, `EXP_NAME`, `CKPT_DIR` | Identify logs and checkpoint storage |
| `N_GPUS`, `NNODES`, `MASTER_ADDR`, `NODE_RANK` | Configure distributed launch |

GPU allocation must be compatible with rollout tensor parallelism. Multi-node
launches require consistent code, dependencies, and accessible data/model paths;
the head node starts Ray and waits for the full allocation.

Checkpoint saving, retention, and resume are managed by the trainer. Evaluation
reads complete checkpoints through the [evaluation interfaces](../evaluation/README.md).
