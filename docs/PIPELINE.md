# Algorithm and pipeline

[Project home](../README.md) · [Training launchers](../verl/examples/coxopd/README.md) · [Evaluation guide](../evaluation/README.md)

This reference follows a training batch from student rollout to policy update, then connects the saved actor to inference and evaluation. Operational commands and environment variables are maintained in the [launcher guide](../verl/examples/coxopd/README.md).

## Training data flow

| Stage | Input | Output and responsibility |
| :--- | :--- | :--- |
| Load data | Prepared Parquet rows | Prompts, scoring metadata, and optional per-row `opd_teacher` tags |
| Generate responses | Prompts and current student | Sampled response tokens and their valid-token mask |
| Score tokens | Student responses and frozen models | Student, teacher, and optional base-model log probabilities |
| Construct the signal | Log probabilities and routing tags | A token-wise distillation signal `ell_t` |
| Weight and update | Signal and response mask | Detached survival weights, advantages, and the selected policy loss |
| Save the actor | Updated student and trainer state | FSDP checkpoints for resume, export, or evaluation |

The launchers enable `actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages`. The actor constructs the distillation advantage in this branch, then sends it to the policy-loss function along with any rollout-correction weights.

## Survival-weighted advantage

For valid response positions indexed from one to `L`, the standard distillation signal is:

$$
\ell_t = \log\pi_{\mathrm{student}}(y_t\mid x,y_{<t})
       - \log\pi_{\mathrm{teacher}}(y_t\mid x,y_{<t}).
$$

The survival weights are constructed as follows:

```text
delta_t     = 1 - exp(-max(ell_t, 0))
S_0(t)      = 1 - (t / L)^p
lambda_0(t) = log S_0(t - 1) - log S_0(t)
H_t         = sum_{k < t} lambda_0(k) * exp(beta * delta_k)
w_t         = exp(-H_t)
A_t         = -w_t * ell_t
```

`compute_survival_weight_cox` accepts the signal and a binary response mask, both shaped `(batch, response_length)`. It returns detached float32 weights of the same shape.

- **Causality:** the exclusive prefix sum uses only earlier mismatch terms. Token `t` first affects the weight of token `t + 1`.
- **Masking:** positions count valid response tokens. Padding has zero weight.
- **Numerical stability:** the implementation clamps survival probabilities and relative-risk exponents.
- **Gradients:** weights are computed under `torch.no_grad()` from a detached signal.

`beta` must be nonnegative, `p` positive, and the numerical survival floor `eps` strictly between zero and one. Disabling `coxopd_enabled` leaves the advantage as `-ell_t`. The flag is effective within the reverse-KL advantage path.

## Teacher routing and base correction

Single-teacher training reads `ref_log_prob`. Multi-teacher training carries `extra_info.opd_teacher` from the dataset into the batch and selects the teacher for each row:

| Routing tag | Teacher log probabilities | Launcher model variable |
| :--- | :--- | :--- |
| `math` | `ref_log_prob` | `MATH_TEACHER_MODEL` |
| `code` | `base_ref_log_prob` | `CODE_TEACHER_MODEL` |

The frozen base model supplies `base_log_prob`. When base-model fields are available and `lambda_vals` differs from one, the actor constructs:

```text
ell_t = log pi_student - log pi_base
        - lambda_vals * (log pi_teacher - log pi_base)
```

For `lambda_vals = 1`, the signal reduces to the student-teacher difference. Teacher selection and base correction happen **before** survival weighting. The weight function therefore receives whichever distillation signal the actor has constructed.

Custom mixed data must provide valid routing tags; the prepared-data downloader validates them. The actor's fallback for missing tags uses the primary reference distribution, so tags are essential for the intended per-row routing.

## Reference-context support

The bundled trainer also supports reference scoring with a different prompt template, external critiques, or a supplied reference solution:

| Utility in `ref_input_utils.py` | Reference context |
| :--- | :--- |
| `prepare_ref_model_inputs` | Re-encode prompts with the reference tokenizer and chat template |
| `prepare_critique_distillation_inputs` | Add the student solution and an externally generated critique |
| `prepare_ref_model_inputs_based_on_correct_solution` | Combine the problem and `extra_info.ref_solution` in one user message |

These utilities append the existing student response token IDs and construct reference attention masks and position IDs. They require raw chat prompts and compatible response-token semantics. The two `coxopd` launchers enable raw chat data; reference-context modes require their own trainer configuration.

## From training to inference

An FSDP checkpoint stores actor shards plus training state. The model merger reads the checkpoint's `actor/` directory and writes Hugging Face weights, configuration, and tokenizer metadata. Standalone inference loads that exported student.

The unified evaluator accepts either an exported model or a checkpoint root. For checkpoints, it validates the required files, merges into a cache, generates benchmark responses, scores them, and verifies completion. Teacher models and survival weights are used during training only.

Use the [inference walkthrough](../README.md#inference) for export and generation, or the [evaluation guide](../evaluation/README.md) for checkpoint evaluation and sweeps.

## Implementation map

| Component | Source |
| :--- | :--- |
| Survival-weight construction | [`compute_survival_weight_cox`](../verl/verl/trainer/ppo/core_algos.py) |
| Teacher selection, signal construction, and weighted advantage | [`DataParallelPPOActor.update_policy`](../verl/verl/workers/actor/dp_actor.py) |
| Actor configuration fields | [`PolicyLossConfig`](../verl/verl/workers/config/actor.py) and [`actor.yaml`](../verl/verl/trainer/config/actor/actor.yaml) |
| Teacher/base-model scoring and checkpointing | [`fsdp_workers.py`](../verl/verl/workers/fsdp_workers.py) |
| Training orchestration and reference-input preparation | [`ray_trainer.py`](../verl/verl/trainer/ppo/ray_trainer.py) and [`ref_input_utils.py`](../verl/verl/trainer/ppo/ref_input_utils.py) |
| Dataset metadata and teacher tags | [`rl_dataset.py`](../verl/verl/utils/dataset/rl_dataset.py) |
| Model/checkpoint evaluation | [`run_eval.py`](../evaluation/run_eval.py) |
| Checkpoint discovery and concurrent evaluation | [`sweep_eval.py`](../evaluation/sweep_eval.py) |
