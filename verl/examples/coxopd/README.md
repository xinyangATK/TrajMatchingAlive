# Survival-weighted on-policy distillation

These are the original training launchers. The public entry points are
`scripts/train_single_teacher.sh` and `scripts/train_multi_teacher.sh` at the
repository root; they forward all arguments to these scripts.

See the [project README](../../../README.md) and
[training configuration](../../../docs/PIPELINE.md).

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `COXOPD_ENABLED` | `true` | Enable survival weighting; `false` uses the OPD advantage |
| `COXOPD_BETA` | `3.0` | Relative-risk coefficient |
| `COXOPD_P` | `2.0` | Baseline survival shape |

Single-teacher (`DOMAIN=math` or `code`) and multi-teacher interfaces remain
available. Paths default to repository-local data/checkpoints and the normal
user Hugging Face cache. W&B defaults to offline logging.
