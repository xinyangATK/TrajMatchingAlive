# Survival-weighted on-policy distillation

`run_single_teacher.sh` launches distillation with one teacher.
`run_multi_teacher.sh` selects a teacher from each row's `opd_teacher` tag.
The repository-root wrappers `scripts/train_single_teacher.sh` and
`scripts/train_multi_teacher.sh` forward arguments to these launchers.

`COXOPD_ENABLED` controls survival weighting, `COXOPD_BETA` controls the
mismatch-dependent relative risk, and `COXOPD_P` controls the baseline survival
shape. The launchers map these variables to the actor's policy-loss configuration.

See the [algorithm and training flow](../../../docs/PIPELINE.md) for formulas,
teacher routing, and launch interfaces, and the [project README](../../../README.md)
for installation and repository structure.
