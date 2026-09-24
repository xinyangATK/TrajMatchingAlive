# Third-party notices

This project builds on G-OPD and includes modified copies of training and
evaluation projects. Preserve their license files and existing source headers.

| Component | Upstream | License in this tree |
| --- | --- | --- |
| G-OPD codebase | [RUCBM/G-OPD](https://github.com/RUCBM/G-OPD) | [MIT](LICENSE), original copyright retained |
| verl | [volcengine/verl](https://github.com/volcengine/verl) | [Apache-2.0](verl/LICENSE) |
| EvalPlus | [evalplus/evalplus](https://github.com/evalplus/evalplus) | [Apache-2.0](code_eval/coding/evalplus/LICENSE) |
| LiveCodeBench | [LiveCodeBench/LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | [MIT](code_eval/coding/LiveCodeBench/LICENSE) |

The bundled sources are not pristine upstream releases. Project changes include
G-OPD teacher/base-model routing, survival-weighted advantages and configuration,
portable launch scripts, and unified checkpoint evaluation with output validation
and resumable generation. Upstream repository administration files are omitted.
Individual files may carry additional attribution or license notices.

Model weights and training datasets are downloaded separately and retain their
respective model/dataset terms. Included benchmark data is not relicensed by the
root code license. In particular, the AIME 2026 snapshot is documented under
[its own data notice](data/aime26/README.md), including the upstream
CC BY-NC-SA 4.0 license and immutable source revision.
