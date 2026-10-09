# Trajectory Matching While Alive

Code for **Matching While Alive: A Survival View of On-Policy Trajectory Distillation**.
Built on [G-OPD](https://github.com/RUCBM/G-OPD) and
[verl](https://github.com/volcengine/verl).

The implementation applies a detached, causal survival weight to the token-level
on-policy distillation advantage. It supports single-teacher and multi-teacher
training, reference-context distillation, and model/checkpoint evaluation.
See [the algorithm and training flow](docs/PIPELINE.md) for the weighting rule,
teacher routing, and configuration interfaces.

## Installation

Use Linux x86-64 with NVIDIA GPUs, Python **3.10**, and a CUDA **12.4** compatible
environment. Create and activate a dedicated environment first:

```bash
git clone https://github.com/xinyangATK/TrajMatchingAlive.git
cd TrajMatchingAlive
python3.10 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

The installer sets up the training and evaluation dependencies, then installs
the bundled verl with `--no-deps` to preserve dependency compatibility.
The root `Dockerfile` provides the same installation:

```bash
docker build --platform linux/amd64 -t traj-matching-alive .
```

## Training data

Download the prepared data from
[Keven16/G-OPD-Training-Data](https://huggingface.co/datasets/Keven16/G-OPD-Training-Data):

```bash
python3 scripts/prepare_data.py --domain all
```

`scripts/prepare_data.py` downloads files, validates multi-teacher routing tags,
and records dataset revisions and file hashes. `--domain` selects the data
domain, `--revision` selects a dataset revision, and `--data-root` selects the
destination. Use the same `DATA_ROOT` when preparing data and launching training.

## Training

| Entry point | Function |
| --- | --- |
| `scripts/train_single_teacher.sh` | Train with one teacher; `DOMAIN` selects math or code inputs |
| `scripts/train_multi_teacher.sh` | Route each training row to its math or code teacher |

Both wrappers run from the repository root and forward Hydra overrides to the
training launcher. Model, data, output, and distributed-launch interfaces are
described in [the training flow](docs/PIPELINE.md).

## Evaluation

`scripts/evaluate.sh` evaluates a Hugging Face model or an FSDP checkpoint.
`scripts/evaluate_checkpoints.sh` discovers complete checkpoints and evaluates
them across GPU groups. Both expose their arguments through `--help`.

Outputs include per-problem responses, manifests, logs, and JSON/CSV summaries.
See [evaluation interfaces](evaluation/README.md) for benchmark selection,
checkpoint merging, caching, and completion checks. Code benchmarks execute
generated programs and require an isolated evaluation environment.

## Repository layout

```text
scripts/        Installation, data preparation, and launch commands
verl/           Bundled training framework and distillation implementation
evaluation/     Unified model/checkpoint evaluation and sweep orchestration
math_eval/      Math generation and scoring
code_eval/      Bundled EvalPlus/LiveCodeBench and benchmark data
data/           Small, versioned math evaluation datasets
docs/           Algorithm and training-flow documentation
```

## Acknowledgments and licenses

We thank [G-OPD](https://github.com/RUCBM/G-OPD),
[verl](https://github.com/volcengine/verl),
[EvalPlus](https://github.com/evalplus/evalplus), and
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench).
The inherited [MIT license](LICENSE) is preserved. Bundled projects retain their
own licenses; see [third-party notices](THIRD_PARTY.md). Datasets have their own
terms, including the [AIME 2026 notice](data/aime26/README.md).
