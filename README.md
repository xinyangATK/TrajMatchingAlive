# Trajectory Matching While Alive

Code for **Matching While Alive: A Survival View of On-Policy Trajectory Distillation**.
Built on [G-OPD](https://github.com/RUCBM/G-OPD) and
[verl](https://github.com/volcengine/verl).

The implementation applies a detached, causal survival weight to the token-level
on-policy distillation advantage. It supports single-teacher math/code training,
multi-teacher training, and checkpoint evaluation. The existing `COXOPD_*` names
are retained as configuration keys.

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

The installer retains the original runtime pins: PyTorch 2.6.0, vLLM 0.8.5.post1,
Transformers 4.51.1, and FlashAttention 2.7.4.post1. It installs the bundled verl
with `--no-deps` to preserve this stack. Some auxiliary packages are not pinned;
this is not a complete environment lockfile. The root `Dockerfile` offers the
same installation in a CUDA 12.4 image:

```bash
docker build --platform linux/amd64 -t traj-matching-alive .
```

## Training data

Download the prepared data from
[Keven16/G-OPD-Training-Data](https://huggingface.co/datasets/Keven16/G-OPD-Training-Data):

```bash
python3 scripts/prepare_data.py --domain all
```

The default directory is `data/training/G-OPD-Training-Data/`. Set `DATA_ROOT`
consistently for preparation and training to use another parent directory.
Use `--domain math`, `code`, or `multi` to download only the required files;
`--revision <HF-commit>` selects an immutable dataset revision. The script records
the resolved revision and file hashes and checks multi-teacher routing tags.
It does not regenerate or rebalance the upstream training mixture.

## Training

Default rollout tensor parallelism is **4**: use at least four GPUs and a GPU
count divisible by four, with enough memory for the models, 16K-token responses,
and batch size. These commands retain the original training settings:

```bash
# Single teacher: math or code
DOMAIN=math EXP_NAME=alive_math bash scripts/train_single_teacher.sh
DOMAIN=code EXP_NAME=alive_code bash scripts/train_single_teacher.sh

# Multi teacher: the prepared math/code mixture
EXP_NAME=alive_multi bash scripts/train_multi_teacher.sh

# OPD reference without the survival weight
COXOPD_ENABLED=false EXP_NAME=opd_math bash scripts/train_single_teacher.sh
```

| Setting | Default |
| --- | --- |
| Student | `Qwen/Qwen3-4B` |
| Single math teacher | `Qwen/Qwen3-4B-Instruct-2507` |
| Single code / multi code teacher | `Keven16/Qwen3-4B-Non-Thinking-RL-Code-Step1200` |
| Multi math teacher | `Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step1200` |
| Survival weight | `COXOPD_ENABLED=true`, `COXOPD_BETA=3.0`, `COXOPD_P=2.0` |
| Multi-teacher coefficient | `LAMBDA_VALS=1.0` |

Override models with `STUDENT_MODEL`, `TEACHER_MODEL` (single), or
`MATH_TEACHER_MODEL` / `CODE_TEACHER_MODEL` (multi). Supply local model snapshots
to pin weights. Additional Hydra overrides can be appended to training commands.

Checkpoints default to `checkpoints/<EXP_NAME>/`; override with `CKPT_DIR`.
Training resumes automatically from that directory and retains the latest three
actor checkpoints. Use a new `EXP_NAME` for each independent run; increase
`trainer.max_actor_ckpt_to_keep` for longer checkpoint sweeps. W&B defaults to
offline logging; authenticate locally and set `WANDB_MODE=online` to upload logs.
Never put access tokens in tracked files.

See [training details](docs/PIPELINE.md) for routing, run lengths, and multi-node
launch requirements.

## Evaluation

Evaluate an HF model or merge and evaluate an FSDP checkpoint:

```bash
bash scripts/evaluate.sh --model Qwen/Qwen3-4B \
  --gpus 0,1 --out eval_outputs/base

bash scripts/evaluate.sh --checkpoint-root checkpoints/alive_math --step 20 \
  --gpus 0,1 --out eval_outputs/alive_math

# All complete checkpoints currently available, one GPU per step
bash scripts/evaluate_checkpoints.sh --checkpoint-root checkpoints/alive_multi \
  --steps all --gpus 0,1,2,3 --out eval_outputs/alive_multi
```

Default suites: AIME 2024/2025/2026, HMMT 2025 February/November, HumanEval+, MBPP+.
Math uses 32 samples per problem; code uses 4. To include LiveCodeBench, append
`--suites aime24,aime25,aime26,hmmt25_feb,hmmt25_nov,humaneval,mbpp,lcb --download-lcb`.
LCB `v6` means `test6.jsonl` only; `release_v6` includes releases 1–6.
For a single GPU, pass `--gpus 0 --math-tp 1`.

Outputs include per-problem responses, protocol manifests, logs, and JSON/CSV
summaries. See [evaluation details](evaluation/README.md) for checkpoint sweeps,
settings, caching, and completion checks. Code benchmarks execute generated
programs; run them in an isolated evaluation environment.

## Repository layout

```text
scripts/        Installation, data preparation, and public launch commands
verl/           Bundled training framework and distillation implementation
evaluation/     Unified model/checkpoint evaluation and sweep orchestration
math_eval/      Math generation and scoring
code_eval/      Bundled EvalPlus/LiveCodeBench and benchmark data
data/           Small, versioned math evaluation datasets
docs/           Training configuration notes
```

## Reproducibility

Training objectives, routing, sampling settings, and the evaluation core are
retained from the development code. This release preparation received static
review only; no installation, training, evaluation, or tests were run. Numerical
reproduction requires matching model/data revisions, dependencies, GPU/TP layout,
seeds, hyperparameters, and checkpoint selection. The examples are launch defaults,
not a complete record of every paper experiment. Training model IDs and some
dependencies remain unpinned.

## Acknowledgments and licenses

We thank [G-OPD](https://github.com/RUCBM/G-OPD),
[verl](https://github.com/volcengine/verl),
[EvalPlus](https://github.com/evalplus/evalplus), and
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench).
The inherited [MIT license](LICENSE) is preserved. Bundled projects retain their
own licenses; see [third-party notices](THIRD_PARTY.md). Datasets have their own
terms, including the [AIME 2026 notice](data/aime26/README.md).
