<div align="center">

# Trajectory Matching While Alive

Cox-OPD training, student inference, and math/code evaluation with verl.

[Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Documentation](#documentation)

</div>

## Quick start

Run all commands from the repository root on **Linux x86-64 with NVIDIA GPUs, Python 3.10, and CUDA 12.4**. The installer pins PyTorch 2.6.0, vLLM 0.8.5.post1, and Transformers 4.51.1.

### 1. Install

```bash
git clone https://github.com/xinyangATK/TrajMatchingAlive.git
cd TrajMatchingAlive

python3.10 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

A [Dockerfile](Dockerfile) is also provided for the same runtime.

### 2. Prepare data

```bash
python3 scripts/prepare_data.py --domain all
```

This downloads and validates the prepared [G-OPD training data](https://huggingface.co/datasets/Keven16/G-OPD-Training-Data) under `data/training/G-OPD-Training-Data/`. Use `--domain math`, `code`, or `multi` to prepare one mode, and `--revision` to pin a dataset revision.

For another storage location, export `DATA_ROOT=/path/to/training-data` before both preparation and training. It must name the **parent** of `G-OPD-Training-Data/`.

## Training

Choose one launch mode:

```bash
# Single math teacher
DOMAIN=math EXP_NAME=single_math bash scripts/train_single_teacher.sh

# Single code teacher
DOMAIN=code EXP_NAME=single_code bash scripts/train_single_teacher.sh

# Math/code teachers selected per data row
EXP_NAME=multi_teacher bash scripts/train_multi_teacher.sh
```

The launchers sample student responses, score them with frozen teachers, apply survival weighting, and update the student.

- **Models:** set `STUDENT_MODEL` and `TEACHER_MODEL` for a single teacher; use `MATH_TEACHER_MODEL`, `CODE_TEACHER_MODEL`, and optional `BASE_MODEL` for multiple teachers. Values may be Hugging Face IDs or local directories.
- **GPUs:** rollout tensor parallelism defaults to **4**. Use a compatible allocation or override it. Set `N_GPUS` explicitly when restricting visible GPUs; model and batch memory must also fit.
- **Checkpoints:** saved under `checkpoints/<EXP_NAME>/` unless `CKPT_DIR` is set. Reusing the directory resumes available training state. By default, the latest three checkpoints are retained.

See the [training guide](verl/examples/coxopd/README.md) for custom data, weighting controls, GPU overrides, resume options, and multi-node launch commands.

## Inference

### 1. Export the student

Merge the latest FSDP actor checkpoint into a Hugging Face model:

```bash
export CKPT_ROOT="$PWD/checkpoints/single_math"
export STEP=$(cat "$CKPT_ROOT/latest_checkpointed_iteration.txt")
export MODEL_PATH="$PWD/exports/single_math_step_${STEP}"

python3 -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$CKPT_ROOT/global_step_${STEP}/actor" \
  --target_dir "$MODEL_PATH"
```

Set `STEP` explicitly to select another saved step. The export contains model weights, configuration, and tokenizer files; keep the original checkpoint for training resume.

### 2. Generate a response

Inference uses the exported student alone. This example follows the launchers' non-thinking chat-template convention:

```bash
CUDA_VISIBLE_DEVICES=0 python3 - <<'PY'
import os
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

model_path = os.environ["MODEL_PATH"]
tokenizer = AutoTokenizer.from_pretrained(model_path)
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain why the sum of two even integers is even."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
llm = LLM(model=model_path, tensor_parallel_size=1)
outputs = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=512))
print(outputs[0].outputs[0].text)
PY
```

The model and generation cache must fit on one GPU. For larger models, adjust visible GPUs and `tensor_parallel_size` together. Adapt the chat template when using another model family.

## Evaluation

Evaluate the latest saved checkpoint; the evaluator merges it automatically, generates responses, scores them, and checks output completeness:

```bash
bash scripts/evaluate.sh \
  --checkpoint-root checkpoints/single_math \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

- Add `--step N` for a specific saved step, or replace `--checkpoint-root checkpoints/single_math` with `--model "$MODEL_PATH"` to evaluate an exported model.
- Math and EvalPlus run by default. Select benchmarks with `--suites`; LiveCodeBench is opt-in via `--suites lcb`, with `--download-lcb` to fetch missing data.
- Results live under `eval_outputs/single_math/eval_<hash>/`, including `summary.json`, per-problem outputs, and logs. Use `scripts/evaluate_checkpoints.sh` to evaluate multiple saved steps.

The example uses one GPU; ensure the model and evaluation batches fit. Code scoring executes generated programs, so run it in an isolated environment. See the [evaluation guide](evaluation/README.md) for benchmark identifiers, sampling, GPU allocation, and resume behavior.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [Training launchers](verl/examples/coxopd/README.md) | Models, data, parameters, resources, checkpoints, and multi-node execution |
| [Evaluation](evaluation/README.md) | Benchmarks, sampling, checkpoint sweeps, outputs, and caching |
| [Implementation reference](docs/PIPELINE.md) | Actor update, teacher routing, and source map |

## Licenses

Built on G-OPD and verl, with EvalPlus and LiveCodeBench for code evaluation. See the root [MIT license](LICENSE), [third-party notices](THIRD_PARTY.md), and [AIME 2026 data notice](data/aime26/README.md). Model and dataset terms apply separately.
