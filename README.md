<div align="center">

# Trajectory Matching While Alive

**A survival view of on-policy trajectory distillation**

Give teacher matching a latent lifetime. Let survival shape training credit.

[Method](#method) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Citation](#citation)

</div>

---

## Overview

On-policy distillation queries a teacher along the student's own rollouts, aligning supervision with the contexts the student visits during generation. The teacher can score every prefix, but its ability to complete the task from those prefixes can change as the trajectory unfolds.

**A rollout can outlive its matching lifetime.** We model teacher matching as a process with a latent lifetime and marginalize that lifetime into smooth token weights. The student still generates the full response; survival determines how much distillation credit each token receives.

This repository implements **Cox-OPD**, which combines a depth-dependent survival prior with observed student–teacher deviation. It supports single-teacher and per-row multi-teacher training, student export and inference, and math/code evaluation on the bundled [verl](verl/) stack.

## Method

### From a latent lifetime to token credit

Let $\tau$ be the last token within the matching lifetime on a realized rollout $y$ of length $L$. Token $t$ is included with probability $w_t = \Pr(\tau \ge t \mid y)$. For any token contributions $a_t$:

$$
\mathbb{E}_{\tau}\!\left[\sum_{t=1}^{\tau} a_t \;\middle|\; y\right]
= \sum_{t=1}^{L} w_t a_t.
$$

The weighted objective follows directly from marginalizing the lifetime. Computing it requires no lifetime samples or hard truncation of the rollout.

### Cox-OPD: depth, deviation, and survival

For standard distillation, the rollout student $\pi_0$ and frozen teacher $\pi_T$ provide a sampled-token log ratio and a bounded deviation signal:

$$
\begin{aligned}
\ell_t &= \log\pi_0(y_t\mid x,y_{<t}) - \log\pi_T(y_t\mid x,y_{<t}), \\
\delta_t &= 1 - \exp\!\bigl(-\max(\ell_t,0)\bigr).
\end{aligned}
$$

The deviation measures the fraction of the student's probability at the sampled token that the teacher does not cover. A depth prior $S_0(t)=1-(t/L)^p$ supplies baseline risk, and the Cox multiplier $e^{\beta\delta_t}$ increases risk with local deviation. Earlier risk accumulates into the current token's survival:

$$
\begin{aligned}
w_t &= \exp\!\left[-\sum_{k<t}\lambda_0(k)\,e^{\beta\delta_k}\right], \\
\widehat A_t &= -\operatorname{sg}(w_t)\,\ell_t.
\end{aligned}
$$

Here $\lambda_0(k)$ is the increment in baseline cumulative hazard, and $\operatorname{sg}$ holds the weight fixed during the policy update. The [algorithm reference](docs/PIPELINE.md#survival-weighted-advantage) gives the complete construction, masking rules, and base-model correction.

| Property | Practical meaning |
| :--- | :--- |
| Prefix-dependent credit | At a fixed realized length, token $t$'s weight uses deviations at positions before $t$; its own deviation first affects token $t+1$ |
| No extra teacher continuations | Weights use existing token scores and response lengths; they require neither recoverability probes nor outcome labels |
| Separate matching and generation | Survival changes training credit; inference and benchmark evaluation use the student alone |

**Parameter interpretation.** $\beta$ controls sensitivity to deviation; $p$ shapes the depth prior, with larger values shifting baseline risk toward later tokens. Setting $\beta=0$ retains the depth prior, $w_t=S_0(t-1)$. To use uniform distillation credit, set `COXOPD_ENABLED=false`.

## Quick start

Run commands below from the repository root. Training and model inference require a Linux machine with NVIDIA GPUs.

### 1. Install the runtime

The installer targets **Linux x86-64, Python 3.10, and CUDA 12.4**. Its core pins are PyTorch 2.6.0, vLLM 0.8.5.post1, and Transformers 4.51.1; FlashAttention is installed from a Python 3.10 Linux wheel.

```bash
git clone https://github.com/xinyangATK/TrajMatchingAlive.git
cd TrajMatchingAlive

python3.10 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

The installer adds the bundled `verl` as an editable package with `--no-deps`. Dependency definitions live in [the runtime installer](verl/scripts/install_vllm_sglang_mcore.sh) and [evaluation requirements](evaluation/requirements.txt).

<details>
<summary><strong>Container installation</strong></summary>

The [Dockerfile](Dockerfile) packages the same runtime and repository:

```bash
docker build --platform linux/amd64 -t traj-matching-alive .
docker run --gpus all --ipc=host -it traj-matching-alive bash
```

Mount persistent storage for downloaded models, training data, checkpoints, and evaluation outputs when running in a disposable container.

</details>

### 2. Prepare training data

```bash
python3 scripts/prepare_data.py --domain all
```

This downloads the prepared [G-OPD training data](https://huggingface.co/datasets/Keven16/G-OPD-Training-Data) into `data/training/G-OPD-Training-Data/`, checks multi-teacher routing tags, and records source revisions and file hashes. Use `--domain math`, `code`, or `multi` to select one training path.

To use another storage location, set `DATA_ROOT` before both preparation and training:

```bash
export DATA_ROOT=/path/to/training-data
python3 scripts/prepare_data.py --domain all
```

`DATA_ROOT` is the **parent** of `G-OPD-Training-Data/`. Dataset revisions can be selected with `--revision`; custom input files are described in the [launcher guide](verl/examples/coxopd/README.md#data-contract).

### 3. Train a student

```bash
DOMAIN=math EXP_NAME=single_math bash scripts/train_single_teacher.sh
```

The launchers configure rollout tensor parallelism to **4**. Allocate at least four GPUs in a compatible layout, or override the parallelism for your allocation. Memory needs also depend on model sizes, response length, batch sizes, and frozen teacher/base models; see [resource configuration](verl/examples/coxopd/README.md#resource-configuration).

By default, the example above writes checkpoints under `checkpoints/single_math/`. The trainer resumes from that directory when a checkpoint is available.

## Training

Choose a training path:

```bash
# Single math teacher
DOMAIN=math EXP_NAME=single_math bash scripts/train_single_teacher.sh

# Single code teacher
DOMAIN=code EXP_NAME=single_code bash scripts/train_single_teacher.sh

# Per-row math/code teacher routing
EXP_NAME=multi_teacher bash scripts/train_multi_teacher.sh
```

| Control | Purpose |
| :--- | :--- |
| `STUDENT_MODEL`, `TEACHER_MODEL` | Select the student and single teacher |
| `MATH_TEACHER_MODEL`, `CODE_TEACHER_MODEL`, `BASE_MODEL` | Select the multi-teacher models and frozen base |
| `COXOPD_ENABLED`, `COXOPD_BETA`, `COXOPD_P` | Enable survival weighting, set deviation sensitivity, and shape the depth prior |
| `TRAIN_FILE`, `VAL_FILES` | Override prepared training and validation files |
| `EXP_NAME`, `CKPT_DIR` | Name the run and choose checkpoint storage |

Append Hydra overrides to either training command to change trainer, actor, data, or rollout fields. The [launcher guide](verl/examples/coxopd/README.md) documents parameter precedence, data routing, resource controls, checkpoint retention, and multi-node execution.

## Inference

### Export a checkpoint

FSDP checkpoints contain distributed actor shards. Merge a saved step into a Hugging Face model before standalone generation:

```bash
export CKPT_ROOT="$PWD/checkpoints/single_math"
export STEP=$(cat "$CKPT_ROOT/latest_checkpointed_iteration.txt")
export MODEL_PATH="$PWD/exports/single_math_step_${STEP}"

python3 -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$CKPT_ROOT/global_step_${STEP}/actor" \
  --target_dir "$MODEL_PATH"
```

The export includes model weights, configuration, and tokenizer metadata. Select a different saved checkpoint by setting `STEP` explicitly. Keep training checkpoints for optimizer and training-state recovery; the exported directory is the inference artifact.

### Generate with the student

After setting `MODEL_PATH` to the export above, this minimal example generates a response with the same non-thinking chat-template convention used by the launchers:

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

This example requires the exported model and its generation cache to fit on one GPU. Adjust visible GPUs and `tensor_parallel_size` together for larger models. For another model family, adapt its chat template and generation conventions.

## Evaluation

The unified evaluator generates responses, scores each requested benchmark, and verifies output completeness. It accepts either a Hugging Face model or a training checkpoint directory.

**Evaluate a model:**

```bash
bash scripts/evaluate.sh \
  --model "$MODEL_PATH" \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

**Merge and evaluate the latest tracked checkpoint:**

```bash
bash scripts/evaluate.sh \
  --checkpoint-root checkpoints/single_math \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

Add `--step` to select a saved step. For several saved steps, use `scripts/evaluate_checkpoints.sh`; the [evaluation guide](evaluation/README.md) covers selectors, GPU grouping, sampling controls, and resume behavior.

| Benchmark family | `--suites` identifiers |
| :--- | :--- |
| Math | `aime24`, `aime25`, `aime26`, `hmmt25_feb`, `hmmt25_nov` |
| EvalPlus | `humaneval`, `mbpp` |
| LiveCodeBench | `lcb` — add `--download-lcb` if the selected release is missing |

The default suite list includes math and EvalPlus. LiveCodeBench is opt-in. Its current adapter uses the Qwen3NonThinking prompt style. Code scoring executes generated programs and should run in an isolated environment.

Results are written under `eval_<hash>/` with a manifest, aggregate summary, per-problem outputs, and logs. Checkpoint sweeps additionally produce JSON and CSV summaries.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [Training launchers](verl/examples/coxopd/README.md) | Launch modes, data contract, parameters, resources, resume, and distributed execution |
| [Algorithm and pipeline](docs/PIPELINE.md) | Matching lifetime, Cox survival weights, tensor flow, teacher routing, and source map |
| [Evaluation](evaluation/README.md) | Model/checkpoint inputs, benchmark generation and scoring, sweeps, outputs, and caching |

<details>
<summary><strong>Repository map</strong></summary>

```text
TrajMatchingAlive/
├── scripts/                  Public installation, data, training, and evaluation entry points
├── verl/
│   ├── examples/coxopd/       Single-teacher and multi-teacher launchers
│   └── verl/                 Training framework, actor, and survival-weight implementation
├── evaluation/               Unified evaluation and checkpoint sweeps
├── math_eval/                Mathematical response generation and scoring
├── code_eval/                EvalPlus, LiveCodeBench, and code benchmark inputs
├── data/                     Versioned math benchmark inputs
└── docs/                     Algorithm and pipeline reference
```

</details>

## Citation

If you use this work, please cite:

```bibtex
@misc{liu2026matchingwhilealive,
  title  = {Matching While Alive: A Survival View of
            On-Policy Trajectory Distillation},
  author = {Liu, Xinyang and Wen, Tiansheng and Yang, Zhengyuan
            and Wang, Zhendong and Wang, Lijuan and Li, Pan
            and Zhou, Mingyuan},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgments and licenses

Built on [G-OPD](https://github.com/RUCBM/G-OPD) and [verl](https://github.com/volcengine/verl), with code evaluation from [EvalPlus](https://github.com/evalplus/evalplus) and [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench).

The root [MIT license](LICENSE) and bundled projects' licenses are preserved. See [third-party notices](THIRD_PARTY.md) for component licenses. Model and dataset terms apply separately, including the [AIME 2026 data notice](data/aime26/README.md).
