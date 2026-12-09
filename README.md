<p align="center">
  <img src="docs/assets/readme-header.svg" alt="Trajectory Matching While Alive. A survival view of on-policy trajectory distillation. Xinyang Liu (1,3), Tiansheng Wen (2), Zhengyuan Yang (3), Zhendong Wang (3), Lijuan Wang (3), Pan Li (2), Mingyuan Zhou (1,3). 1 University of Texas at Austin; 2 Georgia Institute of Technology; 3 Microsoft." width="1000">
</p>

<p align="center">
  <strong>
    <a href="https://xinyangatk.github.io/blog/trajectory-matching-while-alive/">Project page</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
    <a href="#training">Training</a> &nbsp;·&nbsp;
    <a href="#evaluation">Evaluation</a>
  </strong>
</p>

## Generate the trajectory. Match while alive.

The student keeps generating. Teacher matching has a **latent lifetime**, whose survival probability determines each token’s training credit. **Cox-OPD** makes this practical with prefix depth and cached student–teacher log probabilities, without additional teacher continuations.

<p align="center">
  <a href="https://xinyangatk.github.io/blog/trajectory-matching-while-alive/">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/matching-demo.png">
      <img src="docs/assets/matching-demo.gif" alt="Conceptual animation. Student tokens continue beyond a possible latent break. A smooth survival curve assigns decreasing training credit along the trajectory." width="1000">
    </picture>
  </a>
</p>

<p align="center"><sub>Conceptual illustration · The break is latent, not an observed event · No lifetime sampling is required</sub></p>

### From local deviation to training credit

1. **Generate and score** student trajectories with the frozen rollout student and teacher.
2. **Model the hazard** using a depth prior scaled by local student–teacher deviation.
3. **Accumulate past risk** into survival weights, then apply them to the token advantages.

$$
\lambda_t=\lambda_0(t)e^{\beta\delta_t},
\qquad w_t=\exp\!\left(-\sum_{k<t}\lambda_k\right),
\qquad \widehat A_t=-\operatorname{sg}[w_t]\,\ell_t.
$$

Here $\ell_t=\log\pi_0(y_t\mid s_t)-\log\pi_T(y_t\mid s_t)$ and $\delta_t=(1-e^{-\ell_t})^+$. The weight uses **only earlier tokens** and is held fixed during the policy update. See the [method walkthrough](https://xinyangatk.github.io/blog/trajectory-matching-while-alive/#cox) for the lifetime prior and hazard construction.

## Selected results

**Qwen3 students · Qwen3-30B-A3B-Instruct-2507 teacher**

| Student | OPD | IW-OPD | **Cox-OPD** | **Gain over OPD** |
| :--- | :---: | :---: | :---: | :---: |
| **4B** | 57.26 | 57.84 | **59.08** | **+1.82** |
| **1.7B** | 39.14 | 38.71 | **40.57** | **+1.43** |
| **0.6B** | 22.04 | 21.94 | **22.79** | **+0.75** |

Six-benchmark averages (%) from the paper, covering AIME24/25/26, HMMT25, HumanEval+, and MBPP+. Math uses mean@32 and code uses pass@1 from four samples. Gains are in percentage points. [Full benchmark results →](https://xinyangatk.github.io/blog/trajectory-matching-while-alive/#evidence)

With a Qwen3-4B student and Qwen3-4B RL-Math/RL-Code teachers, Cox-OPD also improves OPD’s math average from 57.54 to **58.65** and code average from 62.87 to **63.51**. The multi-teacher code average additionally includes LiveCodeBench.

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

## Evaluation

Evaluate the latest saved checkpoint; the evaluator merges it automatically, generates responses, scores them, and checks output completeness:

```bash
bash scripts/evaluate.sh \
  --checkpoint-root checkpoints/single_math \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

- Add `--step N` for a specific saved step, or replace `--checkpoint-root checkpoints/single_math` with `--model /path/to/huggingface-model` to evaluate an exported model.
- Math and EvalPlus run by default. Select benchmarks with `--suites`; LiveCodeBench is opt-in via `--suites lcb`, with `--download-lcb` to fetch missing data.
- Results live under `eval_outputs/single_math/eval_<hash>/`, including `summary.json`, per-problem outputs, and logs. Use `scripts/evaluate_checkpoints.sh` to evaluate multiple saved steps.

The example uses one GPU; ensure the model and evaluation batches fit. Code scoring executes generated programs, so run it in an isolated environment. See the [evaluation guide](evaluation/README.md) for benchmark identifiers, sampling, GPU allocation, and resume behavior.

---

Built on G-OPD and verl, with EvalPlus and LiveCodeBench for code evaluation. [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md) · [AIME 2026 data notice](data/aime26/README.md). Model and dataset terms apply separately.
