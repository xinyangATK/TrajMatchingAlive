# Model and checkpoint evaluation

[Project home](../README.md) · [Training launchers](../verl/examples/coxopd/README.md) · [Algorithm and pipeline](../docs/PIPELINE.md)

The unified evaluator runs **student generation → benchmark scoring → output validation**. It accepts Hugging Face models and FSDP actor checkpoints, and can distribute independent checkpoints across GPU groups.

Run commands from the repository root after [installing the runtime](../README.md#quick-start). Evaluation operates on one node per invocation.

## Entry points

| Entry point | Purpose |
| :--- | :--- |
| `scripts/evaluate.sh` / `evaluation.run_eval` | Evaluate one model or checkpoint |
| `scripts/evaluate_checkpoints.sh` / `evaluation.sweep_eval` | Select saved steps and evaluate them concurrently |
| `math_eval/run_eval_math.sh` | Math-only wrapper around the unified evaluator |
| `code_eval/scripts/run_evalplus.sh` | EvalPlus wrapper with positional model/sampling arguments |
| `code_eval/scripts/run_lcb_gen.sh` | LiveCodeBench wrapper |

Both root wrappers expose their full command-line interfaces through `--help`.

## Select the model

### Hugging Face model

`--model` accepts a local model directory or repository ID. `--revision` selects a remote model revision; local directories are used directly.

```bash
bash scripts/evaluate.sh \
  --model /path/to/huggingface-model \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/model
```

### Training checkpoint

```bash
bash scripts/evaluate.sh \
  --checkpoint-root checkpoints/single_math \
  --gpus 0 --math-tp 1 --code-tp 1 \
  --out eval_outputs/single_math
```

Omitting `--step` reads `latest_checkpointed_iteration.txt`. Supply `--step N` to select an existing `global_step_N`. The selected actor requires `fsdp_config.json`, every declared nonempty model shard, and Hugging Face configuration/tokenizer metadata.

Merging copies the required files into scratch space, validates the exported weights, and caches the result under `--out`. `--work-dir` chooses the scratch directory. Evaluation does not modify the source training checkpoint.

## Benchmarks and generation

| Family | Suite identifiers | Scoring |
| :--- | :--- | :--- |
| Math | `aime24`, `aime25`, `aime26`, `hmmt25_feb`, `hmmt25_nov` | Final boxed-answer extraction and math-verify |
| EvalPlus | `humaneval`, `mbpp` | Base and extended test suites |
| LiveCodeBench | `lcb` | Generated-program execution against the selected release |

`--suites` takes a comma-separated list. Its default includes all five math suites and both EvalPlus suites. Math and EvalPlus data are versioned in the repository; see the [AIME 2026 data notice](../data/aime26/README.md) for provenance and licensing.

### LiveCodeBench

```bash
bash scripts/evaluate.sh \
  --model /path/to/huggingface-model \
  --suites lcb --lcb-version v6 --download-lcb \
  --gpus 0 --code-tp 1 \
  --out eval_outputs/lcb
```

`--lcb-data` selects the dataset directory. `--download-lcb` fetches missing files for the chosen release. `v6` selects `test6.jsonl`; `release_v6` includes releases 1–6. The adapter uses the Qwen3NonThinking prompt style with the evaluated model's tokenizer. Adapt the prompt handling before evaluating another model family.

### Sampling controls

The following are **current command-line defaults**, defined by [`build_parser`](run_eval.py). The math and code wrappers can supply their own overrides.

| Argument | Default | Function |
| :--- | :--- | :--- |
| `--math-n`, `--code-n` | `32`, `4` | Responses generated per problem |
| `--max-tokens` | `16384` | Maximum generated tokens per response |
| `--temperature`, `--top-p` | `1.0`, `1.0` | Sampling distribution |
| `--math-seed`, `--code-seed` | `42`, `0` | Generation seeds |
| `--math-batch-size` | `8` | Math problems per durable generation batch |
| `--gpu-memory-utilization` | `0.9` | vLLM memory fraction |
| `--limit` | `0` | Problem cap per suite; zero selects all problems |

The unified evaluation path uses non-thinking chat templates. Greedy decoding (`--temperature 0`) requires the sample count for every enabled family to be one. `--limit` marks summaries as `smoke_test=true`.

Math reports sample accuracy, pass@n, average response length, truncation rate, and scoring errors. EvalPlus reports base/plus pass@k metrics; LiveCodeBench reports its pass@k metrics. Scoring exceptions for individual math responses are recorded alongside those samples.

## GPU allocation

`--gpus` accepts GPU IDs or UUIDs. If omitted, the evaluator reads `CUDA_VISIBLE_DEVICES`, then queries `nvidia-smi`.

| Invocation | Default math TP | Default code TP | Scheduling |
| :--- | :--- | :--- | :--- |
| `evaluate.sh` | `2` | `1` | Math suites run across TP groups; code suites run sequentially on the first code group |
| `evaluate_checkpoints.sh` | `1` | `1` | Independent checkpoints run on disjoint groups; `--gpus-per-step` defaults to `1` |

For each enabled family, TP must divide the available GPU count. In a sweep it must divide **GPUs per step**. The one-GPU examples above set TP explicitly; memory capacity still depends on the model, context length, and batch size.

## Checkpoint sweeps

```bash
bash scripts/evaluate_checkpoints.sh \
  --checkpoint-root checkpoints/multi_teacher \
  --steps all --gpus 0,1 --gpus-per-step 1 \
  --math-tp 1 --code-tp 1 \
  --out eval_outputs/multi_teacher
```

| `--steps` form | Selection |
| :--- | :--- |
| `all` | Every discovered step with all declared nonempty actor shards |
| `last:N` | The last N discovered steps; the default is `last:8` |
| `N1,N2` | Explicit saved steps |
| `start:end:interval` | Inclusive range with a positive interval |

Discovery snapshots the available checkpoint directories. Full metadata and weight validation happens when each step is prepared. A sweep evaluates the selected snapshot and does not wait for future training steps.

Merges are serialized to control host memory use. Independent GPU groups evaluate different steps concurrently, with separate output directories and EvalPlus caches. Failures are recorded per step while other steps continue; any failed step causes the sweep to exit unsuccessfully.

The training launchers retain three actor checkpoints by default. Set retention during training to keep the steps needed by a later sweep; see [checkpoints and resume](../verl/examples/coxopd/README.md#checkpoints-and-resume).

## Outputs and resume

A single evaluation writes:

```text
<out>/
├── models/                   Cached Hugging Face exports for checkpoint inputs
└── eval_<hash>/
    ├── manifest.json         Model, data, code, packages, and sampling identity
    ├── summary.json          Status and aggregate benchmark metrics
    ├── math/                 Math samples and per-suite summaries
    ├── code/                 EvalPlus samples and scores
    ├── lcb/                  LiveCodeBench outputs when requested
    └── logs/                 Generation, scoring, and evaluator logs
```

Sweeps add `sweep_<hash>/summary.json` and `summary.csv`; per-step evaluations live under `global_step_<N>/`. Benchmark directories appear only for requested suites.

Manifests fingerprint model weights, dataset contents, sampling parameters, TP, evaluator code, and key package versions. Matching inputs allow valid generation progress to be reused. EvalPlus scoring runs again against the saved samples. Changing the fingerprinted inputs selects a separate result directory.

A run is complete only after its expected problem IDs, sample counts, generations, and scores pass validation. Partial weights or incomplete results are rejected. Interruptions stop evaluator processes and preserve written progress.

Code scoring executes generated programs. Use an isolated evaluation environment without unrelated credentials or writable data.
