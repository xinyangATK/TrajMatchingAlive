# Model and checkpoint evaluation

## Entry points

| Entry point | Function |
| --- | --- |
| `scripts/evaluate.sh` / `evaluation.run_eval` | Evaluate a Hugging Face model or merge and evaluate an FSDP actor checkpoint |
| `scripts/evaluate_checkpoints.sh` / `evaluation.sweep_eval` | Discover complete checkpoints and evaluate them across GPU groups |
| `math_eval/` | Generate mathematical solutions, extract boxed answers, and score them with math-verify |
| `code_eval/scripts/` | Run EvalPlus and LiveCodeBench generation and scoring |

Run the root wrappers with `--help` for their command-line interfaces. Evaluation
uses the student model and supports one node per invocation.

## Inputs and execution

`--model` accepts a Hugging Face directory or repository ID; `--revision` selects
a model revision. `--checkpoint-root` selects a training checkpoint directory,
and `--step` selects a step. If omitted, the checkpoint tracker supplies the step.

FSDP merging requires `actor/fsdp_config.json`, every declared nonempty model
shard, and Hugging Face tokenizer/config metadata. Merging copies the required
files to scratch and validates the merged weights before caching them.

`--suites` selects math, EvalPlus, or LiveCodeBench benchmarks. Math datasets and
EvalPlus inputs are versioned in the repository; [AIME26 provenance and licensing](../data/aime26/README.md)
are documented separately. LiveCodeBench uses `--lcb-data` and `--lcb-version`;
`--download-lcb` fetches missing files. Individual version selectors load one
release, while `release_vN` loads releases through N. Its prompt adapter uses
Qwen3NonThinking and the evaluated model's tokenizer.

`--gpus` selects the GPU pool. `--math-tp` and `--code-tp` define tensor-parallel
groups and must divide the selected GPU count for each enabled suite. Math
suites are distributed across groups; code suites run sequentially.

Sample counts, token limits, sampling parameters, and seeds are exposed as
command-line arguments. Math results include sample accuracy, pass@n, response
length, truncation, and scoring errors. Code results include benchmark pass
rates. Individual math scoring exceptions are recorded with the affected sample.

## Checkpoint sweeps

`--steps` accepts all complete checkpoints, the last N checkpoints, an explicit
list, or an inclusive range. Discovery takes a snapshot of available checkpoints.
`--gpus-per-step` partitions the GPU pool among concurrent evaluations.

Merging is serialized to limit host memory use. Each step has its own results
and EvalPlus cache. A failed step is recorded while other steps continue; the
sweep exits unsuccessfully if any selected step fails.

## Outputs and resume

`--out` contains cached merged models and `eval_<hash>/` directories with
`manifest.json`, `summary.json`, benchmark outputs, and logs. Sweeps also write
`sweep_<hash>/summary.json` and `summary.csv`, with per-step results under
`global_step_<N>/`.

Manifests identify model weights, data hashes, sampling parameters, tensor
parallelism, evaluator code, and package versions. Matching inputs allow complete
generation outputs to be reused; code scoring runs again. Changed inputs select
a separate result directory.

Completion checks validate problem IDs, sample counts, generations, and scores.
Partial weights or results are not considered complete. `--limit` restricts
problem counts and marks the result as `smoke_test=true`. Interruptions stop
evaluator processes and retain written progress.

Code scoring executes generated programs and requires an isolated environment.
