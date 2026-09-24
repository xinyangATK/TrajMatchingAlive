# Model and checkpoint evaluation

Run `bash scripts/evaluate.sh` from the repository root. It delegates to
`python3 -m evaluation.run_eval`. The existing wrappers in `math_eval/` and
`code_eval/scripts/` retain their interfaces. Evaluation uses the student only;
in-training AIME/Eurus validation does not replace final benchmark evaluation.

## Protocol

| Suite | Problems | Samples per problem | Metrics |
| --- | ---: | ---: | --- |
| AIME24, AIME25, AIME26, HMMT25-Feb, HMMT25-Nov | 30 each | 32 | avg@n, pass@n, length, truncation |
| HumanEval+ | 164 | 4 | EvalPlus base/plus pass@1 |
| MBPP+ | 378 | 4 | EvalPlus base/plus pass@1 |
| LiveCodeBench (optional) | Selected release | 4 | pass@1 |

Defaults: temperature 1, top-p 1, maximum 16384 new tokens, thinking disabled,
math seed 42, code seed 0. Math batches default to 8 problems. EvalPlus uses
distinct sample seeds. Math extracts the final boxed answer and uses math-verify;
individual scoring exceptions are recorded. At n=4, EvalPlus reports pass@1.
Use the same protocol for the baseline and trained models.

The five math datasets and EvalPlus data are versioned in the repository.
[AIME26 provenance and license](../data/aime26/README.md) are documented separately.
LCB `v6` loads only `test6.jsonl`; `release_v6` loads `test1.jsonl` through
`test6.jsonl`. Missing files can be downloaded with `--download-lcb`. LCB uses
the Qwen3NonThinking prompt style and the evaluated model's tokenizer; another
model family requires explicit template adaptation.

## Single model or checkpoint

```bash
# HF directory or model ID; --revision can pin an HF commit
bash scripts/evaluate.sh --model Qwen/Qwen3-4B \
  --gpus 0,1 --out eval_outputs/base

# Merge a complete FSDP actor checkpoint, then evaluate
bash scripts/evaluate.sh --checkpoint-root checkpoints/alive_math --step 20 \
  --gpus 0,1 --out eval_outputs/alive_math --work-dir /tmp/trajectory-eval

# Include LCB alongside all seven default suites
bash scripts/evaluate.sh --model /path/to/model --gpus 0,1 \
  --suites aime24,aime25,aime26,hmmt25_feb,hmmt25_nov,humaneval,mbpp,lcb \
  --lcb-version v6 --download-lcb --out eval_outputs/all_suites
```

Only single-node evaluation is supported. `--gpus` lists IDs or UUIDs, defaulting
to `CUDA_VISIBLE_DEVICES` and then `nvidia-smi`. Math TP defaults to 2 and code TP
to 1; both must divide the selected GPU count for the enabled suites. For one GPU,
set `--gpus 0 --math-tp 1`. Math suites are distributed over TP groups, then code
suites run sequentially. Sampling overrides include `--math-n`, `--code-n`,
`--max-tokens`, `--temperature`, and `--top-p`.

When `--step` is omitted, the checkpoint tracker selects the latest step.
FSDP merging requires `actor/fsdp_config.json`, every declared nonempty model
shard, and the Hugging Face tokenizer/config metadata. Merging copies model
weights and metadata to scratch, leaving the training checkpoint intact.

## Checkpoint sweep

```bash
bash scripts/evaluate_checkpoints.sh --checkpoint-root checkpoints/alive_multi \
  --steps all --gpus 0,1,2,3 --out eval_outputs/alive_multi

# Two GPUs per step, with mathematical evaluation at TP=2
bash scripts/evaluate_checkpoints.sh --checkpoint-root checkpoints/alive_multi \
  --steps 10,20,30 --gpus 0,1,2,3 --gpus-per-step 2 --math-tp 2 \
  --out eval_outputs/alive_multi_tp2
```

The wrapper delegates to `evaluation.sweep_eval`. Defaults are `--steps last:8`,
one GPU per step, and math/code TP=1. Selectors also accept `all`, a comma-separated
list, or an inclusive range such as `10:90:10`. Only complete checkpoints present
at discovery time are selected. Training retains three by default; increase
`trainer.max_actor_ckpt_to_keep` if more steps are needed.

Merging is serialized to control host memory; independent GPU groups evaluate
different steps concurrently. Each step has its own results and EvalPlus cache.
A failed step is recorded, other steps continue, and the sweep ultimately exits
with a nonzero status if any step failed. Evaluation does not watch for new steps.

## Outputs and resume

The directory selected by `--out` contains merged models and `eval_<hash>/`
directories with `manifest.json`, `summary.json`, benchmark outputs, and logs.
Sweeps also write `sweep_<hash>/summary.json` and `summary.csv`, with step-specific
results under `global_step_<N>/`.

The manifest identifies the model, data hashes, sampling settings, TP, evaluator
code, and key package versions. Repeated runs validate their inputs before reusing
complete generation outputs; code scoring is performed again. Partial weights
or results are not treated as complete. Changing the protocol selects another
output directory. Summaries report individual benchmark scores on a 0–1 scale.

`summary.json` is marked complete only after validating expected problem IDs,
counts, generations, and scores. `--limit` is for reduced development runs and
marks results as `smoke_test=true`; those scores are not full benchmark results.
Interruptions stop evaluator processes and retain already-written progress.

Code scoring executes generated programs. Use an isolated environment without
credentials or unrelated writable data. No evaluation or tests were executed
during preparation of this public repository.
