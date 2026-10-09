"""Run math, EvalPlus and LiveCodeBench evaluators with isolated, validated outputs."""
import argparse
import concurrent.futures
from contextlib import nullcontext
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from evaluation.common import (
    atomic_json, check_manifest, file_hash, file_lock, fingerprint, model_identity,
    read_jsonl, validate_code, validate_hf_model, validate_math,
)

REPO = Path(__file__).resolve().parents[1]
LCB = REPO / "code_eval/coding/LiveCodeBench"
MATH = ("aime24", "aime25", "aime26", "hmmt25_feb", "hmmt25_nov")


def run_command(command, log, env, cwd=REPO):
    print(f"[run] {log}", flush=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write("\n" + " ".join(map(str, command)) + "\n")
        f.flush()
        process = subprocess.Popen(list(map(str, command)), cwd=cwd, env=env,
                                   stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = process.wait()
        finally:
            # Kill any vLLM processes left behind by the command.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    if rc:
        raise RuntimeError(f"Command exited {rc}; see {log}")


def resolve_gpus(gpus=None):
    if gpus is None:
        gpus = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpus is None:
        gpus = ",".join(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True).split())
    gpus = [gpu.strip() for gpu in gpus.split(",") if gpu.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Provide a non-empty GPU pool without duplicates")
    return gpus


def gpu_groups(gpus, tp):
    if tp < 1 or len(gpus) < tp or len(gpus) % tp:
        raise ValueError(f"GPU pool {gpus} must be divisible by tensor parallel size {tp}")
    return [",".join(gpus[i:i + tp]) for i in range(0, len(gpus), tp)]


def prepare_model(args, env):
    if args.model:
        model = Path(args.model).expanduser()
        if not model.is_dir():
            from huggingface_hub import snapshot_download
            model = Path(snapshot_download(args.model, revision=args.revision))
        validate_hf_model(model)
        return model.resolve(), model_identity(model)

    root = Path(args.checkpoint_root).resolve()
    step = args.step or (root / "latest_checkpointed_iteration.txt").read_text().strip()
    if not str(step).isdigit():
        raise ValueError(f"Invalid checkpoint step: {step!r}")
    source = root / f"global_step_{int(step)}" / "actor"
    config = json.loads((source / "fsdp_config.json").read_text())
    world = int(config["world_size"])
    if world < 1:
        raise ValueError("Checkpoint world_size must be positive")
    shards = [source / f"model_world_size_{world}_rank_{i}.pt" for i in range(world)]
    if any(not p.is_file() or p.stat().st_size == 0 for p in shards):
        raise ValueError(f"Missing FSDP model shards: {source}")
    identity = {"checkpoint": str(source), "step": int(step), "fsdp": config,
                "shards": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in shards],
                "metadata": {str(p.relative_to(source)): file_hash(p)
                             for p in sorted((source / "huggingface").glob("*")) if p.is_file()}}
    cache = args.out / "models" / f"step_{step}_{fingerprint(identity)}"
    marker = cache / "complete.json"
    if marker.exists():
        try:
            if json.loads(marker.read_text()) == json.loads(json.dumps(identity)):
                validate_hf_model(cache)
                return cache, identity
        except (ValueError, OSError, KeyError):
            pass
    with tempfile.TemporaryDirectory(prefix="opd-merge-", dir=args.work_dir) as tmp:
        tmp = Path(tmp)
        local = tmp / "actor"
        shutil.copytree(source / "huggingface", local / "huggingface")
        shutil.copy2(source / "fsdp_config.json", local / "fsdp_config.json")
        for shard in shards:
            before = (shard.stat().st_size, shard.stat().st_mtime_ns)
            shutil.copy2(shard, local / shard.name)
            if before != (shard.stat().st_size, shard.stat().st_mtime_ns):
                raise ValueError(f"Checkpoint is still being copied: {shard}")
        merged = tmp / "merged"
        run_command([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                     "--local_dir", local, "--target_dir", merged], args.out / "merge.log", env)
        validate_hf_model(merged)
        if cache.exists():
            shutil.rmtree(cache)
        shutil.copytree(merged, cache)
        validate_hf_model(cache)
        atomic_json(marker, identity)  # Publish completion only after validating all weights.
    return cache, identity


def load_lcb(args):
    sys.path.insert(0, str(LCB))
    # Import dataset checks without loading vLLM.
    import importlib.util
    spec = importlib.util.spec_from_file_location("opd_lcb_data", LCB / "lcb_runner/benchmarks/code_generation.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if args.lcb_version not in module.ALLOWED_FILES:
        raise ValueError(f"Unknown LCB version: {args.lcb_version}")
    paths = [args.lcb_data / name for name in module.ALLOWED_FILES[args.lcb_version]]
    for path in paths:
        if not path.is_file() and args.download_lcb:
            from huggingface_hub import hf_hub_download
            hf_hub_download("livecodebench/code_generation_lite", filename=path.name,
                            repo_type="dataset", local_dir=args.lcb_data)
    problems = module.load_code_generation_dataset(args.lcb_version, data_dir=args.lcb_data)
    problems = sorted(problems, key=lambda p: p.question_id)
    if args.limit:
        problems = problems[:args.limit]
    return problems, paths


def evaluate(args, *, merge_lock=None):
    if args.nodes != 1:
        raise ValueError("Evaluation uses one node; set NODES=1")
    if not args.suites or any(s not in (*MATH, "humaneval", "mbpp", "lcb") for s in args.suites):
        raise ValueError(f"Unknown/empty suites: {args.suites}")
    if min(args.math_n, args.code_n, args.max_tokens, args.math_batch_size) < 1 or args.limit < 0:
        raise ValueError("Sample counts, token budget and batch size must be positive; limit >= 0")
    if not 0 < args.top_p <= 1 or args.temperature < 0:
        raise ValueError("Require 0 < top_p <= 1 and temperature >= 0")
    if not 0 < args.gpu_memory_utilization < 1 or args.lcb_batch_size < 1:
        raise ValueError("Require 0 < GPU memory utilization < 1 and LCB batch size > 0")
    if args.temperature == 0 and (any(s in MATH for s in args.suites) and args.math_n != 1
                                 or any(s not in MATH for s in args.suites) and args.code_n != 1):
        raise ValueError("Greedy decoding requires n=1 for the requested suites")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(map(str, [REPO, REPO / "verl",
                                      REPO / "code_eval/coding/evalplus", LCB])) + os.pathsep + env.get("PYTHONPATH", "")
    gpus = resolve_gpus(args.gpus)
    math_groups = gpu_groups(gpus, args.math_tp) if any(s in MATH for s in args.suites) else []
    code_groups = gpu_groups(gpus, args.code_tp) if any(s not in MATH for s in args.suites) else []
    datasets = {s: REPO / (f"data/{s}/test.jsonl" if s in MATH else
                           f"code_eval/data/{'HumanEvalPlus' if s == 'humaneval' else 'MbppPlus'}.jsonl")
                for s in args.suites if s != "lcb"}
    lcb_problems, lcb_paths = load_lcb(args) if "lcb" in args.suites else ([], [])
    inputs = {s: read_jsonl(path)[:args.limit or None] for s, path in datasets.items()}
    if any(not rows for rows in inputs.values()):
        raise ValueError("Empty evaluation dataset")
    # Serialize checkpoint merges to limit host memory use.
    with file_lock(merge_lock) if merge_lock else nullcontext():
        model, identity = prepare_model(args, env)
    # Code and library changes invalidate cached results.
    code_files = sorted(p for folder in (REPO / "evaluation", REPO / "math_eval", REPO / "code_eval/coding")
                        for p in folder.rglob("*.py")
                        if "__pycache__" not in p.parts and "tests" not in p.parts and not p.name.startswith("test_"))
    versions = {}
    for package in ("vllm", "transformers", "math-verify", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    config = {key: getattr(args, key) for key in (
        "suites", "math_n", "code_n", "max_tokens", "temperature", "top_p", "math_seed", "code_seed",
        "limit", "math_tp", "code_tp", "math_batch_size", "lcb_batch_size", "gpu_memory_utilization",
        "lcb_version",
    )}
    config.update(model=identity, versions=versions,
                  datasets={str(p): file_hash(p) for p in [*datasets.values(), *lcb_paths]},
                  code=fingerprint({str(p.relative_to(REPO)): file_hash(p) for p in code_files}))
    output = args.out / f"eval_{fingerprint(config)}"
    check_manifest(output / "manifest.json", config)
    summary = {"status": "running", "smoke_test": bool(args.limit), "config": config, "results": {}}
    atomic_json(output / "summary.json", summary)
    print(f"[eval] results: {output}", flush=True)

    def math_job(suite, gpu):
        result = output / "math" / suite
        result.mkdir(parents=True, exist_ok=True)
        generated, stats = result / "samples.jsonl", result / "summary.json"
        cmd = [sys.executable, REPO / "math_eval/eval_math.py", "--input_file", datasets[suite],
               "--model_path", model, "--output_file", generated, "--summary_file", stats,
               "--n", args.math_n, "--max_tokens", args.max_tokens, "--temperature", args.temperature,
               "--top_p", args.top_p, "--seed", args.math_seed, "--tensor_parallel_size", args.math_tp,
               "--max_num_seqs", 256, "--batch_size", args.math_batch_size,
               "--gpu_memory_utilization", args.gpu_memory_utilization]
        if args.limit:
            cmd += ["--limit", args.limit]
        run_command(cmd, output / "logs" / f"{suite}.log", dict(env, CUDA_VISIBLE_DEVICES=gpu))
        validate_math(read_jsonl(generated), inputs[suite], args.math_n)
        return json.loads(stats.read_text())

    try:
        math_suites = [s for s in args.suites if s in MATH]
        def math_worker(index, gpu):
            return {s: math_job(s, gpu) for s in math_suites[index::len(math_groups)]}
        if math_suites:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(math_groups)) as pool:
                futures = [pool.submit(math_worker, i, gpu) for i, gpu in enumerate(math_groups)]
                for future in concurrent.futures.as_completed(futures):
                    summary["results"].update(future.result())
                    atomic_json(output / "summary.json", summary)
        for suite in (s for s in args.suites if s in ("humaneval", "mbpp")):
            folder = output / "code" / suite
            folder.mkdir(parents=True, exist_ok=True)
            subset = folder / "dataset.jsonl"
            subset.write_text("".join(json.dumps(row) + "\n" for row in inputs[suite]))
            code_env = dict(env, CUDA_VISIBLE_DEVICES=code_groups[0],
                            EVALPLUS_GPU_MEM_UTIL=str(args.gpu_memory_utilization),
                            HUMANEVAL_OVERRIDE_PATH=str(subset if suite == "humaneval" else REPO / "code_eval/data/HumanEvalPlus.jsonl"),
                            MBPP_OVERRIDE_PATH=str(subset if suite == "mbpp" else REPO / "code_eval/data/MbppPlus.jsonl"))
            samples = folder / suite / "samples.jsonl"
            scores = folder / "eval_results.json"
            if samples.exists():
                read_jsonl(samples, repair_tail=True)
            run_command([sys.executable, "-m", "evalplus.codegen", "--model", model, "--dataset", suite,
                         "--root", folder, "--backend", "vllm", "--tp", args.code_tp,
                         "--output-name", "samples",
                         "--temperature", args.temperature, "--top-p", args.top_p,
                         "--max-new-tokens", args.max_tokens, "--seed", args.code_seed,
                         "--n-samples", args.code_n, "--trust_remote_code"] +
                        (["--greedy"] if args.temperature == 0 else []),
                        output / "logs" / f"{suite}_generate.log", code_env)
            # Recompute scores from the current samples, including after resume.
            scores.unlink(missing_ok=True)
            run_command([sys.executable, "-m", "evalplus.evaluate", "--dataset", suite,
                         "--samples", samples, "--output_file", scores,
                         "--min-time-limit", 10.0, "--gt-time-limit-factor", 8.0],
                        output / "logs" / f"{suite}_score.log", code_env)
            result = json.loads(scores.read_text())
            validate_code(read_jsonl(samples), result, [r["task_id"] for r in inputs[suite]], args.code_n)
            summary["results"][suite] = {"n_problems": len(inputs[suite]), "n": args.code_n,
                                          "pass_at_k": result["pass_at_k"]}
            atomic_json(output / "summary.json", summary)
        if "lcb" in args.suites:
            folder = output / "lcb"
            run_command([sys.executable, "-m", "lcb_runner.runner.main",
                         "--model", "Qwen3-4B-NonThinking", "--local_model_path", model,
                         "--output-dir", folder, "--data-dir", args.lcb_data,
                         "--release_version", args.lcb_version, "--limit", args.limit,
                         "--tensor_parallel_size", args.code_tp, "--n", args.code_n,
                         "--temperature", args.temperature, "--top_p", args.top_p,
                         "--max_tokens", args.max_tokens, "--seed", args.code_seed,
                         "--gpu-memory-utilization", args.gpu_memory_utilization,
                         "--cache_batch_size", args.lcb_batch_size, "--timeout", 60,
                         "--trust_remote_code", "--use_cache", "--evaluate", "--continue_existing"],
                        output / "logs/lcb.log", dict(env, CUDA_VISIBLE_DEVICES=code_groups[0]), cwd=LCB)
            rows = json.loads((folder / "samples_eval_all.json").read_text())
            expected = {p.question_id for p in lcb_problems}
            if len(rows) != len(expected) or {r["question_id"] for r in rows} != expected:
                raise ValueError("LCB scores do not cover the exact dataset")
            if any(len(r[k]) != args.code_n for r in rows for k in ("output_list", "code_list", "graded_list")):
                raise ValueError("Incomplete LCB samples/scores")
            metrics = json.loads((folder / "samples_eval.json").read_text())[0]
            if not math.isfinite(metrics["pass@1"]):
                raise ValueError("Invalid LCB pass@1 score")
            summary["results"]["lcb"] = {"n_problems": len(rows), "n": args.code_n,
                                           "pass_at_k": {k: v for k, v in metrics.items() if k != "detail"}}
        if set(summary["results"]) != set(args.suites):
            raise ValueError("Some requested suites are missing")
        summary["status"] = "complete"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        raise
    finally:
        atomic_json(output / "summary.json", summary)
    print(json.dumps(summary["results"], indent=2), flush=True)
    print(f"[eval] complete: {output / 'summary.json'}", flush=True)
    return output


def build_parser(*, checkpoints_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    if checkpoints_only:
        p.add_argument("--checkpoint-root", required=True, help="Directory containing global_step_N")
        p.set_defaults(model=None, step=None)
    else:
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--model", help="HF model directory or repository ID")
        source.add_argument("--checkpoint-root", help="Training checkpoints directory containing global_step_N")
        p.add_argument("--step")
    p.add_argument("--revision", default="main", help="HF revision, resolved to an immutable snapshot")
    p.add_argument("--out", type=Path, default=REPO / "eval_outputs")
    p.add_argument("--work-dir", type=Path, help="Local scratch for merging checkpoint shards")
    p.add_argument("--suites", default=",".join((*MATH, "humaneval", "mbpp")))
    p.add_argument("--gpus", help="GPU IDs/UUIDs; default CUDA_VISIBLE_DEVICES, then nvidia-smi")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--math-tp", type=int, default=2)
    p.add_argument("--code-tp", type=int, default=1)
    p.add_argument("--math-n", type=int, default=32)
    p.add_argument("--code-n", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--math-seed", type=int, default=42)
    p.add_argument("--code-seed", type=int, default=0)
    p.add_argument("--math-batch-size", type=int, default=8)
    p.add_argument("--lcb-batch-size", type=int, default=100)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--lcb-version", default="v6", help="v6 = test6 only; release_v6 = test1 through test6")
    p.add_argument("--lcb-data", type=Path, default=LCB / "code_generation_lite")
    p.add_argument("--download-lcb", action="store_true", help="Download missing files for the selected version")
    p.add_argument("--limit", type=int, default=0, help="Problems per benchmark; smoke tests only")
    return p


def parse_args(argv=None, *, parser=None):
    args = (parser or build_parser()).parse_args(argv)
    args.suites = list(dict.fromkeys(args.suites.split(",")))
    args.lcb_data = args.lcb_data.resolve()
    return args


if __name__ == "__main__":
    evaluate(parse_args())
