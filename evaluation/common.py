"""Evaluation fingerprints, persistence and completeness checks."""
import hashlib
import json
import math
import struct
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(path, *, blocking=True):
    """A process lock that is released by the OS even if its owner dies."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f'Another evaluation sweep is using {path.parent}') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path, repair_tail=False):
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # Only an interrupted final append is recoverable.
            if not repair_tail or i != len(lines) - 1 or line.endswith("\n"):
                raise
            path.write_text("".join(lines[:i]))
    return rows


def model_identity(path):
    """Identify weights by size/mtime to avoid hashing multi-GB files on resume."""
    path = Path(path).resolve()
    names = sorted(set(path.glob("*.safetensors")) | set(path.glob("pytorch_model*.bin")))
    return {
        "path": str(path),
        "weights": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in names],
        "metadata": {p.name: file_hash(p) for p in sorted(path.glob("*.json"))},
        "templates": {p.name: file_hash(p) for p in sorted(path.glob("*.jinja"))},
    }


def validate_hf_model(path):
    path = Path(path)
    json.loads((path / "config.json").read_text())
    json.loads((path / "tokenizer_config.json").read_text())
    if not (path / "tokenizer.json").is_file() and not (path / "tokenizer.model").is_file():
        raise ValueError(f"Missing tokenizer weights: {path}")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        weights = ["model.safetensors"]
    if not weights:
        raise ValueError(f"Empty model weight index: {path}")
    for name in weights:
        weight = path / name
        # Reject partially copied shards via header and final offset checks.
        with weight.open("rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Incomplete model shard: {weight}")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= min(weight.stat().st_size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header: {weight}")
            header = json.loads(f.read(header_size))
        offsets = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
        if not offsets or 8 + header_size + max(offsets) != weight.stat().st_size:
            raise ValueError(f"Incomplete model shard: {weight}")


def check_manifest(path, metadata):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(metadata)):
        raise ValueError(f"Evaluation settings changed; use a new output directory: {path}")
    atomic_json(path, metadata)


def validate_math(rows, inputs, n):
    if len(rows) != len(inputs) or not rows:
        raise ValueError(f"Incomplete math results: {len(rows)}/{len(inputs)} problems")
    for i, (row, item) in enumerate(zip(rows, inputs)):
        if row.get("_index", i) != i or row["problem"] != item["problem"] or str(row["answer"]) != str(item["answer"]):
            raise ValueError(f"Math result belongs to a different problem: {i}")
        for key in ("responses", "acc_list", "pred_answers", "finish_reasons"):
            if len(row[key]) != n:
                raise ValueError(f"Incomplete math samples: problem {i}, {key}")


def validate_code(samples, results, task_ids, n):
    expected = Counter({key: n for key in task_ids})
    if not expected or Counter(r["task_id"] for r in samples) != expected:
        raise ValueError("EvalPlus samples do not match the exact task IDs / sample count")
    if Counter({key: len(value) for key, value in results["eval"].items()}) != expected:
        raise ValueError("EvalPlus scores do not match the exact task IDs / sample count")
    for split in ("base", "plus"):
        score = results["pass_at_k"][split]["pass@1"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid EvalPlus {split} score: {score}")
