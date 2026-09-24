#!/usr/bin/env python3
"""Download the original prepared training files without changing their contents."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MATH_FILES = [
    "DeepMath-103K/train_filtered_level6.parquet",
    "AIME2024/test.parquet",
    "AIME2025/test.parquet",
]
CODE_FILES = ["Eurus/code_train.parquet", "Eurus/code_validation.parquet"]
MULTI_FILES = [
    "math_and_code/train.parquet",
    "AIME2024/test.parquet",
    "AIME2025/test.parquet",
    "Eurus/code_validation.parquet",
]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["math", "code", "multi", "all"], default="all")
    parser.add_argument("--repo-id", default="Keven16/G-OPD-Training-Data")
    parser.add_argument("--revision", default="main", help="Dataset branch, tag, or immutable commit")
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data/training")))
    args = parser.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    selections = {"math": MATH_FILES, "code": CODE_FILES, "multi": MULTI_FILES,
                  "all": MATH_FILES + CODE_FILES + MULTI_FILES}
    files = sorted(set(selections[args.domain]))
    destination = args.data_root.expanduser().resolve() / "G-OPD-Training-Data"
    revision = HfApi().dataset_info(args.repo_id, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Could not resolve an immutable dataset revision")
    manifest = {"repo_id": args.repo_id, "revision": revision, "domain": args.domain, "files": {}}
    for filename in files:
        path = Path(hf_hub_download(args.repo_id, filename, repo_type="dataset",
                                   revision=revision, local_dir=destination))
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows == 0:
            raise ValueError(f"Empty training/validation data: {filename}")
        manifest["files"][filename] = {"sha256": file_hash(path), "rows": parquet.metadata.num_rows}
        if filename == "math_and_code/train.parquet":
            counts = Counter()
            for batch in parquet.iter_batches(batch_size=8192, columns=["extra_info"]):
                for row in batch.to_pylist():
                    info = row.get("extra_info")
                    tag = info.get("opd_teacher") if isinstance(info, dict) else None
                    if tag not in ("math", "code"):
                        raise ValueError("Multi-teacher data requires extra_info.opd_teacher = math or code")
                    counts[tag] += 1
            if not counts["math"] or not counts["code"]:
                raise ValueError("Multi-teacher data must contain both math and code rows")
            manifest["teacher_counts"] = dict(counts)
        print(f"Ready: {filename} ({parquet.metadata.num_rows} rows)")
    # Separate manifests preserve provenance across domain-specific downloads.
    manifest_path = destination / f"download_manifest_{args.domain}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Dataset revision: {revision}\nManifest: {manifest_path}")


if __name__ == "__main__":
    main()
