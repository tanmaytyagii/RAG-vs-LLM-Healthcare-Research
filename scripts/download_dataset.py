#!/usr/bin/env python3
"""
scripts/download_dataset.py
===========================
Explicitly download a healthcare QA benchmark. Nothing here runs at install time.

Usage:
    python scripts/download_dataset.py --list
    python scripts/download_dataset.py --dataset pubmedqa
    python scripts/download_dataset.py --dataset medqa
    python scripts/download_dataset.py --dataset bioasq     # prints manual instructions

Design notes
------------
- **Opt-in only.** Benchmarks are large and licensed differently, so downloading is a
  deliberate user action, never a side effect of ``pip install`` or of running an
  experiment.
- **Checksums are recorded, not asserted.** This script computes the SHA-256 of whatever
  it downloads and writes it to a sidecar ``download_manifest.json``. It does not compare
  against a hardcoded expected digest, because upstream files are updated from time to
  time and a stale pin would fail confusingly. Recording the digest is what makes a run
  auditable: the manifest states exactly which bytes were evaluated.
- **BioASQ is never fetched.** Its terms require registration and forbid redistribution,
  so this script prints instructions instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from benchmarks import BENCHMARKS  # noqa: E402

# Canonical upstream locations. Verified by the script at runtime, not assumed.
SOURCES = {
    "pubmedqa": {
        "url": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
        "filename": "ori_pqal.json",
        "method": "http",
    },
    "medqa": {
        # MedQA's canonical distribution is a Google Drive archive, which does not
        # support a stable direct download. The HuggingFace mirror is used instead and
        # requires the optional `datasets` package.
        "hf_dataset": "bigbio/med_qa",
        "hf_config": "med_qa_en_source",
        "filename": "test.jsonl",
        "method": "huggingface",
    },
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_download_manifest(target_dir: Path, entries: list[dict]) -> Path:
    manifest = target_dir / "download_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "files": entries,
                "note": (
                    "SHA-256 digests record exactly which bytes were downloaded, so a run "
                    "can be traced to its data. They are not pinned expectations."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def download_http(dataset: str, target_dir: Path, force: bool, revision: str | None = None) -> int:
    import requests

    spec = SOURCES[dataset]
    target = target_dir / spec["filename"]
    if target.exists() and not force:
        print(f"Already present: {target}\nUse --force to re-download.")
        return 0

    url = spec["url"].replace("/master/", f"/{revision}/") if revision else spec["url"]
    print(f"Downloading {dataset} from {url} ...")
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"ERROR: download failed: {exc}", file=sys.stderr)
        print("The dataset was NOT downloaded. No partial file was written.", file=sys.stderr)
        return 1

    target_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(response.content)
    digest = sha256_of(target)
    write_download_manifest(
        target_dir,
        [
            {
                "filename": spec["filename"],
                "source_url": url,
                "revision": revision,
                "sha256": digest,
                "bytes": target.stat().st_size,
            }
        ],
    )
    print(f"Saved {target} ({target.stat().st_size:,} bytes)\nSHA-256: {digest}")
    return 0


def download_huggingface(
    dataset: str, target_dir: Path, force: bool, revision: str | None = None
) -> int:
    spec = SOURCES[dataset]
    target = target_dir / spec["filename"]
    if target.exists() and not force:
        print(f"Already present: {target}\nUse --force to re-download.")
        return 0

    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "ERROR: this dataset is distributed via HuggingFace and requires the "
            "optional `datasets` package:\n    pip install datasets",
            file=sys.stderr,
        )
        return 1

    print(f"Loading {spec['hf_dataset']} ({spec['hf_config']}) from HuggingFace ...")
    try:
        loaded = load_dataset(
            spec["hf_dataset"], spec["hf_config"], split="test", revision=revision
        )
    except Exception as exc:  # noqa: BLE001 - surface any loader failure verbatim
        print(f"ERROR: could not load dataset: {exc}", file=sys.stderr)
        return 1

    target_dir.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in loaded:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    digest = sha256_of(target)
    write_download_manifest(
        target_dir,
        [
            {
                "filename": spec["filename"],
                "source": f"huggingface:{spec['hf_dataset']}:{spec['hf_config']}:test",
                "sha256": digest,
                "n_records": len(loaded),
                "split": "test",
                "revision": revision,
            }
        ],
    )
    print(f"Saved {target} ({len(loaded):,} records)\nSHA-256: {digest}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(BENCHMARKS), help="Benchmark to fetch")
    parser.add_argument("--list", action="store_true", help="List benchmarks and licenses")
    parser.add_argument("--revision", help="Pin an upstream commit or tag")
    parser.add_argument("--force", action="store_true", help="Re-download if present")
    args = parser.parse_args()

    if args.list or not args.dataset:
        print("Available benchmarks:\n")
        for key, spec in sorted(BENCHMARKS.items()):
            flag = "yes" if key in SOURCES else "bundled" if key == "starter" else "no"
            print(f"  {key:10} {spec.name}")
            print(f"  {'':10} license: {spec.license}")
            print(f"  {'':10} auto-download: {flag}")
            print(f"  {'':10} {spec.download_note}\n")
        return 0

    spec = BENCHMARKS[args.dataset]
    print(f"{spec.name} — license: {spec.license}")
    print(f"Cite as: {spec.citation}\n")

    if args.dataset == "starter":
        print(f"The starter set is bundled at {config.HEALTHCARE_DATASET_CSV}.")
        print(
            "It has 10 questions and is for smoke-testing only — too small for any "
            "statistical claim."
        )
        return 0

    if args.dataset == "bioasq":
        print(spec.download_note)
        print("\nOnce downloaded, point the harness at it:")
        print(
            "    python scripts/reproduce.py --dataset bioasq --dataset-path /path/to/bioasq.json"
        )
        return 0

    target_dir = config.DATA_DIR / "benchmarks" / args.dataset
    method = SOURCES[args.dataset]["method"]
    code = (download_http if method == "http" else download_huggingface)(
        args.dataset, target_dir, args.force, args.revision
    )
    if code == 0:
        print(
            f"\nRun an experiment on it:\n    python scripts/reproduce.py --dataset {args.dataset}"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
