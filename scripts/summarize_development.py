"""Summarize actual ablation artifacts without rerunning or modifying them."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research import fingerprint
from run_artifacts import read_jsonl


def _mean(rows: list[dict], name: str) -> float | None:
    values = [float(row[name]) for row in rows if row.get(name) not in ("", None)]
    return mean(values) if values else None


def summarize(paths: list[Path]) -> dict:
    comparison: dict = {}
    reference = None
    for run in paths:
        manifest = json.loads((run / "manifest.json").read_text())
        details = manifest["details"]
        if details.get("run_kind") != "development" or details.get("fixture"):
            raise ValueError("Only genuine development runs are comparable here.")
        digests = json.loads((run / "artifact_checksums.json").read_text())
        for name, digest in digests.items():
            path = run / name
            if not path.resolve().is_relative_to(run.resolve()) or path.is_symlink():
                raise ValueError(f"Unsafe artifact path: {name}")
            if fingerprint(path) != digest:
                raise ValueError(f"Artifact checksum mismatch: {name}")
        signature = (
            details["development_plan_sha256"],
            details["question_ids"],
            details["dataset_sha256"],
            manifest["corpus_manifest_sha256"],
            details["generator_settings"],
            details["generator_digest"],
            details["embedding_revision"],
        )
        if reference is not None and reference != signature:
            raise ValueError("The run conditions differ beyond the ablation.")
        reference = signature
        variant = details["ablation"]
        if variant in comparison:
            raise ValueError(f"Duplicate ablation: {variant}")
        metric_path = run / "metrics.csv"
        rows = []
        if metric_path.exists():
            with metric_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        outputs = read_jsonl(run / "raw_outputs.jsonl")
        decisions = read_jsonl(run / "context_selection.jsonl")
        attempts = {
            (row["question_id"], row["arm"]): row for row in read_jsonl(run / "attempts.jsonl")
        }
        native = {
            (row["question_id"], row["system"]): float(row["native_correctness"])
            for row in rows
            if row["native_correctness"]
        }
        pairs = [
            (native[(q, "LLM")], native[(q, "RAG")])
            for q in details["question_ids"]
            if (q, "LLM") in native and (q, "RAG") in native
        ]
        result: dict = {
            "run_id": manifest["run_id"],
            "question_ids": details["question_ids"],
            "chunks": details.get("chunk_count"),
            "index_timings": details.get("index_timings"),
            "processing_seconds": details.get("ingestion_seconds"),
            "n_pairs": len(pairs),
            "paired_difference": mean(b - a for a, b in pairs) if pairs else None,
            "context_decisions": dict(Counter(row["reason"] for row in decisions)),
        }
        for arm in ("LLM", "RAG"):
            group = [row for row in rows if row["system"] == arm]
            raw = [row for row in outputs if row["arm"] == arm]
            usage = [row["usage"] for row in raw if row.get("usage")]
            stages = [row["stage_timings"] for row in raw if row.get("stage_timings")]
            terminal = [row for (_, side), row in attempts.items() if side == arm]
            result[arm] = {
                "status_counts": dict(Counter(row["status"] for row in terminal)),
                "flags": dict(Counter(flag for row in raw for flag in row.get("answer_flags", []))),
                "correct": sum(value for (_, side), value in native.items() if side == arm),
                "n_scored": sum(side == arm for _, side in native),
                "mean_wall_s": _mean(group, "latency_seconds"),
                "mean_generation_s": _mean(group, "generation_latency_seconds"),
                "mean_retrieval_s": _mean(group, "retrieval_latency_seconds"),
                "mean_prompt_tokens": _mean(group, "prompt_tokens"),
                "mean_completion_tokens": _mean(group, "completion_tokens"),
                "mean_scoring_s": _mean(terminal, "scoring_seconds"),
                "mean_query_embedding_s": _mean(stages, "query_embedding_seconds"),
                "mean_vector_retrieval_s": _mean(stages, "vector_retrieval_seconds"),
                "mean_context_selection_s": _mean(stages, "context_selection_seconds"),
                "mean_prefill_ns": _mean(usage, "prompt_eval_duration"),
                "mean_decode_ns": _mean(usage, "eval_duration"),
            }
        comparison[variant] = result
    return dict(sorted(comparison.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.runs), indent=2))
