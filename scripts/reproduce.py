#!/usr/bin/env python3
"""
scripts/reproduce.py
====================
End-to-end reproduction: environment check → ingest → both arms → statistics → reports.

Usage:
    python scripts/reproduce.py --check          # validate the environment, run nothing
    python scripts/reproduce.py                  # full run on the bundled starter set
    python scripts/reproduce.py --dataset pubmedqa --limit 200 --judge

The contract
------------
**This script fails loudly rather than producing a number it cannot justify.** If the
inference backend is unreachable, the corpus is missing, or a dependency is absent, it
stops with a diagnostic and a non-zero exit code. It has no demo mode, no synthetic
fallback and no cached defaults: there is no code path here that writes a metric which
did not come from a live model call. That is the property the pre-audit repository
lacked, and restoring it is the point of the whole exercise.

Every run produces ``results/runs/<run_id>/`` containing ``manifest.json``,
``metrics.csv``, ``summary.json``, ``statistics.json`` and two Markdown reports.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import provenance  # noqa: E402
from logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)


class PreflightError(RuntimeError):
    """Raised when the environment cannot support a real run."""


def _import_ok(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def preflight(dataset: str, dataset_path: Path | None, require_backend: bool = True) -> list[str]:
    """Validate everything the run needs. Returns informational notes, or raises.

    Checks, in order: retrieval dependencies, corpus presence, dataset availability, and
    backend reachability. Each failure names the exact command that fixes it.
    """
    problems: list[str] = []
    notes: list[str] = []

    # 1. Retrieval stack
    missing = [m for m in ("langchain_community", "langchain_text_splitters") if not _import_ok(m)]
    if not _import_ok("faiss"):
        missing.append("faiss (faiss-cpu)")
    if not (_import_ok("langchain_huggingface") or _import_ok("sentence_transformers")):
        missing.append("langchain_huggingface / sentence_transformers")
    if missing:
        problems.append(
            "Retrieval dependencies missing: "
            + ", ".join(missing)
            + "\n    Fix: pip install -e '.[core]'   (or: pip install -r requirements.txt)"
        )

    # 2. Corpus
    corpus_dir = config.SAMPLE_PAPERS_DIR
    documents = sorted([*corpus_dir.glob("*.pdf"), *corpus_dir.glob("*.txt")])
    if not documents:
        problems.append(
            f"No corpus documents in {corpus_dir}."
            "\n    Fix: python scripts/fetch_corpus.py --sample"
        )
    else:
        notes.append(f"Corpus: {len(documents)} document(s) in {corpus_dir}")
        manifest = corpus_dir / "corpus_manifest.json"
        if not manifest.exists():
            notes.append(
                "WARNING: corpus has no corpus_manifest.json, so its provenance cannot "
                "be recorded. Documents added manually are not traceable."
            )

    # 3. Dataset
    try:
        import benchmarks

        items = benchmarks.load_benchmark(dataset, path=dataset_path, limit=1)
        if not items:
            problems.append(f"Dataset {dataset!r} loaded but contains no questions.")
        else:
            notes.append(f"Dataset: {benchmarks.describe(dataset).name} is loadable")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"Dataset {dataset!r} unavailable: {exc}")

    # 4. Backend
    if require_backend:
        from llm_baseline import BaselineLLM, LLMBackendError

        model_cfg = config.MODEL_CONFIG
        try:
            BaselineLLM().generate("You are a test.", "Reply with the single word: ok")
            notes.append(f"Backend: {model_cfg.backend} reachable")
        except LLMBackendError as exc:
            hint = {
                "ollama": f"Fix: ollama serve && ollama pull {model_cfg.ollama_model_name}",
                "hf_inference": "Fix: set HF_TOKEN in your environment or .env",
                "local": "Fix: pip install -e '.[local]' and ensure sufficient GPU VRAM",
            }.get(model_cfg.backend, "Fix: set LLM_BACKEND to a supported backend")
            problems.append(f"LLM backend {model_cfg.backend!r} unreachable: {exc}\n    {hint}")

    if problems:
        raise PreflightError(
            "Environment is not ready for a reproduction run:\n\n"
            + "\n\n".join(f"  [{i}] {p}" for i, p in enumerate(problems, 1))
            + "\n\nNothing was run and no results were written. This script will not "
            "emit placeholder numbers in place of a real run."
        )
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="starter", help="Benchmark name (default: starter)")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Explicit dataset path (required for bioasq)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap the question count")
    parser.add_argument(
        "--judge", action="store_true", help="Enable LLM-as-judge metrics (extra backend calls)"
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the random seed")
    parser.add_argument("--check", action="store_true", help="Run preflight checks only, then exit")
    parser.add_argument("--no-figures", action="store_true", help="Skip chart generation")
    args = parser.parse_args()

    print("=" * 74)
    print("Healthcare RAG vs. LLM — reproduction run")
    print("=" * 74)

    # ---- 1. Preflight -----------------------------------------------------
    print("\n[1/9] Environment validation")
    try:
        # The backend is probed even under --check: a preflight that skipped it would
        # pass on a machine where the experiment cannot actually run.
        notes = preflight(args.dataset, args.dataset_path, require_backend=True)
    except PreflightError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"      {note}")
    if args.check:
        print("\nPreflight passed. Re-run without --check to execute the experiment.")
        return 0

    # ---- 2. Run identity and determinism ----------------------------------
    run_id = provenance.new_run_id()
    seed = provenance.seed_everything(args.seed)
    paths = config.run_paths(run_id)
    print(f"\n[2/9] Run id: {run_id}  (seed={seed})")

    # ---- 3. Dataset -------------------------------------------------------
    import benchmarks

    print(f"\n[3/9] Loading dataset: {args.dataset}")
    items = benchmarks.load_benchmark(args.dataset, path=args.dataset_path, limit=args.limit)
    spec = benchmarks.describe(args.dataset)
    print(f"      {len(items)} question(s) | licence: {spec.license}")

    # ---- 4. Corpus ingestion ---------------------------------------------
    import json

    from rag_pipeline import RAGPipeline

    print("\n[4/9] Ingesting corpus into FAISS")
    corpus_dir = config.SAMPLE_PAPERS_DIR
    documents = sorted(str(p) for p in [*corpus_dir.glob("*.pdf"), *corpus_dir.glob("*.txt")])
    rag = RAGPipeline()
    rag.ingest_documents(documents)
    print(f"      Indexed {len(documents)} document(s)")

    corpus_manifest_path = corpus_dir / "corpus_manifest.json"
    corpus_fingerprint = None
    corpus_n = len(documents)
    if corpus_manifest_path.exists():
        import hashlib

        corpus_fingerprint = hashlib.sha256(corpus_manifest_path.read_bytes()).hexdigest()
        corpus_n = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))["n_documents"]

    # ---- 5. Paired experiment --------------------------------------------
    from harness import run_paired_experiment

    print(
        f"\n[5/9] Running both arms over {len(items)} question(s)"
        f"{' with LLM judge' if args.judge else ''}"
    )
    outcome = run_paired_experiment(
        items, run_id=run_id, rag=rag, use_llm_judge=args.judge, require_evidence=True
    )
    print(f"      {len(outcome.results)} scored answer(s), {len(outcome.failures)} failure(s)")
    if not outcome.results:
        print("\nERROR: no answers were produced. No results written.", file=sys.stderr)
        return 1

    # ---- 6. Metrics -------------------------------------------------------
    from evaluation import (
        generate_comparison_report,
        generate_evaluation_report,
        results_to_dataframe,
        save_run_metrics,
        write_summary_json,
    )

    print("\n[6/9] Writing metrics")
    save_run_metrics(outcome.results, run_id)
    frame = results_to_dataframe(outcome.results)
    write_summary_json(frame, run_id)

    # ---- 7. Statistics ----------------------------------------------------
    import stats_analysis

    print("\n[7/9] Paired statistical analysis")
    comparisons = stats_analysis.compare_all_metrics(frame, seed=seed)
    stats_analysis.write_statistics_json(comparisons, run_id)
    underpowered = [c.metric for c in comparisons if c.n_valid_pairs and c.underpowered]
    if underpowered:
        print(
            f"      WARNING: {len(underpowered)} metric(s) underpowered at n="
            f"{comparisons[0].n_valid_pairs}. Treat as descriptive only."
        )

    # ---- 8. Reports and figures ------------------------------------------
    print("\n[8/9] Reports")
    generate_comparison_report(frame, run_id)
    generate_evaluation_report(frame, run_id)
    report_path = paths["comparison_report"]
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + stats_analysis.format_statistics_markdown(comparisons))

    if not args.no_figures:
        try:
            import visualize

            charts = visualize.generate_all_charts(run_id)
            print(f"      {len(charts)} chart(s) written")
        except ImportError as exc:
            print(f"      Charts skipped: {exc} (pip install matplotlib)")

    # ---- 9. Manifest ------------------------------------------------------
    print("\n[9/9] Run manifest")
    manifest_notes = list(outcome.notes)
    if not outcome.is_complete:
        manifest_notes.append("INCOMPLETE RUN: not every question produced a row for both arms.")
    if underpowered:
        manifest_notes.append(
            f"{len(underpowered)} metric(s) flagged underpowered; see statistics.json."
        )
    provenance.build_manifest(
        run_id,
        seed=seed,
        # Live configuration read off the objects that actually ran, so the manifest
        # cannot silently record module defaults instead.
        model_config=outcome.model_config,
        embedding_config=outcome.embedding_config,
        chunking_config=outcome.chunking_config,
        retrieval_config=outcome.retrieval_config,
        dataset_name=spec.name,
        dataset_version=args.dataset,
        dataset_num_questions=len(items),
        corpus_id=str(corpus_dir),
        corpus_num_documents=corpus_n,
        corpus_manifest_sha256=corpus_fingerprint,
        use_llm_judge=args.judge,
        judge_model=(
            config.MODEL_CONFIG.ollama_model_name
            if config.MODEL_CONFIG.backend == "ollama"
            else config.MODEL_CONFIG.model_id
        )
        if args.judge
        else None,
        command=" ".join(sys.argv),
        notes=manifest_notes,
    ).write(paths["dir"])

    print("\n" + "=" * 74)
    print(f"Run complete: {paths['dir']}")
    print("=" * 74)
    for name in (
        "manifest.json",
        "metrics.csv",
        "summary.json",
        "statistics.json",
        "comparison_report.md",
        "evaluation_report.md",
    ):
        marker = "✓" if (paths["dir"] / name).exists() else "·"
        print(f"  {marker} {name}")
    if not outcome.is_complete:
        print("\nNOTE: this run is INCOMPLETE. See manifest.json notes.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
