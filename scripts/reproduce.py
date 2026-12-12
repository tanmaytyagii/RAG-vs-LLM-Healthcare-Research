#!/usr/bin/env python3
"""Run, inspect, or regenerate reports for a paired healthcare QA experiment."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmarks
import config
import provenance
from corpus_preprocessing import SECTION_TYPES
from corpus_preprocessing import VERSION as PREPROCESSING_VERSION
from llm_baseline import BaselineLLM, LLMBackendError
from native_output import CONTRACTS, LABEL, SCHEMA, summarize
from research import (
    EXPERIMENTS,
    PROTOCOL_VERSION,
    fingerprint,
    leakage_findings,
    normalize,
    split_overlap,
    text_hash,
)
from run_artifacts import RunArtifacts, atomic_json, read_jsonl


class PreflightError(RuntimeError):
    """Invalid or unavailable experiment prerequisites."""


def validate_snapshot(settings: config.ModelConfig) -> None:
    if settings.backend not in {"ollama", "local", "hf_inference"}:
        raise PreflightError("Unknown generation backend.")
    if not (
        0 <= settings.temperature <= 2
        and 0 < settings.top_p <= 1
        and settings.max_new_tokens > 0
        and settings.repetition_penalty > 0
    ):
        raise PreflightError("Invalid decoding parameters.")
    chunking, retrieval = config.CHUNKING_CONFIG, config.RETRIEVAL_CONFIG
    if (
        not 0 <= chunking.chunk_overlap < chunking.chunk_size
        or not 0 < retrieval.top_k <= 100
        or not 0 <= retrieval.score_threshold <= 1
    ):
        raise PreflightError("Invalid chunk or retrieval settings.")


def corpus_inputs(directory: Path) -> tuple[list[Path], dict | None]:
    documents = sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in {".txt", ".pdf", ".xml", ".nxml"}
    )
    if not documents:
        raise PreflightError(
            f"No corpus documents in {directory}. Fetch or supply an approved corpus."
        )
    if (
        any(
            not path.is_file() or path.is_symlink() or path.stat().st_size > 20 * 1024 * 1024
            for path in documents
        )
        or len(documents) > 500
        or sum(path.stat().st_size for path in documents) > 64 * 1024 * 1024
    ):
        raise PreflightError(
            "Corpus inputs must be regular local files within the size and count limits."
        )
    path = directory / "corpus_manifest.json"
    if not path.exists():
        return documents, None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = manifest["documents"]
    actual = {document.name: fingerprint(document) for document in documents}
    expected = {entry["filename"]: entry["sha256"] for entry in entries}
    if actual != expected or len(entries) != len(expected):
        raise PreflightError("Corpus files do not match the supplied manifest.")
    return documents, manifest


def preflight(dataset: str, dataset_path: Path | None, require_backend: bool = False) -> list[str]:
    """Notebook-compatible offline environment check. Probing requires explicit opt-in."""
    validate_snapshot(config.MODEL_CONFIG)
    items = benchmarks.load_benchmark(dataset, dataset_path)
    dependencies = (
        "langchain_community",
        "langchain_text_splitters",
        "faiss",
        "sentence_transformers",
    )
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise PreflightError(f"Retrieval packages missing: {', '.join(missing)}. Install .[core].")
    documents, _ = corpus_inputs(config.SAMPLE_PAPERS_DIR)
    notes = [f"Validated {len(items)} question(s) and {len(documents)} corpus document(s)."]
    if require_backend:
        BaselineLLM().generate("Return only OK.", "Connectivity probe")
        notes.append("Backend returned a generation probe.")
    return notes


def require_remote_consent(settings: config.ModelConfig, allow_remote: bool) -> None:
    local_host = urlparse(settings.ollama_base_url).hostname
    remote = settings.backend == "hf_inference" or (
        settings.backend == "ollama"
        and local_host not in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
    )
    if remote and not allow_remote:
        raise PreflightError("Remote inference requires --allow-remote.")


def model_details(settings: config.ModelConfig) -> dict:
    details = {
        field.name: getattr(settings, field.name)
        for field in fields(settings)
        if field.name not in {"hf_token", "ollama_base_url"}
    }
    if settings.backend == "hf_inference":
        for key in ("seed", "model_revision", "repetition_penalty"):
            details[key] = None
    return details


def analyze(run_id: str, *, figures: bool, refresh: bool = False) -> None:
    import pandas as pd

    from evaluation import (
        generate_comparison_report,
        generate_evaluation_report,
        write_summary_json,
    )
    from stats_analysis import (
        compare_all_metrics,
        format_statistics_markdown,
        write_statistics_json,
    )

    paths = config.run_paths(run_id)
    manifest = provenance.load_manifest(paths["dir"])
    frame = pd.read_csv(paths["metrics_csv"], dtype={"run_id": str, "question_id": str})
    if not frame.empty and set(frame["run_id"]) != {run_id}:
        raise ValueError("Metrics do not belong to the requested run.")
    checksum_path = paths["dir"] / "artifact_checksums.json"
    if refresh:
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        for name in ("metrics.csv", "manifest.json", "attempts.jsonl"):
            if checksums.get(name) != fingerprint(paths["dir"] / name):
                raise ValueError(f"Input checksum verification failed: {name}")
    details = manifest.get("details", {})
    question_ids = details.get("question_ids")
    ledger = read_jsonl(paths["dir"] / "attempts.jsonl")
    latest = {(event["question_id"], event["arm"]): event for event in ledger}
    expected = {(key, arm) for key in question_ids or () for arm in ("LLM", "RAG")}
    if set(latest) != expected or any(event["run_id"] != run_id for event in ledger):
        raise ValueError("Attempt ledger does not match the manifest.")
    observed = list(zip(frame["question_id"], frame["system"], strict=True))
    completed = {key for key, event in latest.items() if event["status"] == "completed"}
    if len(observed) != len(set(observed)) or set(observed) != completed:
        raise ValueError("Metrics rows do not match completed attempts.")
    native_summary = None
    if details.get("native_contract"):
        if any(event["attempt"] != 1 for event in ledger):
            raise ValueError("Native compliance requires a first-attempt-only ledger.")
        native_summary = summarize(list(latest.values()))
        atomic_json(paths["dir"] / "native_summary.json", native_summary)
    comparisons = compare_all_metrics(
        frame,
        seed=manifest.get("random_seed"),
        question_ids=question_ids,
        primary_metric=details.get("primary_metric"),
        secondary_family=details.get("secondary_family", ()),
    )
    write_summary_json(frame, run_id)
    write_statistics_json(comparisons, run_id)
    generate_comparison_report(frame, run_id)
    generate_evaluation_report(frame, run_id)
    counts: dict[str, int] = {}
    for record in latest.values():
        key = f"{record['arm']} {record['status']}"
        counts[key] = counts.get(key, 0) + 1
    with paths["comparison_report"].open("a", encoding="utf-8") as stream:
        if details.get("fixture"):
            stream.write(
                "\n> **Synthetic test fixture. These outputs are not research evidence.**\n"
            )
        stream.write("\n## Attempt accounting\n\n")
        stream.write(f"Selected questions: {len(question_ids or ())}\n\n")
        for key, count in sorted(counts.items()):
            stream.write(f"- {key}: {count}\n")
        if native_summary:
            stream.write("\n## Native first-attempt outcomes\n\n")
            for arm, summary in native_summary.items():
                stream.write(f"### {arm}\n\n")
                for key, value in summary.items():
                    if key in {"selected", "validation_counts"}:
                        continue
                    count = (
                        f"{value[0]}/{value[1]}" + (" (undefined)" if not value[1] else "")
                        if isinstance(value, list)
                        else str(value)
                    )
                    stream.write(f"- {key.replace('_', ' ')} — {count}\n")
                stream.write("\n")
        stream.write("\n" + format_statistics_markdown(comparisons))
    if figures and not frame.empty:
        try:
            import visualize

            visualize.generate_all_charts(run_id)
        except ImportError:
            print("Figures unavailable. Install the app extra for matplotlib.", file=sys.stderr)
    if refresh:
        for name in (
            "summary.json",
            "statistics.json",
            "comparison_report.md",
            "evaluation_report.md",
            *(("native_summary.json",) if details.get("native_contract") else ()),
        ):
            checksums[name] = fingerprint(paths["dir"] / name)
        for path in paths["plots"].glob("*.png"):
            checksums[path.relative_to(paths["dir"]).as_posix()] = fingerprint(path)
        atomic_json(checksum_path, checksums)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", default="starter", choices=benchmarks.BENCHMARKS)
    cli.add_argument("--dataset-path", type=Path)
    cli.add_argument("--split")
    cli.add_argument("--revision")
    cli.add_argument("--other-split", type=Path, action="append", default=[])
    cli.add_argument("--test-fixture", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--experiment", choices=EXPERIMENTS, default="practical")
    cli.add_argument("--task", choices=("open", "native"), default="open")
    cli.add_argument("--native-contract", choices=CONTRACTS, default=LABEL)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--no-thinking", action="store_true", help="Ask Ollama not to emit thinking")
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--corpus-dir", type=Path, default=config.SAMPLE_PAPERS_DIR)
    cli.add_argument(
        "--preprocessing", choices=("auto", "legacy", "clean", "section"), default="auto"
    )
    cli.add_argument("--exclude-section", action="append", choices=sorted(SECTION_TYPES))
    cli.add_argument("--candidate-k", type=int)
    cli.add_argument("--deduplicate-context", action="store_true")
    cli.add_argument("--context-token-budget", type=int)
    cli.add_argument("--context-tokenizer", type=Path)
    cli.add_argument("--expected-answer-language", choices=("en",))
    cli.add_argument(
        "--run-kind",
        choices=("exploratory", "development", "post_hoc", "output_format"),
        default="exploratory",
    )
    cli.add_argument("--development-plan", type=Path)
    cli.add_argument("--ablation", choices=("A", "B", "C", "D", "L", "S"))
    cli.add_argument("--annotations", type=Path)
    cli.add_argument("--allow-supporting-overlap", action="store_true")
    cli.add_argument(
        "--retain-inputs",
        action="store_true",
        help="Retain prompts, scoring inputs, passage text, and native Ollama provider data when permitted",
    )
    cli.add_argument("--judge", action="store_true")
    cli.add_argument("--judge-model")
    cli.add_argument("--judge-backend", choices=("ollama", "local", "hf_inference"))
    cli.add_argument("--allow-remote", action="store_true")
    cli.add_argument("--no-figures", action="store_true")
    cli.add_argument(
        "--secondary-metric",
        action="append",
        choices=(
            "latency_seconds",
            "total_tokens",
            "lexical_overlap_proxy",
            "evidence_grounding_proxy",
        ),
        default=[],
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        "--validate",
        action="store_true",
        help="Validate dataset and settings without network, models, or a corpus",
    )
    modes.add_argument("--check-environment", action="store_true")
    modes.add_argument(
        "--check-backend",
        action="store_true",
        help="Probe local Ollama metadata without generating an answer",
    )
    modes.add_argument(
        "--probe-generation",
        action="store_true",
        help="Explicitly request a real backend generation probe",
    )
    modes.add_argument("--report", metavar="RUN_ID", help="Regenerate reports from verified inputs")
    modes.add_argument("--inspect", metavar="RUN_ID")
    modes.add_argument("--rescore", metavar="RUN_ID")
    return cli


def execute(args: argparse.Namespace) -> int:
    from harness import run_paired_experiment
    from rag_pipeline import RAGPipeline

    source = benchmarks.benchmark_path(args.dataset, args.dataset_path)
    dataset_digest = fingerprint(source)
    annotation_digest = fingerprint(args.annotations) if args.annotations else None
    all_items = benchmarks.load_benchmark(args.dataset, source)
    if len(set(args.secondary_metric)) != len(args.secondary_metric):
        raise PreflightError("Secondary metrics must be unique.")
    if args.limit is not None and args.limit <= 0:
        raise PreflightError("Question limit must be positive.")
    if args.annotations:
        from annotations import apply_reference_annotations

        apply_reference_annotations(all_items, args.annotations)
    items = all_items[: args.limit]
    split_checks = []
    for other_path in args.other_split:
        other_digest = fingerprint(other_path)
        overlaps = split_overlap(
            items,
            benchmarks.load_benchmark(args.dataset, other_path),
            stable_ids=args.dataset in {"pubmedqa", "bioasq"},
        )
        if fingerprint(other_path) != other_digest:
            raise PreflightError("Comparison split changed during loading.")
        if overlaps:
            raise PreflightError(
                f"Evaluation split overlaps {other_path.name} at {len(overlaps)} question(s)."
            )
        split_checks.append({"file": other_path.name, "sha256": other_digest})
    if fingerprint(source) != dataset_digest or (
        args.annotations and fingerprint(args.annotations) != annotation_digest
    ):
        raise PreflightError("Dataset or annotations changed during loading.")
    if args.task == "native" and (
        args.experiment != "controlled"
        or any(not item.native_label or not item.allowed_labels for item in items)
    ):
        raise PreflightError(
            "Native tasks require controlled mode and labels for all selected items."
        )
    if args.native_contract == SCHEMA and (
        args.task != "native" or config.MODEL_CONFIG.backend != "ollama"
    ):
        raise PreflightError("Schema output requires an Ollama controlled native task.")
    if args.judge and not args.judge_model:
        raise PreflightError("An independent --judge-model is required with --judge.")
    require_remote_consent(config.MODEL_CONFIG, args.allow_remote)
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        raise PreflightError("The seed must fit an unsigned 32-bit integer.")
    seed = provenance.seed_everything(args.seed)
    if args.no_thinking and config.MODEL_CONFIG.backend != "ollama":
        raise PreflightError("--no-thinking applies only to Ollama.")
    settings = replace(
        config.MODEL_CONFIG, seed=seed, ollama_think=False if args.no_thinking else None
    )
    generator = BaselineLLM(settings)
    judge = None
    if args.judge:
        judge_settings = replace(
            settings,
            backend=args.judge_backend or settings.backend,
            temperature=0,
            max_new_tokens=512,
            model_id=args.judge_model,
            ollama_model_name=args.judge_model,
        )
        validate_snapshot(judge_settings)
        require_remote_consent(judge_settings, args.allow_remote)
        judge = BaselineLLM(judge_settings)
        if judge.model_identity == generator.model_identity:
            raise PreflightError("The judge model must differ from the generation model.")
    selected = [item.question_id for item in items]
    if (
        args.candidate_k is not None
        and not config.RETRIEVAL_CONFIG.top_k <= args.candidate_k <= 100
    ):
        raise PreflightError("Candidate depth must be between top-k and 100.")
    if args.context_token_budget is not None and args.context_token_budget < 64:
        raise PreflightError("Context budget must be at least 64 units.")
    if args.context_tokenizer and not args.context_token_budget:
        raise PreflightError("A context tokenizer requires a context budget.")
    if args.run_kind in {"development", "output_format"}:
        if not args.development_plan or not args.ablation:
            raise PreflightError("Development runs require a frozen plan and ablation identifier.")
        plan = json.loads(args.development_plan.read_text(encoding="utf-8"))
        contract_settings = (
            {"native_contract": args.native_contract} if args.run_kind == "output_format" else {}
        )
        if (
            plan["dataset_sha256"] != dataset_digest
            or plan["question_ids"] != selected
            or plan["dataset"] != args.dataset
            or plan["revision"] != args.revision
            or plan["split"] != args.split
            or plan["task"] != args.task
            or plan["experiment"] != args.experiment
            or plan["corpus_manifest_sha256"]
            != fingerprint(args.corpus_dir / "corpus_manifest.json")
            or plan["configurations"].get(args.ablation)
            != {
                "preprocessing": args.preprocessing,
                "candidate_k": args.candidate_k,
                "deduplicate": args.deduplicate_context,
                "context_budget": args.context_token_budget,
                **contract_settings,
            }
        ):
            raise PreflightError("Development run differs from the frozen plan.")
        settings_used = {
            "seed": seed,
            "expected_answer_language": args.expected_answer_language,
            "no_thinking": args.no_thinking,
            "model": settings.ollama_model_name,
            "temperature": settings.temperature,
            "max_new_tokens": settings.max_new_tokens,
            "embedding_revision": config.EMBEDDING_CONFIG.revision,
            "top_k": config.RETRIEVAL_CONFIG.top_k,
            "chunk_size": config.CHUNKING_CONFIG.chunk_size,
            "chunk_overlap": config.CHUNKING_CONFIG.chunk_overlap,
        }
        if args.run_kind == "output_format":
            settings_used.update(
                top_p=settings.top_p, repetition_penalty=settings.repetition_penalty
            )
        if (
            settings.backend != "ollama"
            or settings_used != plan["settings"]
            or args.exclude_section is not None
            or args.context_tokenizer is not None
            or args.annotations is not None
            or args.judge
            or args.allow_supporting_overlap
        ):
            raise PreflightError("Development settings do not match the frozen plan.")
        if args.dataset == "starter" or set(selected) & set(plan["excluded_question_ids"]):
            raise PreflightError("Development set overlaps the historical starter pilot.")
    elif args.development_plan or args.ablation:
        raise PreflightError("A development plan requires --run-kind development.")
    run_id = provenance.new_run_id()
    run = RunArtifacts(
        config.run_paths(run_id)["dir"],
        run_id,
        experiment=args.experiment,
        dataset=args.dataset,
        fixture=args.test_fixture,
    )
    run.plan(selected)
    split = args.split or (
        "test" if args.dataset == "medqa" and args.dataset_path is None else None
    )
    manifest = provenance.build_manifest(
        run_id,
        seed=seed,
        model_config=settings,
        dataset_name=benchmarks.describe(args.dataset).name,
        dataset_version=args.revision,
        dataset_num_questions=len(items),
        use_llm_judge=bool(judge),
        judge_model=args.judge_model,
        corpus_id=str(args.corpus_dir),
        notes=["All analyses from this CLI are exploratory."],
    )
    manifest.details = {
        "configuration_schema_version": 1,
        "retrieval_score_threshold": config.RETRIEVAL_CONFIG.score_threshold,
        "repository": "https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research",
        "protocol_version": PROTOCOL_VERSION,
        "experiment": args.experiment,
        "task": args.task,
        "native_contract": args.native_contract if args.task == "native" else None,
        "retrieval_query_policy": "question-text-v1" if args.task == "native" else "rendered-task",
        "dataset": args.dataset,
        "split": split,
        "fixture": args.test_fixture,
        "run_kind": args.run_kind,
        "ablation": args.ablation,
        "development_plan_sha256": fingerprint(args.development_plan)
        if args.development_plan
        else None,
        "expected_answer_language": args.expected_answer_language,
        "preprocessing_policy": {
            "version": PREPROCESSING_VERSION,
            "mode": args.preprocessing,
            "excluded_sections": (args.exclude_section or config.CHUNKING_CONFIG.excluded_sections),
        },
        "context_policy": {
            "candidate_k": args.candidate_k,
            "deduplicate": args.deduplicate_context,
            "budget": args.context_token_budget,
            "tokenizer_sha256": fingerprint(args.context_tokenizer)
            if args.context_tokenizer
            else None,
        },
        "split_checks": split_checks,
        "dataset_source": benchmarks.describe(args.dataset).homepage or "bundled",
        "dataset_sha256": dataset_digest,
        "annotations_sha256": annotation_digest,
        "question_ids": selected,
        "n_eligible": len(all_items),
        "selection": "file order, then limit",
        "retain_inputs": args.retain_inputs,
        "supporting_overlap_allowed": args.allow_supporting_overlap,
        "retrieval_k": config.RETRIEVAL_CONFIG.top_k,
        "secondary_family": args.secondary_metric,
        "primary_metric": "native_correctness" if args.task == "native" else None,
        "generator_settings": model_details(settings),
        "judge_calibration": "unvalidated" if judge else None,
        "judge_settings": model_details(judge.cfg) if judge else None,
        "prompt_template_sha256": prompt_hash(),
        "token_measurement": "provider counts where available; otherwise tagged approximation",
        "model_revision_verification": "Ollama tags queried where accessible",
        "generator_seed_support": settings.backend in {"local", "ollama"},
    }
    manifest.write(run.directory)
    try:
        documents, corpus_manifest = corpus_inputs(args.corpus_dir)
        rag = RAGPipeline(
            generator=generator,
            chunking_config=replace(
                config.CHUNKING_CONFIG,
                preprocessing=args.preprocessing,
                excluded_sections=tuple(
                    args.exclude_section or config.CHUNKING_CONFIG.excluded_sections
                ),
            ),
            retrieval_config=replace(
                config.RETRIEVAL_CONFIG,
                candidate_k=args.candidate_k,
                deduplicate=args.deduplicate_context,
                context_budget=args.context_token_budget,
                context_tokenizer=str(args.context_tokenizer) if args.context_tokenizer else None,
            ),
        )
        ingest_start = perf_counter()
        chunks = rag.load_and_chunk_documents([str(path) for path in documents])
        manifest.details["ingestion_seconds"] = perf_counter() - ingest_start
        manifest.details["normalized_corpus_text_sha256"] = {
            name: text_hash(normalize(value)) for name, value in rag.document_texts.items()
        }
        manifest.details["corpus_files"] = rag.corpus_files
        manifest.details["corpus_preprocessing"] = rag.preprocessing_records
        if corpus_manifest is not None:
            expected = {
                entry["filename"]: entry["sha256"] for entry in corpus_manifest["documents"]
            }
            actual = {entry["filename"]: entry["sha256"] for entry in rag.corpus_files}
            if expected != actual:
                raise PreflightError("Corpus changed between verification and ingestion.")
            manifest.corpus_manifest_sha256 = fingerprint(args.corpus_dir / "corpus_manifest.json")
            manifest.details["declared_corpus_documents"] = corpus_manifest["documents"]
        manifest.details["chunk_count"] = len(chunks)
        manifest.corpus_num_documents = len(documents)
        failures = leakage_findings(
            rag.document_texts, items, allow_source_overlap=args.allow_supporting_overlap
        )
        if failures:
            manifest.details["contamination_findings"] = failures
            raise PreflightError("Corpus contamination checks failed. See the run manifest.")
        corpus_keys = {record["sha256"] for record in rag.corpus_files}
        corpus_names = {record["filename"]: record["sha256"] for record in rag.corpus_files}
        passage_keys = {chunk.metadata["passage_id"] for chunk in chunks}
        for item in items:
            normalized_judgments = {}
            for key, grade in item.document_judgments.items():
                identity = corpus_names.get(key, key)
                if identity in normalized_judgments and normalized_judgments[identity] != grade:
                    raise PreflightError(f"Conflicting relevance labels for {item.question_id}")
                normalized_judgments[identity] = grade
            item.document_judgments = normalized_judgments
            if (
                set(item.document_judgments) - corpus_keys
                or set(item.passage_judgments) - passage_keys
            ):
                raise PreflightError(f"Out-of-corpus relevance labels for {item.question_id}")
        manifest.details["generator_digest"] = generator.resolved_digest()
        manifest.details["judge_digest"] = judge.resolved_digest() if judge else None
        manifest.details["embedding_revision"] = rag.embed_cfg.revision
        manifest.write(run.directory)
        build_start = perf_counter()
        rag.build_vectorstore(chunks)
        manifest.details["embedding_and_index_seconds"] = perf_counter() - build_start
        manifest.details["index_timings"] = rag.index_timings
        manifest.write(run.directory)
        outcome = run_paired_experiment(
            items,
            run_id=run_id,
            llm=generator,
            rag=rag,
            experiment=args.experiment,
            task=args.task,
            seed=seed,
            artifacts=run,
            judge=judge,
            use_llm_judge=bool(judge),
            retain_inputs=args.retain_inputs,
            native_contract=args.native_contract,
        )
        manifest.details["failures"] = outcome.failures
        manifest.details["n_scored"] = len(outcome.results)
        manifest.notes.extend(outcome.notes)
        manifest.write(run.directory)
        from evaluation import save_run_metrics

        save_run_metrics(outcome.results, run_id)
        analyze(run_id, figures=not args.no_figures)
        run.checksums()
        state = "complete" if outcome.is_complete else "partial" if outcome.results else "failed"
        run.status(state)
        print(f"Run {run_id} {state}: {run.directory}")
        return {"complete": 0, "partial": 2, "failed": 1}[state]
    except (Exception, KeyboardInterrupt) as exc:
        bounded = type(exc).__name__
        run.close_unfinished()
        manifest.details["fatal_error_category"] = bounded
        manifest.write(run.directory)
        run.checksums()
        run.status("aborted" if isinstance(exc, KeyboardInterrupt) else "failed")
        print(f"Run {run_id} stopped ({bounded}). Inspect {run.directory}", file=sys.stderr)
        raise


def prompt_hash() -> dict[str, str]:
    import prompts
    from judge_evaluation import SYSTEM_PROMPT
    from research import CONTROLLED_SYSTEM

    return {
        name: text_hash(value)
        for name, value in {
            "controlled": CONTROLLED_SYSTEM,
            "judge": SYSTEM_PROMPT,
            "baseline_system": prompts.LLM_SYSTEM_PROMPT,
            "baseline_user": prompts.LLM_USER_TEMPLATE,
            "rag_system": prompts.RAG_SYSTEM_PROMPT,
            "rag_user": prompts.RAG_USER_TEMPLATE,
        }.items()
    }


def main() -> int:
    args = parser().parse_args()
    if args.output_dir:
        config.RUNS_DIR = args.output_dir
    try:
        validate_snapshot(config.MODEL_CONFIG)
        if args.inspect or args.report or args.rescore:
            run_id = args.inspect or args.report or args.rescore
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
                raise PreflightError("Invalid run ID.")
            directory = config.run_paths(run_id)["dir"]
            if directory.is_symlink():
                raise PreflightError("Run directory cannot be a symlink.")
            if args.inspect:
                status = json.loads((directory / "run_status.json").read_text(encoding="utf-8"))
                attempts = read_jsonl(directory / "attempts.jsonl")
                print(json.dumps({"run": status, "attempt_events": len(attempts)}, indent=2))
            elif args.rescore:
                from run_artifacts import rescore

                print(rescore(directory))
            else:
                analyze(run_id, figures=not args.no_figures, refresh=True)
            return 0
        if args.check or args.check_environment:
            items = benchmarks.load_benchmark(args.dataset, args.dataset_path, args.limit)
            if args.check_environment:
                required = (
                    "faiss",
                    "langchain_community",
                    "langchain_text_splitters",
                    "sentence_transformers",
                )
                unavailable = [name for name in required if importlib.util.find_spec(name) is None]
                if unavailable:
                    raise PreflightError(f"Install .[core]. Missing: {', '.join(unavailable)}")
                corpus_inputs(args.corpus_dir)
            print(f"Offline validation passed for {len(items)} question(s).")
            return 0
        if args.probe_generation or args.check_backend:
            require_remote_consent(config.MODEL_CONFIG, args.allow_remote)
            generator = BaselineLLM(
                replace(config.MODEL_CONFIG, ollama_think=False) if args.no_thinking else None
            )
            if args.probe_generation:
                generator.generate("Return only OK.", "Connectivity probe")
                print("Backend returned a generation response.")
            elif not generator.resolved_digest():
                raise PreflightError("A configured Ollama model digest could not be verified.")
            else:
                print("Ollama returned a digest for the configured model.")
            return 0
        return execute(args)
    except (PreflightError, benchmarks.BenchmarkError, OSError, ValueError, LLMBackendError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
