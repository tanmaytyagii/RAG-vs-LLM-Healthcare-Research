"""
harness.py
==========
The paired experiment runner: the single place where the two arms are executed and scored.

Protocol
--------
For each question, in this order:

1. **Retrieve evaluation evidence** once, with ``RAGPipeline.retrieve_evidence``. This
   evidence belongs to the *question*, not to either arm.
2. **Baseline arm**: question → LLM → answer. No retrieved text enters the prompt.
3. **RAG arm**: question → retrieval → context injection → LLM → answer.
4. **Score both answers** with the same ``evaluation.score_answer`` call, against the same
   evidence from step 1.

Retrieval is therefore the only difference between the arms at *generation* time, while
*evaluation* is identical for both. The previous implementation instead assigned the
baseline a grounding score of 0.0 without measuring anything, which decided the result in
advance. See ``docs/EVALUATION_PROTOCOL.md``.

Failure behaviour
-----------------
This module never substitutes a value for a failed generation. If a backend call fails,
the affected question is recorded in ``failures`` and contributes no row. A partial run is
reported as partial; it is never padded out to look complete.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from random import Random
from time import perf_counter

import pandas as pd

import config
from context_selection import answer_flags
from evaluation import ScoredResponse, score_answer
from llm_baseline import BaselineLLM, EmptyModelAnswer, LLMBackendError, MalformedModelResponse
from logging_utils import get_logger
from native_output import CONTRACTS, LABEL, SCHEMA, GenerationRequest, generation_request, parse
from rag_pipeline import RAGPipeline, VectorStoreError
from research import EXPERIMENTS, citation_resolution, retrieval_at_k, task_question
from run_artifacts import RunArtifacts, utc_now

logger = get_logger(__name__)


class ExperimentError(RuntimeError):
    """Raised when an experiment cannot run at all (as opposed to one question failing)."""


@dataclass
class QuestionItem:
    """One dataset row, normalized."""

    question_id: str
    question: str
    reference_answer: str | None = None
    relevant_sources: list[str] = field(default_factory=list)
    category: str | None = None
    native_label: str | None = None
    options: dict[str, str] = field(default_factory=dict)
    allowed_labels: tuple[str, ...] = ()
    reference_evidence: list[str] = field(default_factory=list)
    reference_sources: list[str] = field(default_factory=list)
    gold_facts: list[str] = field(default_factory=list)
    answerable: bool | None = None
    metadata: dict = field(default_factory=dict)
    document_judgments: dict[str, int] = field(default_factory=dict)
    passage_judgments: dict[str, int] = field(default_factory=dict)


@dataclass
class ExperimentOutcome:
    """Everything one experiment produced, including what it failed to produce."""

    run_id: str
    results: list[ScoredResponse] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    n_questions_attempted: int = 0
    evidence_available: bool = False
    notes: list[str] = field(default_factory=list)

    # The configuration objects actually used, read off the live instances. These are
    # handed to provenance.build_manifest so the manifest records what ran rather than
    # the module-level defaults, which a caller may have overridden.
    model_config: config.ModelConfig | None = None
    embedding_config: config.EmbeddingConfig | None = None
    chunking_config: config.ChunkingConfig | None = None
    retrieval_config: config.RetrievalConfig | None = None

    @property
    def is_complete(self) -> bool:
        """True only if every attempted question produced a row for both arms."""
        return (
            self.n_questions_attempted > 0
            and not self.failures
            and len(self.results) == 2 * self.n_questions_attempted
        )


def load_dataset(csv_path=None) -> list[QuestionItem]:
    """Load a QA dataset CSV into :class:`QuestionItem` records.

    Expects ``question`` and optionally ``reference_answer``, ``relevant_sources``
    (semicolon- or comma-separated), ``category``, and ``question_id``. A stable
    ``question_id`` is synthesized from the row index when the column is absent, since
    pairing in ``stats_analysis`` depends on it.
    """
    path = csv_path or config.HEALTHCARE_DATASET_CSV
    if not pd.io.common.file_exists(path):
        raise ExperimentError(f"Dataset not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "question" not in frame.columns:
        raise ExperimentError(f"{path} has no 'question' column.")

    items: list[QuestionItem] = []
    seen: set[str] = set()
    for index, row in frame.iterrows():
        raw_sources = row.get("relevant_sources")
        sources: list[str] = []
        if isinstance(raw_sources, str) and raw_sources.strip():
            separator = ";" if ";" in raw_sources else ","
            sources = [s.strip() for s in raw_sources.split(separator) if s.strip()]
        reference = row.get("reference_answer")
        question_id = (row.get("question_id") or f"q{index:04d}").strip()
        question = row["question"]
        if not question_id or question_id in seen or not question.strip():
            raise ExperimentError(f"Invalid or duplicate question at CSV row {index + 2}")
        seen.add(question_id)
        items.append(
            QuestionItem(
                question_id=question_id,
                question=question,
                reference_answer=str(reference)
                if isinstance(reference, str) and reference.strip()
                else None,
                relevant_sources=sources,
                category=row.get("category") or None,
            )
        )
    logger.info("Loaded %d question(s) from %s", len(items), path)
    return items


def run_paired_experiment(
    items: Sequence[QuestionItem],
    *,
    run_id: str,
    llm: BaselineLLM | None = None,
    rag: RAGPipeline | None = None,
    use_llm_judge: bool = False,
    strict: bool = False,
    require_evidence: bool = True,
    experiment: str = "legacy",
    task: str = "open",
    seed: int | None = None,
    artifacts: RunArtifacts | None = None,
    judge: BaselineLLM | None = None,
    retain_inputs: bool = False,
    native_contract: str = LABEL,
) -> ExperimentOutcome:
    """Execute both arms over ``items`` and score them against shared evidence.

    Args:
        run_id: Identifier stamped onto every produced row.
        llm: Baseline generator. Constructed from config when omitted.
        rag: RAG pipeline. Constructed from config when omitted.
        use_llm_judge: Whether to run the LLM-as-judge metric family.
        strict: Propagated to ``score_answer``; raises on missing evaluation inputs.
        require_evidence: If True (default), refuse to start when no vector store is
            loaded. Grounding metrics would be missing for every row, which makes the
            run's central comparison vacuous. Set False only to run a generation-only
            experiment, which is recorded in the outcome notes.

    Raises:
        ExperimentError: If the experiment cannot start.
    """
    if experiment not in (*EXPERIMENTS, "legacy"):
        raise ExperimentError("Unknown experiment mode")
    if task not in ("open", "native") or (task == "native" and experiment != "controlled"):
        raise ExperimentError("Native label tasks require controlled mode")
    if task == "native" and any(not item.native_label for item in items):
        raise ExperimentError("Each selected native-task question must have an official label")
    llm = llm or BaselineLLM()
    rag = rag or RAGPipeline(generator=llm)
    if native_contract not in CONTRACTS or (native_contract != LABEL and task != "native"):
        raise ExperimentError("Unsupported output contract for task")
    if (
        native_contract == SCHEMA
        and getattr(getattr(llm, "cfg", None), "backend", None) != "ollama"
    ):
        raise ExperimentError("Schema output requires the Ollama backend")
    if experiment == "controlled" and getattr(llm, "cfg", None) != getattr(
        rag.generator, "cfg", None
    ):
        raise ExperimentError("Controlled mode requires matching generation settings")
    if use_llm_judge and experiment != "legacy":
        if judge is None or any(
            judge.model_identity == generator.model_identity for generator in (llm, rag.generator)
        ):
            raise ExperimentError("Provide a distinct judge model for an independent evaluation")
    rng = Random(seed if seed is not None else config.EVALUATION_CONFIG.random_seed)
    alternate_order = rng.choice((False, True))
    execution_order = 0

    outcome = ExperimentOutcome(
        run_id=run_id,
        n_questions_attempted=len(items),
        # Captured from the live objects, not from config's singletons.
        model_config=getattr(llm, "cfg", None),
        embedding_config=getattr(rag, "embed_cfg", None),
        chunking_config=getattr(rag, "chunk_cfg", None),
        retrieval_config=getattr(rag, "retrieval_cfg", None),
    )

    evidence_available = False
    try:
        if rag._vectorstore is None:
            rag.load_vectorstore()
        evidence_available = True
    except VectorStoreError as exc:
        if require_evidence:
            raise ExperimentError(
                f"No FAISS vector store available ({exc}). Evidence-grounding metrics "
                "would be missing for every row and the RAG arm could not run at all. "
                "Ingest a corpus first (see scripts/fetch_corpus.py and "
                "docs/REPRODUCIBILITY.md), or pass require_evidence=False to run a "
                "generation-only experiment."
            ) from exc
        outcome.notes.append(
            f"No vector store available ({exc}). RAG arm skipped; grounding metrics "
            "are missing for every row. This run supports no RAG-vs-LLM comparison."
        )
    outcome.evidence_available = evidence_available

    for question_position, item in enumerate(items):
        evidence_texts = item.reference_evidence or None
        if experiment == "legacy" and evidence_available:
            try:
                evidence_texts = [chunk.text for chunk in rag.retrieve_evidence(item.question)]
            except Exception as exc:  # noqa: BLE001
                outcome.failures.append(
                    {
                        "question_id": item.question_id,
                        "stage": "evidence_retrieval",
                        "error": type(exc).__name__,
                    }
                )

        question = task_question(item, task, native_contract)
        order = ("LLM", "RAG")
        if experiment != "legacy" and (question_position % 2 == alternate_order):
            order = order[::-1]
        for arm in order:
            attempt = {"question_id": item.question_id, "arm": arm, "attempt": 1}
            if arm == "RAG" and not evidence_available:
                if artifacts:
                    artifacts.append("attempts", {**attempt, "status": "skipped"})
                continue
            execution_order += 1
            attempt.update(execution_order=execution_order, started_utc=utc_now())
            if artifacts:
                artifacts.append("attempts", {**attempt, "status": "running"})
            stage = "generation"
            response = None
            request = (
                GenerationRequest(native_contract, item.allowed_labels, retain_inputs)
                if task == "native"
                else None
            )
            native_record: dict = {}
            try:
                generator = llm if arm == "LLM" else rag
                with generation_request(request):
                    if arm == "RAG" and request is not None:
                        response = rag.answer(
                            question, controlled=True, retrieval_query=item.question
                        )
                    elif experiment == "controlled":
                        response = generator.answer(question, controlled=True)
                    else:
                        response = generator.answer(question)
                if request is not None:
                    validation, parsed = parse(response.answer, request.labels, native_contract)
                    native_record = {
                        "native_validation": validation,
                        "parsed_label": parsed,
                        "parser_version": native_contract,
                    }
                chunks = getattr(response, "retrieved_chunks", None)
                usage = getattr(response, "usage", None) or {}
                flags = answer_flags(
                    response.answer,
                    expected_language=getattr(
                        getattr(llm, "cfg", None), "expected_answer_language", None
                    ),
                    labels=(),
                    passage_count=len(chunks or ()),
                    finish_reason=usage.get("done_reason"),
                )
                if native_record.get("native_validation") in {"invalid", "abstained"}:
                    flags.append("invalid_native_label")
                if artifacts:
                    artifacts.append(
                        "raw_outputs",
                        {
                            **attempt,
                            **native_record,
                            **(request.artifact() if request else {}),
                            "answer": response.answer,
                            "raw_answer": (
                                response.raw_answer
                                if getattr(response, "raw_answer", None) is not None
                                else response.answer
                            ),
                            "system_prompt_sha256": getattr(response, "system_prompt_sha256", None),
                            "user_prompt_sha256": getattr(response, "user_prompt_sha256", None),
                            "context_sha256": getattr(response, "context_sha256", None),
                            **(
                                {
                                    "system_prompt": getattr(response, "system_prompt", None),
                                    "user_prompt": getattr(response, "user_prompt", None),
                                }
                                if retain_inputs
                                else {}
                            ),
                            "usage": usage or None,
                            "answer_flags": flags,
                            "context_units": getattr(response, "context_units", None),
                            "context_unit": getattr(response, "context_unit", None),
                            "stage_timings": getattr(response, "stage_timings", None),
                            "latency_seconds": response.latency_seconds,
                        },
                    )
                    for decision in getattr(response, "context_decisions", ()):
                        artifacts.append("context_selection", {**attempt, **decision})
                    for rank, chunk in enumerate(chunks or (), 1):
                        record = asdict(chunk)
                        if not retain_inputs:
                            record.pop("text")
                        artifacts.append(
                            "retrieval_records",
                            {
                                **attempt,
                                "rank": rank,
                                "citation": f"Source {rank}",
                                **record,
                            },
                        )
                    if retain_inputs:
                        artifacts.append(
                            "scoring_inputs",
                            {
                                **attempt,
                                "question": item.question,
                                "reference_evidence": evidence_texts,
                                "reference_answer": item.reference_answer,
                                "gold_facts": item.gold_facts,
                                "native_label": item.native_label,
                                "allowed_labels": item.allowed_labels,
                                "answerable": item.answerable,
                                "document_judgments": item.document_judgments,
                                "passage_judgments": item.passage_judgments,
                            },
                        )
                stage = "scoring"
                scoring_started = perf_counter()
                row = score_answer(
                    run_id=run_id,
                    question_id=item.question_id,
                    question=item.question,
                    system=arm,
                    answer=response.answer,
                    evidence=evidence_texts,
                    reference_answer=item.reference_answer,
                    retrieved_sources=getattr(response, "source_list", None),
                    relevant_sources=item.relevant_sources if experiment == "legacy" else None,
                    latency_seconds=response.latency_seconds,
                    retrieval_latency_seconds=getattr(response, "retrieval_latency_seconds", None),
                    generation_latency_seconds=getattr(
                        response, "generation_latency_seconds", response.latency_seconds
                    ),
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    use_llm_judge=use_llm_judge and experiment == "legacy",
                    judge=llm,
                    strict=strict,
                    native_label=None,
                    answerable=item.answerable,
                    standardized_abstention=experiment == "controlled",
                )
                if request is not None:
                    row.native_correctness = float(
                        str(native_record["parsed_label"] or "").casefold()
                        == str(item.native_label).casefold()
                    )
                    native_record["native_correct"] = row.native_correctness
                usage = getattr(response, "usage", None) or {}
                row.token_measurement = usage.get("token_measurement", "character_approximation")
                if chunks is not None and experiment != "legacy":
                    row.citation_resolution = citation_resolution(row.answer, len(chunks))
                    for prefix, identifiers, judgments in (
                        (
                            "retrieval",
                            [chunk.document_id or chunk.source for chunk in chunks],
                            item.document_judgments,
                        ),
                        (
                            "passage",
                            [chunk.passage_id for chunk in chunks if chunk.passage_id],
                            item.passage_judgments,
                        ),
                    ):
                        k = rag.retrieval_cfg.top_k
                        for name, value in retrieval_at_k(identifiers, judgments, k).items():
                            setattr(row, f"{prefix}_{name}", value)
            except (LLMBackendError, VectorStoreError, ValueError) as exc:
                failed_stage = "retrieval" if isinstance(exc, VectorStoreError) else stage
                failure = {
                    "question_id": item.question_id,
                    "stage": f"{arm.lower()}_{failed_stage}",
                    "error": type(exc).__name__,
                }
                outcome.failures.append(failure)
                logger.warning(
                    "Question %s arm %s failed at %s (%s)",
                    item.question_id,
                    arm,
                    failed_stage,
                    type(exc).__name__,
                )
                if request is not None and isinstance(exc, EmptyModelAnswer):
                    native_record = {
                        "native_validation": "empty",
                        "parsed_label": None,
                        "parser_version": native_contract,
                    }
                if artifacts:
                    provider = request.artifact() if request else {}
                    if isinstance(exc, EmptyModelAnswer) or (provider and response is None):
                        artifacts.append(
                            "raw_outputs",
                            {
                                **attempt,
                                **native_record,
                                **provider,
                                "answer": exc.raw_answer
                                if isinstance(exc, EmptyModelAnswer)
                                else None,
                                "answer_flags": ["empty_answer"]
                                if isinstance(exc, EmptyModelAnswer)
                                else [],
                                "status": "no_answer"
                                if isinstance(exc, EmptyModelAnswer)
                                else "provider_schema",
                            },
                        )
                    for decision in getattr(exc, "context_decisions", ()):
                        artifacts.append("context_selection", {**attempt, **decision})
                    artifacts.append(
                        "attempts",
                        {
                            **attempt,
                            **{k: v for k, v in native_record.items() if k != "native_correct"},
                            "ended_utc": utc_now(),
                            "status": "unscorable"
                            if stage == "scoring" or isinstance(exc, EmptyModelAnswer)
                            else "failed",
                            "error_category": type(exc).__name__,
                            "failure_origin": (
                                "no_answer"
                                if isinstance(exc, EmptyModelAnswer)
                                else "provider_schema"
                                if isinstance(exc, MalformedModelResponse)
                                else "artifact_or_scoring"
                                if stage == "scoring"
                                else "execution"
                            ),
                            "failed_stage": failed_stage,
                            "generation_outcome": (
                                "empty_answer"
                                if isinstance(exc, EmptyModelAnswer)
                                else "completed"
                                if response
                                else "unavailable"
                            ),
                            "retrieval_outcome": (
                                "failed"
                                if failed_stage == "retrieval"
                                else "completed"
                                if arm == "RAG" and response
                                else None
                            ),
                            "scoring_outcome": "failed" if stage == "scoring" else None,
                        },
                    )
                continue
            outcome.results.append(row)
            if artifacts:
                artifacts.append(
                    "attempts",
                    {
                        **attempt,
                        **native_record,
                        "ended_utc": utc_now(),
                        "status": "completed",
                        "answer_flags": flags,
                        "generation_outcome": "completed",
                        "retrieval_outcome": "completed" if arm == "RAG" else None,
                        "scoring_outcome": "completed",
                        "scoring_seconds": perf_counter() - scoring_started,
                    },
                )
    if use_llm_judge and experiment != "legacy" and judge is not None:
        from judge_evaluation import evaluate_judge

        evaluate_judge(
            outcome.results, items, judge, rng=rng, artifacts=artifacts, retain_inputs=retain_inputs
        )
    if outcome.failures:
        outcome.notes.append(f"{len(outcome.failures)} recorded stage failure(s).")
    return outcome
