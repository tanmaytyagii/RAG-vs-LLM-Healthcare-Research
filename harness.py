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
from dataclasses import dataclass, field

import pandas as pd

import config
from evaluation import ScoredResponse, score_answer
from llm_baseline import BaselineLLM, LLMBackendError
from logging_utils import get_logger
from rag_pipeline import RAGPipeline, VectorStoreError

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
    frame = pd.read_csv(path)
    if "question" not in frame.columns:
        raise ExperimentError(f"{path} has no 'question' column.")

    items: list[QuestionItem] = []
    for index, row in frame.iterrows():
        raw_sources = row.get("relevant_sources")
        sources: list[str] = []
        if isinstance(raw_sources, str) and raw_sources.strip():
            separator = ";" if ";" in raw_sources else ","
            sources = [s.strip() for s in raw_sources.split(separator) if s.strip()]
        reference = row.get("reference_answer")
        items.append(
            QuestionItem(
                question_id=str(row.get("question_id") or f"q{index:04d}"),
                question=str(row["question"]),
                reference_answer=str(reference)
                if isinstance(reference, str) and reference.strip()
                else None,
                relevant_sources=sources,
                category=str(row["category"]) if "category" in frame.columns else None,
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
    llm = llm or BaselineLLM()
    rag = rag or RAGPipeline()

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

    for item in items:
        # 1. Shared evaluation evidence, retrieved once per question.
        evidence_texts: list[str] | None = None
        if evidence_available:
            try:
                evidence_texts = [c.text for c in rag.retrieve_evidence(item.question)]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Evidence retrieval failed for %s: %s", item.question_id, exc)
                outcome.failures.append(
                    {
                        "question_id": item.question_id,
                        "stage": "evidence_retrieval",
                        "error": str(exc),
                    }
                )

        # 2. Baseline arm — generated WITHOUT the evidence above.
        try:
            llm_response = llm.answer(item.question)
            outcome.results.append(
                score_answer(
                    run_id=run_id,
                    question_id=item.question_id,
                    question=item.question,
                    system="LLM",
                    answer=llm_response.answer,
                    evidence=evidence_texts,
                    reference_answer=item.reference_answer,
                    retrieved_sources=None,  # the baseline performs no retrieval
                    relevant_sources=item.relevant_sources or None,
                    latency_seconds=llm_response.latency_seconds,
                    generation_latency_seconds=llm_response.latency_seconds,
                    prompt_tokens=llm_response.prompt_tokens,
                    completion_tokens=llm_response.completion_tokens,
                    use_llm_judge=use_llm_judge,
                    judge=llm,
                    strict=strict,
                )
            )
        except LLMBackendError as exc:
            logger.warning("LLM arm failed for %s: %s", item.question_id, exc)
            outcome.failures.append(
                {"question_id": item.question_id, "stage": "llm_generation", "error": str(exc)}
            )

        # 3. RAG arm — generated WITH retrieved context.
        if not evidence_available:
            continue
        try:
            rag_response = rag.answer(item.question)
            outcome.results.append(
                score_answer(
                    run_id=run_id,
                    question_id=item.question_id,
                    question=item.question,
                    system="RAG",
                    answer=rag_response.answer,
                    evidence=evidence_texts,  # identical to the baseline's
                    reference_answer=item.reference_answer,
                    retrieved_sources=rag_response.source_list,
                    relevant_sources=item.relevant_sources or None,
                    latency_seconds=rag_response.latency_seconds,
                    retrieval_latency_seconds=rag_response.retrieval_latency_seconds,
                    generation_latency_seconds=rag_response.generation_latency_seconds,
                    prompt_tokens=rag_response.prompt_tokens,
                    completion_tokens=rag_response.completion_tokens,
                    use_llm_judge=use_llm_judge,
                    judge=llm,
                    strict=strict,
                )
            )
        except LLMBackendError as exc:
            logger.warning("RAG arm failed for %s: %s", item.question_id, exc)
            outcome.failures.append(
                {"question_id": item.question_id, "stage": "rag_generation", "error": str(exc)}
            )

    if outcome.failures:
        outcome.notes.append(
            f"{len(outcome.failures)} generation failure(s). Affected questions produced "
            "no row and were not substituted with any value."
        )
    logger.info(
        "Run %s: %d scored row(s), %d failure(s) across %d question(s).",
        run_id,
        len(outcome.results),
        len(outcome.failures),
        len(items),
    )
    return outcome
