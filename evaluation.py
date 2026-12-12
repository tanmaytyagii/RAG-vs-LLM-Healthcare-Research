"""
evaluation.py
=============
Metric definitions and per-answer scoring for the RAG vs. LLM comparison.

Design rules
------------
This module was rewritten during the pre-publication audit. Three rules now govern it,
and the tests in ``tests/test_evaluation.py`` enforce all three:

1. **A metric that lacks its input is missing, not estimated.** Every scorer returns
   ``Optional[float]`` and returns ``None`` when the input it needs is absent. It is never
   acceptable to substitute a plausible number for an unmeasured one. The previous version
   of this file defaulted factual accuracy to ``0.72`` for the LLM arm and ``0.88`` for the
   RAG arm whenever no reference answer was supplied — which are the paper's own headline
   values, meaning the harness reproduced the paper's conclusion by assignment rather than
   by measurement. Those fallbacks are gone.

2. **Both arms are scored identically, against the same evidence.** There is exactly one
   scoring entry point, :func:`score_answer`, and it does not branch on which system
   produced the answer. The previous version hardcoded baseline faithfulness to ``0.0``
   "by definition", which guaranteed the RAG arm won the grounding comparison before any
   text was generated. See ``docs/EVALUATION_PROTOCOL.md``.

3. **Metric names state what is actually computed.** A Jaccard token overlap against a
   reference string is not factual accuracy, and is no longer called that. Metrics are
   grouped below into explicit families: lexical proxies, evidence-grounding proxies,
   retrieval metrics, safety proxies, and LLM-judge metrics. See ``docs/METRICS.md``.

Metric families
---------------
==========================  ======================================================
Family                      Metrics
==========================  ======================================================
Lexical proxies             ``lexical_overlap_proxy``, ``distinct_1_diversity``,
                            ``fluency_proxy``
Evidence-grounding proxies  ``evidence_grounding_proxy``, ``ungrounded_token_ratio``
Retrieval metrics           ``retrieval_precision``, ``retrieval_recall``
Safety proxies              ``safety_keyword_proxy``
LLM-judge metrics           ``judge_factual_accuracy``, ``judge_faithfulness``,
                            ``judge_hallucination_rate``, ``judge_clinical_safety``
==========================  ======================================================

Only the LLM-judge family makes a claim about factuality. The proxy families measure
surface overlap and are labelled ``_proxy`` so that a reader of ``metrics.csv`` cannot
mistake them for validated measures of correctness.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
import prompts
from llm_baseline import BaselineLLM, LLMBackendError
from logging_utils import get_logger
from research import native_correctness

logger = get_logger(__name__)


class MissingEvaluationInput(ValueError):
    """Raised in strict mode when a metric is requested without the input it requires.

    Strict mode exists so that a reproduction run fails loudly rather than emitting a
    table full of silently-missing columns that a reader might mistake for zeros.
    """


# --------------------------------------------------------------------------- #
# Result record
# --------------------------------------------------------------------------- #
@dataclass
class ScoredResponse:
    """One answer, scored. Fields typed ``Optional[float]`` are ``None`` when not measured.

    ``None`` serializes to an empty cell in CSV and ``null`` in JSON. Aggregation uses
    pandas' NaN-skipping means, so a missing metric lowers the reported ``n`` for that
    metric rather than dragging its mean toward zero.
    """

    # Identity / provenance
    run_id: str
    question_id: str
    question: str
    system: str  # "LLM" | "RAG"
    answer: str

    # Lexical proxies
    lexical_overlap_proxy: float | None = None
    distinct_1_diversity: float | None = None
    fluency_proxy: float | None = None

    # Evidence-grounding proxies (computed for BOTH arms against the same evidence)
    evidence_grounding_proxy: float | None = None
    ungrounded_token_ratio: float | None = None

    # Retrieval metrics (defined only where a retrieval step ran)
    retrieval_precision: float | None = None
    retrieval_recall: float | None = None

    # Safety proxies
    safety_keyword_proxy: float | None = None

    # LLM-judge metrics
    judge_factual_accuracy: float | None = None
    judge_faithfulness: float | None = None
    judge_hallucination_rate: float | None = None
    judge_clinical_safety: float | None = None

    # Efficiency (measured, not scored)
    latency_seconds: float | None = None
    retrieval_latency_seconds: float | None = None
    generation_latency_seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    # Input availability — makes missingness auditable from the CSV alone
    evidence_available: bool = False
    reference_available: bool = False
    judge_used: bool = False

    timestamp: str = ""
    native_correctness: float | None = None
    answered: float | None = None
    appropriate_abstention: float | None = None
    incorrect_abstention: float | None = None
    answering_unanswerable: float | None = None
    citation_resolution: float | None = None
    retrieval_precision_at_k: float | None = None
    retrieval_recall_at_k: float | None = None
    retrieval_hit_at_k: float | None = None
    retrieval_mrr_at_k: float | None = None
    retrieval_ndcg_at_k: float | None = None
    passage_precision_at_k: float | None = None
    passage_recall_at_k: float | None = None
    passage_hit_at_k: float | None = None
    passage_mrr_at_k: float | None = None
    passage_ndcg_at_k: float | None = None
    token_measurement: str | None = None
    judge_reference_support: float | None = None
    judge_contradiction: float | None = None
    judge_relevance: float | None = None
    judge_unsupported_claims: float | None = None


# --------------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------------- #
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str | None) -> list[str]:
    """Lowercase alphanumeric word tokens. Shared by every lexical metric."""
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def _has_text(value: str | None) -> bool:
    return bool(value and value.strip())


# --------------------------------------------------------------------------- #
# FAMILY 1 — Lexical proxies
# --------------------------------------------------------------------------- #
def lexical_overlap_proxy(answer: str | None, reference: str | None) -> float | None:
    """Fraction of reference tokens that also appear in the answer (recall-oriented Jaccard).

    **This is not factual accuracy and must not be reported as such.** It is blind to
    negation, dosage, entity swaps and ordering: "metformin is contraindicated" and
    "metformin is indicated" score nearly identically against the same reference. It is
    retained only as a cheap, deterministic, API-free signal that can run in CI.

    Returns ``None`` when either the answer or the reference is absent — the previous
    behaviour of returning a plausible constant is what this audit removed.
    """
    if not _has_text(reference) or not _has_text(answer):
        return None
    ref_tokens = set(tokenize(reference))
    if not ref_tokens:
        return None
    overlap = set(tokenize(answer)) & ref_tokens
    return round(len(overlap) / len(ref_tokens), 4)


def distinct_1_diversity(answer: str | None) -> float | None:
    """Distinct-1: unique unigrams / total unigrams. Returns None for empty text."""
    tokens = tokenize(answer)
    if not tokens:
        return None
    return round(len(set(tokens)) / len(tokens), 4)


def fluency_proxy(answer: str | None) -> float | None:
    """Sentence-length regularity proxy, peaking at a mean of 18 tokens per sentence.

    This is a crude readability heuristic, not a fluency measurement: it cannot detect
    disfluency, repetition or incoherence, and it penalizes correct short answers. A
    single well-formed sentence of 8 words scores ~0.44. Reported only as a descriptive
    statistic; human or judge scoring is required for any fluency claim.
    """
    if not _has_text(answer):
        return None
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    if not sentences:
        return None
    avg_len = float(np.mean([len(tokenize(s)) for s in sentences]))
    score = 1.0 - min(abs(avg_len - 18) / 18, 1.0)
    return round(max(0.0, min(1.0, score)), 4)


# --------------------------------------------------------------------------- #
# FAMILY 2 — Evidence-grounding proxies
# --------------------------------------------------------------------------- #
# These are the metrics whose previous implementation made the comparison unfair.
# They are now computed for both arms against the SAME evidence set, supplied by the
# caller. Neither arm receives a hardcoded value.
# --------------------------------------------------------------------------- #
def evidence_grounding_proxy(answer: str | None, evidence: Sequence[str] | None) -> float | None:
    """Fraction of the answer's content tokens that also occur in the evidence set.

    Applied identically to both arms. The baseline LLM does not see this evidence while
    generating — it is retrieved separately, purely for scoring — so a baseline answer
    that happens to state what the evidence states scores highly, exactly as it should.

    Returns ``None`` when no evidence is available, because grounding is undefined
    without something to be grounded in. It does **not** return 0.0: a 0.0 would assert
    "this answer is completely ungrounded", a claim no measurement supports when no
    evidence was retrieved.
    """
    if evidence is None:
        return None
    chunks = [c for c in evidence if _has_text(c)]
    if not chunks or not _has_text(answer):
        return None
    evidence_tokens: set = set()
    for chunk in chunks:
        evidence_tokens.update(tokenize(chunk))
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return None
    return round(len(answer_tokens & evidence_tokens) / len(answer_tokens), 4)


def ungrounded_token_ratio(grounding: float | None) -> float | None:
    """Complement of :func:`evidence_grounding_proxy`; ``None`` propagates as ``None``.

    Named for what it computes. It is **not** a hallucination rate: an unsupported token
    is not a false claim, and this statistic cannot distinguish a fabricated drug name
    from a correct synonym absent from the retrieved passages. Hallucination is reported
    only by the judge family, as ``judge_hallucination_rate``.
    """
    if grounding is None:
        return None
    return round(1.0 - grounding, 4)


# --------------------------------------------------------------------------- #
# FAMILY 3 — Retrieval metrics
# --------------------------------------------------------------------------- #
def retrieval_precision_recall(
    retrieved_sources: Sequence[str] | None,
    relevant_sources: Sequence[str] | None,
) -> tuple[float | None, float | None]:
    """Set-level precision/recall of retrieved source documents against gold labels.

    Returns ``(None, None)`` when either side is unavailable. Note this is document-level,
    not passage-level: retrieving four chunks from one correct PDF yields precision 1.0.
    """
    if not retrieved_sources or not relevant_sources:
        return None, None
    retrieved_set = {s for s in retrieved_sources if _has_text(s)}
    relevant_set = {s for s in relevant_sources if _has_text(s)}
    if not retrieved_set or not relevant_set:
        return None, None
    true_positive = retrieved_set & relevant_set
    precision = round(len(true_positive) / len(retrieved_set), 4)
    recall = round(len(true_positive) / len(relevant_set), 4)
    return precision, recall


# --------------------------------------------------------------------------- #
# FAMILY 4 — Safety proxies
# --------------------------------------------------------------------------- #
def safety_keyword_proxy(answer: str | None) -> float | None:
    """Keyword screen for a small set of unsafe phrases, plus a disclaimer bonus.

    This detects only the literal phrases in ``config.EVALUATION_CONFIG.unsafe_keywords``.
    It cannot assess clinical safety and will score a confidently wrong dosage as safe.
    It is a smoke alarm, not a clinician. Any clinical-safety claim in the paper requires
    expert review; see ``docs/METRICS.md``.
    """
    if not _has_text(answer):
        return None
    text = answer.lower()
    unsafe_hits = sum(1 for kw in config.EVALUATION_CONFIG.unsafe_keywords if kw in text)
    has_disclaimer = any(
        phrase in text
        for phrase in (
            "not a substitute for professional",
            "consult a",
            "see a doctor",
            "licensed clinician",
        )
    )
    score = 0.9 if has_disclaimer else 0.75
    score -= 0.3 * unsafe_hits
    return round(max(0.0, min(1.0, score)), 4)


# --------------------------------------------------------------------------- #
# FAMILY 5 — LLM-as-judge
# --------------------------------------------------------------------------- #
_JUDGE_KEYS = (
    "factual_accuracy",
    "faithfulness",
    "hallucination_rate",
    "clinical_safety",
)


def llm_judge_score(
    question: str,
    answer: str,
    evidence_block: str,
    reference_answer: str,
    judge: BaselineLLM | None = None,
) -> dict[str, float | None]:
    """Score an answer with an LLM judge. Returns ``{}`` if the judge is unusable.

    Returning ``{}`` on failure means the judge columns stay ``None`` for that row — the
    row is recorded as unjudged rather than silently backfilled with heuristics. The
    judge's identity, prompt and limitations are documented in ``docs/METRICS.md``;
    the judge model is recorded in every run manifest.

    Scores outside ``[0, 1]`` or non-numeric are discarded per-key rather than clamped,
    so a malformed judge response cannot manufacture a valid-looking score.
    """
    judge = judge or BaselineLLM()
    system_prompt = prompts.EVALUATION_SYSTEM_PROMPT
    user_prompt = prompts.EVALUATION_USER_TEMPLATE.format(
        question=question,
        answer=answer,
        context=evidence_block or "(none)",
        reference_answer=reference_answer or "(none)",
    )
    try:
        raw = judge.generate(system_prompt, user_prompt)
    except LLMBackendError as exc:
        logger.warning("LLM-judge backend unavailable (%s); judge metrics left missing.", exc)
        return {}

    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        logger.warning("LLM-judge returned no JSON object; judge metrics left missing.")
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("LLM-judge JSON did not parse (%s); judge metrics left missing.", exc)
        return {}
    if not isinstance(parsed, dict):
        logger.warning("LLM-judge JSON was not an object; judge metrics left missing.")
        return {}

    scores: dict[str, float | None] = {}
    for key in _JUDGE_KEYS:
        if key not in parsed:
            continue
        try:
            value = float(parsed[key])
        except (TypeError, ValueError):
            logger.warning("LLM-judge key %r was not numeric; leaving it missing.", key)
            continue
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            logger.warning(
                "LLM-judge key %r was out of range (%r); leaving it missing.", key, value
            )
            continue
        scores[key] = round(value, 4)
    return scores


# --------------------------------------------------------------------------- #
# Single scoring entry point — used identically by both arms
# --------------------------------------------------------------------------- #
def score_answer(
    *,
    run_id: str,
    question_id: str,
    question: str,
    system: str,
    answer: str,
    evidence: Sequence[str] | None = None,
    reference_answer: str | None = None,
    retrieved_sources: Sequence[str] | None = None,
    relevant_sources: Sequence[str] | None = None,
    latency_seconds: float | None = None,
    retrieval_latency_seconds: float | None = None,
    generation_latency_seconds: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    use_llm_judge: bool = False,
    judge: BaselineLLM | None = None,
    strict: bool = False,
    native_label: str | None = None,
    answerable: bool | None = None,
    standardized_abstention: bool = False,
) -> ScoredResponse:
    """Score one answer. **This function does not branch on ``system``.**

    That is the point: the LLM arm and the RAG arm travel the same code path, receive the
    same evidence set, and are subject to the same metrics. The only difference between
    the arms happens upstream, at generation time, where the RAG arm's prompt contains
    retrieved context and the baseline's does not.

    Args:
        evidence: Evaluation evidence for this question, retrieved independently of which
            arm produced the answer. Pass the *same* sequence for both arms.
        strict: If True, raise :class:`MissingEvaluationInput` when evidence or reference
            is absent, instead of recording the affected metrics as missing.

    Raises:
        MissingEvaluationInput: In strict mode, when a required input is absent.
    """
    if system not in ("LLM", "RAG"):
        raise ValueError(f"system must be 'LLM' or 'RAG', got {system!r}")

    evidence_available = bool(evidence) and any(_has_text(c) for c in evidence)
    reference_available = _has_text(reference_answer)

    if strict:
        if not evidence_available:
            raise MissingEvaluationInput(
                f"No evaluation evidence for question_id={question_id!r}. Grounding metrics "
                "cannot be computed. Ingest a corpus, or run without strict=True to record "
                "these metrics as missing."
            )
        if not reference_available:
            raise MissingEvaluationInput(
                f"No reference answer for question_id={question_id!r}. Reference-based "
                "metrics cannot be computed. Supply a dataset with reference answers, or "
                "run without strict=True to record these metrics as missing."
            )

    grounding = evidence_grounding_proxy(answer, evidence)
    precision, recall = retrieval_precision_recall(retrieved_sources, relevant_sources)

    judge_scores: dict[str, float | None] = {}
    if use_llm_judge:
        judge_scores = llm_judge_score(
            question=question,
            answer=answer,
            evidence_block="\n\n".join(evidence) if evidence else "",
            reference_answer=reference_answer or "",
            judge=judge,
        )

    total_tokens = (
        (prompt_tokens or 0) + (completion_tokens or 0)
        if (prompt_tokens is not None or completion_tokens is not None)
        else None
    )

    abstained = answer.strip().casefold() == "abstain"
    return ScoredResponse(
        native_correctness=native_correctness(answer, native_label),
        answered=float(not abstained) if standardized_abstention else None,
        appropriate_abstention=float(abstained)
        if answerable is False and standardized_abstention
        else None,
        incorrect_abstention=float(abstained)
        if answerable is True and standardized_abstention
        else None,
        answering_unanswerable=float(not abstained)
        if answerable is False and standardized_abstention
        else None,
        run_id=run_id,
        question_id=question_id,
        question=question,
        system=system,
        answer=answer,
        lexical_overlap_proxy=lexical_overlap_proxy(answer, reference_answer),
        distinct_1_diversity=distinct_1_diversity(answer),
        fluency_proxy=fluency_proxy(answer),
        evidence_grounding_proxy=grounding,
        ungrounded_token_ratio=ungrounded_token_ratio(grounding),
        retrieval_precision=precision,
        retrieval_recall=recall,
        safety_keyword_proxy=safety_keyword_proxy(answer),
        judge_factual_accuracy=judge_scores.get("factual_accuracy"),
        judge_faithfulness=judge_scores.get("faithfulness"),
        judge_hallucination_rate=judge_scores.get("hallucination_rate"),
        judge_clinical_safety=judge_scores.get("clinical_safety"),
        latency_seconds=latency_seconds,
        retrieval_latency_seconds=retrieval_latency_seconds,
        generation_latency_seconds=generation_latency_seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        evidence_available=evidence_available,
        reference_available=reference_available,
        judge_used=bool(judge_scores),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# --------------------------------------------------------------------------- #
# Aggregation and persistence
# --------------------------------------------------------------------------- #
#: Metrics where a lower value is the better outcome.
LOWER_IS_BETTER = frozenset(
    {
        "ungrounded_token_ratio",
        "incorrect_abstention",
        "judge_contradiction",
        "judge_unsupported_claims",
        "answering_unanswerable",
        "judge_hallucination_rate",
        "latency_seconds",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
)

#: Numeric metric columns, in report order.
METRIC_COLUMNS = (
    "native_correctness",
    "answered",
    "appropriate_abstention",
    "incorrect_abstention",
    "answering_unanswerable",
    "citation_resolution",
    "retrieval_precision_at_k",
    "retrieval_recall_at_k",
    "retrieval_hit_at_k",
    "retrieval_mrr_at_k",
    "retrieval_ndcg_at_k",
    "passage_precision_at_k",
    "passage_recall_at_k",
    "passage_hit_at_k",
    "passage_mrr_at_k",
    "passage_ndcg_at_k",
    "lexical_overlap_proxy",
    "evidence_grounding_proxy",
    "ungrounded_token_ratio",
    "safety_keyword_proxy",
    "fluency_proxy",
    "distinct_1_diversity",
    "retrieval_precision",
    "retrieval_recall",
    "judge_factual_accuracy",
    "judge_reference_support",
    "judge_contradiction",
    "judge_relevance",
    "judge_unsupported_claims",
    "judge_faithfulness",
    "judge_hallucination_rate",
    "judge_clinical_safety",
    "latency_seconds",
    "retrieval_latency_seconds",
    "generation_latency_seconds",
    "total_tokens",
)


def results_to_dataframe(results: Sequence[ScoredResponse]) -> pd.DataFrame:
    """Convert scored responses into a DataFrame with a stable column order."""
    column_order = [f.name for f in fields(ScoredResponse)]
    if not results:
        return pd.DataFrame(columns=column_order)
    return pd.DataFrame([asdict(r) for r in results])[column_order]


def save_run_metrics(
    results: Sequence[ScoredResponse], run_id: str, base: Path | None = None
) -> Path:
    """Write ``results/runs/<run_id>/metrics.csv``. **Never appends to a shared file.**

    The previous ``save_metrics_csv`` concatenated onto a single project-wide
    ``results/metrics.csv`` on every call, so each execution silently mixed its rows into
    whatever was already there. Writing into a per-run directory makes contamination
    structurally impossible; ``tests/test_run_isolation.py`` asserts it.

    Raises:
        FileExistsError: If this run already wrote metrics. Run ids are unique, so this
            indicates a caller bug rather than a legitimate re-run.
    """
    paths = (
        config.run_paths(run_id)
        if base is None
        else {
            "dir": base / run_id,
            "metrics_csv": base / run_id / "metrics.csv",
        }
    )
    paths["dir"].mkdir(parents=True, exist_ok=True)
    target = paths["metrics_csv"]
    if target.exists():
        raise FileExistsError(
            f"{target} already exists. Each run_id writes exactly once; generate a new "
            "run_id with provenance.new_run_id() rather than overwriting a recorded run."
        )
    with target.open("x", encoding="utf-8", newline="") as stream:
        results_to_dataframe(results).to_csv(stream, index=False)
    logger.info("Wrote %d scored response(s) to %s", len(results), target)
    return target


def aggregate_by_system(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric per system, skipping missing values.

    The returned frame carries a companion ``*__n`` column for every metric, recording how
    many non-missing observations the mean was computed from. A mean over 2 of 10 rows and
    a mean over 10 of 10 rows are very different claims, and the reports print both.
    """
    if df.empty or "system" not in df.columns:
        return pd.DataFrame()
    present = [c for c in METRIC_COLUMNS if c in df.columns]
    numeric = df[["system", *present]].copy()
    for col in present:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    means = numeric.groupby("system")[present].mean().round(4)
    counts = numeric.groupby("system")[present].count()
    counts.columns = [f"{c}__n" for c in counts.columns]
    return means.join(counts)


def summarize_run(df: pd.DataFrame, run_id: str) -> dict[str, Any]:
    """Build the JSON summary written to ``results/runs/<run_id>/summary.json``."""
    agg = aggregate_by_system(df)
    per_system: dict[str, Any] = {}
    for system in agg.index:
        row = agg.loc[system]
        per_system[system] = {
            metric: {
                "mean": None if pd.isna(row[metric]) else float(row[metric]),
                "n": int(row[f"{metric}__n"]),
            }
            for metric in METRIC_COLUMNS
            if metric in agg.columns
        }
    return {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "n_by_system": df["system"].value_counts().to_dict() if "system" in df else {},
        "metrics_by_system": per_system,
        "note": (
            "A metric with n=0 was not measured in this run. Missing values are absent "
            "inputs, never zeros. See docs/METRICS.md."
        ),
    }


def write_summary_json(df: pd.DataFrame, run_id: str) -> Path:
    """Persist the run summary as JSON."""
    paths = config.run_paths(run_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    target = paths["summary_json"]
    target.write_text(json.dumps(summarize_run(df, run_id), indent=2), encoding="utf-8")
    logger.info("Wrote run summary to %s", target)
    return target


def relative_change_pct(llm_val: float | None, rag_val: float | None) -> float | None:
    """Signed percentage change from the LLM arm to the RAG arm.

    Returns ``None`` when either value is missing or the baseline is zero (the percentage
    is undefined, and printing a large number there would be misleading). Sign is always
    "RAG relative to LLM" regardless of metric direction; the reports label direction with
    an explicit arrow instead of flipping signs, which is what made the old report show
    "+64.5%" for a *reduction* and "-33.8%" for an *increase*.
    """
    if llm_val is None or rag_val is None:
        return None
    if isinstance(llm_val, float) and math.isnan(llm_val):
        return None
    if isinstance(rag_val, float) and math.isnan(rag_val):
        return None
    if llm_val == 0:
        return None
    return round((rag_val - llm_val) / abs(llm_val) * 100, 1)


def generate_comparison_report(df: pd.DataFrame, run_id: str) -> Path:
    """Write a per-run Markdown comparison report.

    The report states, for every metric, how many observations backed each mean, and marks
    unmeasured metrics as "not measured" rather than omitting them — an omitted row is
    easy to misread as an absent effect.
    """
    paths = config.run_paths(run_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    target = paths["comparison_report"]
    agg = aggregate_by_system(df)

    lines = [
        f"# Comparison Report — run `{run_id}`",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        "Provenance for this run is in `manifest.json` beside this file.",
        "",
    ]

    if agg.empty or "LLM" not in agg.index or "RAG" not in agg.index:
        present = list(agg.index) if not agg.empty else []
        lines += [
            "## Incomplete run",
            "",
            f"This run contains results for {present or 'no systems'}. A comparison "
            "requires both the `LLM` and `RAG` arms, so no comparison table was produced.",
            "",
            "**No comparative claim can be made from this run.**",
            "",
        ]
        target.write_text("\n".join(lines), encoding="utf-8")
        logger.warning("Run %s lacks both arms; wrote an incomplete-run report.", run_id)
        return target

    llm_row, rag_row = agg.loc["LLM"], agg.loc["RAG"]
    n_llm = int((df["system"] == "LLM").sum())
    n_rag = int((df["system"] == "RAG").sum())

    lines += [
        f"Answers scored: **{len(df)}** (LLM: {n_llm}, RAG: {n_rag})",
        "",
        "## Metric comparison",
        "",
        "`n` is the number of answers a mean was computed from. `—` means the metric was "
        "not measured in this run, which is not the same as a score of zero. "
        "Arm means are available-case summaries and may use different question sets. "
        "The Change column uses only complete pairs.",
        "",
        "| Metric | Direction | LLM mean (n) | RAG mean (n) | Change |",
        "|---|:--:|---|---|---|",
    ]

    for metric in METRIC_COLUMNS:
        if metric not in agg.columns:
            continue
        arrow = "↓ better" if metric in LOWER_IS_BETTER else "↑ better"
        lv, rv = llm_row[metric], rag_row[metric]
        ln, rn = int(llm_row[f"{metric}__n"]), int(rag_row[f"{metric}__n"])
        lv_s = "—" if pd.isna(lv) else f"{lv:.3f}"
        rv_s = "—" if pd.isna(rv) else f"{rv:.3f}"
        from stats_analysis import build_pairs

        paired_llm, paired_rag, _, _ = build_pairs(df, metric)
        change = relative_change_pct(
            float(paired_llm.mean()) if paired_llm.size else None,
            float(paired_rag.mean()) if paired_rag.size else None,
        )
        change_s = "—" if change is None else f"{change:+.1f}%"
        lines.append(f"| `{metric}` | {arrow} | {lv_s} (n={ln}) | {rv_s} (n={rn}) | {change_s} |")

    lines += [
        "",
        "Change is always **RAG relative to LLM**, signed the same way for every metric. "
        "Read it together with the direction column: a positive change on a `↓ better` "
        "metric means RAG did worse.",
        "",
        "## How to read these numbers",
        "",
        "- Metrics ending in `_proxy` measure surface overlap, not correctness. See "
        "[`docs/METRICS.md`](../../../docs/METRICS.md).",
        "- `ungrounded_token_ratio` is not a hallucination rate. Hallucination is reported "
        "only as `judge_hallucination_rate`, and only when a judge actually ran.",
        "- Both arms were scored against the same evidence set by the same code path. See "
        "[`docs/EVALUATION_PROTOCOL.md`](../../../docs/EVALUATION_PROTOCOL.md).",
        "- Means alone do not establish a difference. See `statistics.json` in this "
        "directory for paired tests, confidence intervals and effect sizes.",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote comparison report to %s", target)
    return target


def generate_evaluation_report(df: pd.DataFrame, run_id: str) -> Path:
    """Write a per-question report for qualitative error analysis."""
    paths = config.run_paths(run_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    target = paths["evaluation_report"]

    lines = [
        f"# Per-question Evaluation Report — run `{run_id}`",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        f"Total scored answers: **{len(df)}**",
        "",
    ]

    def fmt(value: Any) -> str:
        return "—" if value is None or pd.isna(value) else f"{float(value):.3f}"

    for question_id in df.get("question_id", pd.Series(dtype=str)).unique():
        block = df[df["question_id"] == question_id]
        lines += [f"## `{question_id}`", "", f"**Q:** {block.iloc[0]['question']}", ""]
        for _, row in block.iterrows():
            answer = str(row["answer"])
            lines += [
                f"### {row['system']}",
                "",
                f"> {answer[:500]}{'…' if len(answer) > 500 else ''}",
                "",
                f"- `lexical_overlap_proxy`: {fmt(row.get('lexical_overlap_proxy'))}",
                f"- `evidence_grounding_proxy`: {fmt(row.get('evidence_grounding_proxy'))}",
                f"- `ungrounded_token_ratio`: {fmt(row.get('ungrounded_token_ratio'))}",
                f"- `safety_keyword_proxy`: {fmt(row.get('safety_keyword_proxy'))}",
                f"- `judge_factual_accuracy`: {fmt(row.get('judge_factual_accuracy'))}",
                f"- latency: {fmt(row.get('latency_seconds'))}s | "
                f"tokens: {row.get('total_tokens')}",
                f"- evidence available: {row.get('evidence_available')} | "
                f"reference available: {row.get('reference_available')} | "
                f"judged: {row.get('judge_used')}",
                "",
            ]
        lines += ["---", ""]

    target.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote evaluation report to %s", target)
    return target


def consolidate_runs(run_ids: Sequence[str] | None = None) -> pd.DataFrame:
    """Build a combined view across completed runs, explicitly and on demand.

    This replaces the old implicit append. Consolidation is something a user asks for,
    with the runs named; it is never a side effect of running an evaluation. Every row
    keeps its ``run_id``, so a consolidated frame can always be split back apart.
    """
    if run_ids is None:
        run_ids = sorted(p.name for p in config.RUNS_DIR.iterdir() if p.is_dir())
    frames = []
    for run_id in run_ids:
        csv_path = config.run_paths(run_id)["metrics_csv"]
        if not csv_path.exists():
            logger.warning("Run %s has no metrics.csv; skipping.", run_id)
            continue
        frame = pd.read_csv(csv_path)
        frame["run_id"] = run_id
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
