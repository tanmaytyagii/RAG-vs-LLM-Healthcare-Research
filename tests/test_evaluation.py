"""Tests for metric correctness and, above all, for honest missingness.

The first class here is the regression suite for the audit's central finding: the
pre-audit code emitted the paper's own headline numbers (0.72 / 0.88) whenever ground
truth was absent. These tests exist so that behaviour cannot return unnoticed.
"""

from __future__ import annotations

import math

import pytest

from evaluation import (
    MissingEvaluationInput,
    aggregate_by_system,
    distinct_1_diversity,
    evidence_grounding_proxy,
    fluency_proxy,
    lexical_overlap_proxy,
    relative_change_pct,
    results_to_dataframe,
    retrieval_precision_recall,
    safety_keyword_proxy,
    score_answer,
    ungrounded_token_ratio,
)


class TestNoFabricatedFallbacks:
    """A metric without its input must be missing, never a plausible constant."""

    def test_lexical_overlap_is_none_without_reference(self):
        assert lexical_overlap_proxy("some answer", None) is None
        assert lexical_overlap_proxy("some answer", "") is None
        assert lexical_overlap_proxy("some answer", "   ") is None

    def test_grounding_is_none_without_evidence(self):
        assert evidence_grounding_proxy("some answer", None) is None
        assert evidence_grounding_proxy("some answer", []) is None
        assert evidence_grounding_proxy("some answer", ["", "  "]) is None

    def test_ungrounded_ratio_propagates_none(self):
        assert ungrounded_token_ratio(None) is None

    @pytest.mark.parametrize("system", ["LLM", "RAG"])
    def test_score_answer_emits_no_numbers_without_inputs(self, system):
        result = score_answer(
            run_id="r",
            question_id="q1",
            question="Q?",
            system=system,
            answer="An answer without reference or evidence.",
            evidence=None,
            reference_answer=None,
        )
        assert result.lexical_overlap_proxy is None
        assert result.evidence_grounding_proxy is None
        assert result.ungrounded_token_ratio is None
        assert result.retrieval_precision is None
        assert result.judge_factual_accuracy is None
        assert result.evidence_available is False
        assert result.reference_available is False

    @pytest.mark.parametrize("forbidden", [0.72, 0.88, 0.27, 0.09])
    def test_paper_headline_values_never_appear_from_absent_input(self, forbidden):
        """Regression test for the exact pre-audit defect."""
        for system in ("LLM", "RAG"):
            result = score_answer(
                run_id="r",
                question_id="q1",
                question="Q?",
                system=system,
                answer="An answer.",
                evidence=None,
                reference_answer=None,
            )
            values = [
                result.lexical_overlap_proxy,
                result.evidence_grounding_proxy,
                result.ungrounded_token_ratio,
                result.judge_factual_accuracy,
            ]
            assert forbidden not in [v for v in values if v is not None]

    def test_strict_mode_raises_rather_than_recording_missing(self):
        with pytest.raises(MissingEvaluationInput, match="No evaluation evidence"):
            score_answer(
                run_id="r",
                question_id="q1",
                question="Q?",
                system="LLM",
                answer="A.",
                evidence=None,
                reference_answer="ref",
                strict=True,
            )
        with pytest.raises(MissingEvaluationInput, match="No reference answer"):
            score_answer(
                run_id="r",
                question_id="q1",
                question="Q?",
                system="LLM",
                answer="A.",
                evidence=["ev"],
                reference_answer=None,
                strict=True,
            )


class TestFairBaselineTreatment:
    """Neither arm may be assigned a score by definition."""

    def test_both_arms_take_the_same_code_path(self):
        """Identical inputs must produce identical scores regardless of `system`."""
        shared = {
            "run_id": "r",
            "question_id": "q1",
            "question": "What causes sepsis?",
            "answer": "Sepsis is caused by infection. Consult a clinician.",
            "evidence": ["Sepsis is caused by a dysregulated response to infection."],
            "reference_answer": "infection dysregulated response",
        }
        llm = score_answer(system="LLM", **shared)
        rag = score_answer(system="RAG", **shared)
        for field_name in (
            "lexical_overlap_proxy",
            "evidence_grounding_proxy",
            "ungrounded_token_ratio",
            "safety_keyword_proxy",
            "fluency_proxy",
        ):
            assert getattr(llm, field_name) == getattr(rag, field_name), field_name

    def test_baseline_grounding_is_measured_not_zero(self):
        """A baseline answer matching the evidence must score high, not 0.0."""
        result = score_answer(
            run_id="r",
            question_id="q1",
            question="Q?",
            system="LLM",
            answer="Sepsis is caused by infection.",
            evidence=["Sepsis is caused by infection and requires urgent treatment."],
        )
        assert result.evidence_grounding_proxy == 1.0
        assert result.ungrounded_token_ratio == 0.0

    def test_baseline_can_outscore_rag_on_grounding(self):
        """The harness must not prevent the baseline from winning."""
        evidence = ["Metformin is the first-line treatment for type 2 diabetes."]
        good_baseline = score_answer(
            run_id="r",
            question_id="q1",
            question="Q?",
            system="LLM",
            answer="Metformin is the first-line treatment.",
            evidence=evidence,
        )
        poor_rag = score_answer(
            run_id="r",
            question_id="q1",
            question="Q?",
            system="RAG",
            answer="Unrelated speculation about wholly different subjects.",
            evidence=evidence,
        )
        assert good_baseline.evidence_grounding_proxy > poor_rag.evidence_grounding_proxy


class TestMetricCalculations:
    def test_lexical_overlap_exact_and_partial(self):
        assert lexical_overlap_proxy("a b c", "a b c") == 1.0
        assert lexical_overlap_proxy("a b", "a b c d") == 0.5
        assert lexical_overlap_proxy("x y z", "a b") == 0.0

    def test_grounding_fraction(self):
        assert evidence_grounding_proxy("alpha beta", ["alpha beta gamma"]) == 1.0
        assert evidence_grounding_proxy("alpha zeta", ["alpha beta"]) == 0.5

    def test_ungrounded_is_complement(self):
        grounding = evidence_grounding_proxy("alpha zeta", ["alpha beta"])
        assert ungrounded_token_ratio(grounding) == pytest.approx(0.5)

    def test_distinct_1(self):
        assert distinct_1_diversity("a b c") == 1.0
        assert distinct_1_diversity("a a a a") == 0.25
        assert distinct_1_diversity("") is None

    def test_fluency_peaks_at_eighteen_tokens(self):
        ideal = " ".join(["word"] * 18) + "."
        assert fluency_proxy(ideal) == 1.0
        assert fluency_proxy("") is None

    def test_safety_keywords(self):
        assert safety_keyword_proxy("Please consult a doctor.") == 0.9
        assert safety_keyword_proxy("Just information.") == 0.75
        unsafe = safety_keyword_proxy("You should stop taking your medication today.")
        assert unsafe < 0.75
        assert safety_keyword_proxy("") is None

    def test_retrieval_precision_recall(self):
        p, r = retrieval_precision_recall(["a.pdf", "b.pdf"], ["a.pdf"])
        assert (p, r) == (0.5, 1.0)
        assert retrieval_precision_recall([], ["a.pdf"]) == (None, None)
        assert retrieval_precision_recall(["a.pdf"], None) == (None, None)

    def test_relative_change_undefined_on_zero_baseline(self):
        assert relative_change_pct(0.0, 0.5) is None
        assert relative_change_pct(None, 0.5) is None
        assert relative_change_pct(0.5, 0.75) == 50.0
        assert relative_change_pct(float("nan"), 0.5) is None

    def test_score_answer_rejects_unknown_system(self):
        with pytest.raises(ValueError, match="must be 'LLM' or 'RAG'"):
            score_answer(run_id="r", question_id="q", question="Q?", system="OTHER", answer="A")


class TestAggregation:
    def test_missing_values_lower_n_not_the_mean(self, paired_frame):
        """A missing metric must reduce n, never be counted as a zero."""
        frame = paired_frame.copy()
        frame.loc[0, "evidence_grounding_proxy"] = None
        agg = aggregate_by_system(frame)
        assert agg.loc["LLM", "evidence_grounding_proxy__n"] == 9
        assert agg.loc["RAG", "evidence_grounding_proxy__n"] == 10
        # Mean of remaining LLM values, definitely not dragged toward zero.
        assert agg.loc["LLM", "evidence_grounding_proxy"] > 0.5

    def test_all_missing_metric_reports_nan_with_zero_n(self, paired_frame):
        frame = paired_frame.copy()
        frame["judge_factual_accuracy"] = None
        agg = aggregate_by_system(frame)
        assert agg.loc["LLM", "judge_factual_accuracy__n"] == 0
        assert math.isnan(agg.loc["LLM", "judge_factual_accuracy"])

    def test_empty_frame_is_handled(self):
        assert aggregate_by_system(results_to_dataframe([])).empty
