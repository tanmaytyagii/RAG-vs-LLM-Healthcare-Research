"""Tests for the paired statistical analysis, validated against scipy where possible."""

from __future__ import annotations

import numpy as np
import pytest

from stats_analysis import (
    ADEQUATELY_POWERED_PAIRS,
    MIN_PAIRS_FOR_TEST,
    build_pairs,
    cohens_dz,
    compare_metric,
    format_statistics_markdown,
    paired_bootstrap_ci,
    rank_biserial_correlation,
    wilcoxon_signed_rank,
)


class TestPairing:
    def test_pairs_align_by_question(self, paired_frame):
        llm, rag, ids, dropped = build_pairs(paired_frame, "evidence_grounding_proxy")
        assert llm.size == rag.size == 10
        assert dropped == 0
        assert np.allclose(rag - llm, 0.20)

    def test_incomplete_pairs_are_dropped_not_imputed(self, paired_frame):
        frame = paired_frame.copy()
        frame.loc[frame.index[0], "evidence_grounding_proxy"] = None
        llm, rag, ids, dropped = build_pairs(frame, "evidence_grounding_proxy")
        assert llm.size == 9
        assert dropped == 1

    def test_missing_column_raises(self, paired_frame):
        with pytest.raises(KeyError):
            build_pairs(paired_frame, "no_such_metric")


class TestBootstrapCI:
    def test_ci_brackets_a_known_constant_difference(self):
        llm = np.linspace(0.5, 0.6, 30)
        rag = llm + 0.2
        lower, upper = paired_bootstrap_ci(llm, rag, resamples=2000, seed=42)
        assert lower == pytest.approx(0.2, abs=1e-6)
        assert upper == pytest.approx(0.2, abs=1e-6)

    def test_ci_is_reproducible_under_a_seed(self):
        rng = np.random.default_rng(0)
        llm, rag = rng.normal(0.5, 0.1, 40), rng.normal(0.7, 0.1, 40)
        first = paired_bootstrap_ci(llm, rag, resamples=1000, seed=123)
        second = paired_bootstrap_ci(llm, rag, resamples=1000, seed=123)
        assert first == second

    def test_different_seeds_give_different_intervals(self):
        rng = np.random.default_rng(0)
        llm, rag = rng.normal(0.5, 0.2, 40), rng.normal(0.6, 0.2, 40)
        assert paired_bootstrap_ci(llm, rag, resamples=1000, seed=1) != paired_bootstrap_ci(
            llm, rag, resamples=1000, seed=2
        )

    def test_ci_spans_zero_when_there_is_no_effect(self):
        rng = np.random.default_rng(7)
        values = rng.normal(0.5, 0.1, 50)
        lower, upper = paired_bootstrap_ci(
            values, values + rng.normal(0, 0.01, 50), resamples=2000, seed=42
        )
        assert lower < 0 < upper

    def test_too_few_pairs_returns_none(self):
        assert paired_bootstrap_ci([0.5], [0.7]) == (None, None)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], [0.3])


class TestWilcoxon:
    def test_matches_scipy_directly(self):
        scipy_stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(3)
        llm, rag = rng.normal(0.5, 0.1, 25), rng.normal(0.7, 0.1, 25)
        ours = wilcoxon_signed_rank(llm, rag)
        theirs = scipy_stats.wilcoxon(rag, llm, zero_method="wilcox", alternative="two-sided")
        assert ours["statistic"] == pytest.approx(float(theirs.statistic))
        assert ours["p_value"] == pytest.approx(float(theirs.pvalue))

    def test_detects_a_consistent_difference(self):
        llm = np.linspace(0.40, 0.60, 25)
        result = wilcoxon_signed_rank(llm, llm + 0.15)
        assert result["p_value"] < 0.05

    def test_all_zero_differences_runs_no_test(self):
        values = np.full(10, 0.5)
        result = wilcoxon_signed_rank(values, values)
        assert result["p_value"] is None
        assert result["n_zero_differences"] == 10
        assert "exactly zero" in result["notes"][0]

    def test_ties_are_counted_and_reported(self):
        llm = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        rag = np.array([0.5, 0.5, 0.7, 0.8, 0.9, 0.6, 0.75, 0.85])
        result = wilcoxon_signed_rank(llm, rag)
        assert result["n_zero_differences"] == 2
        assert any("discarded" in n for n in result["notes"])

    def test_refuses_to_test_below_minimum_pairs(self):
        llm = np.linspace(0.4, 0.5, MIN_PAIRS_FOR_TEST - 1)
        result = wilcoxon_signed_rank(llm, llm + 0.1)
        assert result["p_value"] is None
        assert "below the minimum" in result["notes"][0]

    def test_empty_input_runs_no_test(self):
        result = wilcoxon_signed_rank([], [])
        assert result["p_value"] is None


class TestEffectSize:
    def test_cohens_dz_sign_and_magnitude(self):
        """Differences must genuinely vary; a constant shift has an undefined d_z
        (see TestDegenerateVariance), so noise is added to the shift here."""
        rng = np.random.default_rng(11)
        llm = rng.normal(0.5, 0.05, 30)
        noise = rng.normal(0, 0.02, 30)
        assert cohens_dz(llm, llm + 0.1 + noise) > 0
        assert cohens_dz(llm, llm - 0.1 + noise) < 0

    def test_cohens_dz_none_on_zero_variance(self):
        values = np.full(10, 0.5)
        assert cohens_dz(values, values) is None

    def test_cohens_dz_none_below_two_pairs(self):
        assert cohens_dz([0.5], [0.7]) is None

    def test_rank_biserial_is_plus_one_when_rag_always_wins(self):
        llm = np.linspace(0.1, 0.5, 12)
        assert rank_biserial_correlation(llm, llm + 0.1) == 1.0

    def test_rank_biserial_is_minus_one_when_llm_always_wins(self):
        llm = np.linspace(0.1, 0.5, 12)
        assert rank_biserial_correlation(llm, llm - 0.1) == -1.0

    def test_rank_biserial_none_when_all_tied(self):
        values = np.full(8, 0.5)
        assert rank_biserial_correlation(values, values) is None


class TestCompareMetric:
    def test_end_to_end_on_a_clean_paired_frame(self, paired_frame):
        result = compare_metric(paired_frame, "evidence_grounding_proxy", seed=42)
        assert result.n_valid_pairs == 10
        assert result.mean_difference == pytest.approx(0.20, abs=1e-6)
        assert result.direction == "RAG higher"
        assert result.test_performed is True

    def test_ten_questions_are_flagged_underpowered(self, paired_frame):
        """The bundled starter dataset must never be presented as adequately powered."""
        result = compare_metric(paired_frame, "evidence_grounding_proxy", seed=42)
        assert result.n_valid_pairs < ADEQUATELY_POWERED_PAIRS
        assert result.underpowered is True
        assert any("UNDERPOWERED" in note for note in result.notes)

    def test_all_missing_metric_computes_nothing(self, paired_frame):
        frame = paired_frame.copy()
        frame["judge_factual_accuracy"] = None
        result = compare_metric(frame, "judge_factual_accuracy")
        assert result.n_valid_pairs == 0
        assert result.mean_difference is None
        assert result.wilcoxon_p_value is None
        assert result.direction is None

    def test_dropped_questions_are_reported(self, paired_frame):
        frame = paired_frame.copy()
        frame.loc[frame.index[0], "evidence_grounding_proxy"] = None
        result = compare_metric(frame, "evidence_grounding_proxy")
        assert result.n_dropped_incomplete == 1
        assert any("not imputed" in note for note in result.notes)


class TestDegenerateVariance:
    """Regression: a constant paired difference must not yield a huge effect size.

    Found by the end-to-end smoke evaluation, where mocked generation produced an
    identical difference on every question. `np.std` returned ~1e-17 rather than exactly
    0, so the `sd == 0` guard missed it and d_z came out as +4.9e15.
    """

    def test_constant_difference_yields_no_dz(self):
        llm = np.full(12, 0.5)
        rag = llm + 0.2857142857142857
        assert cohens_dz(llm, rag) is None

    def test_float_noise_does_not_inflate_dz(self):
        """Differences equal to ~1e-17 in the last bits must still count as constant."""
        llm = np.array([0.5000000000000001, 0.5, 0.4999999999999999] * 4)
        rag = llm + 0.2
        result = cohens_dz(llm, rag)
        assert result is None or abs(result) < 1e6

    def test_genuine_variance_still_produces_dz(self):
        rng = np.random.default_rng(5)
        llm = rng.normal(0.5, 0.1, 20)
        rag = llm + rng.normal(0.2, 0.05, 20)
        value = cohens_dz(llm, rag)
        assert value is not None and 0 < abs(value) < 100

    def test_omission_reason_is_recorded(self, paired_frame):
        """paired_frame has a constant +0.20 difference on every question."""
        result = compare_metric(paired_frame, "evidence_grounding_proxy", seed=42)
        assert result.cohens_dz is None
        assert any("undefined" in note for note in result.notes)
        # The distribution-free effect size is unaffected and still reported.
        assert result.rank_biserial_r == 1.0


class TestDuplicatePairGuard:
    """Regression: duplicate (question_id, system) rows must not be silently collapsed.

    `pivot_table(aggfunc="first")` kept one value and dropped the rest. Stacking runs
    with `evaluation.consolidate_runs()` produces exactly this shape, so a user pooling
    runs would have received numbers computed from an arbitrary subset.
    """

    def _frame(self, rows):
        import pandas as pd

        return pd.DataFrame(rows)

    def test_duplicates_raise_rather_than_discard(self):
        frame = self._frame(
            [
                {"run_id": "A", "question_id": "q1", "system": "LLM", "m": 0.1},
                {"run_id": "B", "question_id": "q1", "system": "LLM", "m": 0.9},
                {"run_id": "A", "question_id": "q1", "system": "RAG", "m": 0.5},
                {"run_id": "B", "question_id": "q1", "system": "RAG", "m": 0.6},
            ]
        )
        with pytest.raises(ValueError, match="silently discard data"):
            build_pairs(frame, "m")

    def test_error_names_the_multi_run_cause(self):
        frame = self._frame(
            [
                {"run_id": "A", "question_id": "q1", "system": "LLM", "m": 0.1},
                {"run_id": "B", "question_id": "q1", "system": "LLM", "m": 0.9},
            ]
        )
        with pytest.raises(ValueError, match="spans 2 run"):
            build_pairs(frame, "m")

    def test_single_run_frame_is_unaffected(self, paired_frame):
        llm, rag, _ids, dropped = build_pairs(paired_frame, "evidence_grounding_proxy")
        assert llm.size == 10 and dropped == 0

    def test_compare_metric_propagates_the_refusal(self):
        frame = self._frame(
            [
                {"run_id": "A", "question_id": "q1", "system": "LLM", "m": 0.1},
                {"run_id": "B", "question_id": "q1", "system": "LLM", "m": 0.9},
                {"run_id": "A", "question_id": "q1", "system": "RAG", "m": 0.5},
            ]
        )
        with pytest.raises(ValueError):
            compare_metric(frame, "m")


class TestSmallSampleEffectSize:
    """A large effect size beside `not run` must be unmistakably marked descriptive.

    At n=2 Cohen's d_z can exceed 3 while no inferential test is possible. The value is
    mathematically correct and is deliberately not suppressed — suppressing valid
    mathematics hides information. What matters is that it cannot be read as evidence.
    """

    def _two_pair_frame(self):
        import pandas as pd

        return pd.DataFrame(
            [
                {"question_id": "q1", "system": "LLM", "m": 0.50},
                {"question_id": "q1", "system": "RAG", "m": 0.70},
                {"question_id": "q2", "system": "LLM", "m": 0.60},
                {"question_id": "q2", "system": "RAG", "m": 0.90},
            ]
        )

    def test_effect_size_is_still_computed(self):
        """The mathematics is preserved, not suppressed."""
        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        assert result.n_valid_pairs == 2
        assert result.cohens_dz is not None and result.cohens_dz > 3
        assert result.rank_biserial_r == 1.0

    def test_no_inferential_test_is_claimed(self):
        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        assert result.wilcoxon_p_value is None
        assert result.test_performed is False

    def test_result_carries_all_four_interpretation_fields(self):
        """n, effect size, test availability and power status must all be present."""
        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        assert result.n_valid_pairs == 2
        assert result.cohens_dz is not None
        assert result.test_performed is False
        assert result.underpowered is True
        assert result.effect_size_descriptive_only is True

    def test_descriptive_only_is_explained_in_notes(self):
        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        assert any("DESCRIPTIVE ONLY" in note for note in result.notes)
        assert any("not evidence of a large effect" in note for note in result.notes)

    def test_markdown_marks_the_effect_size_and_explains_the_mark(self):
        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        markdown = format_statistics_markdown([result])
        assert "+3.535 †" in markdown
        assert "† **Descriptive only.**" in markdown
        assert "not run" in markdown

    def test_adequately_powered_result_is_not_marked(self):
        """The dagger must not appear where a test actually ran."""
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(3)
        rows = []
        for i in range(25):
            base = float(rng.normal(0.5, 0.1))
            rows.append({"question_id": f"q{i}", "system": "LLM", "m": base})
            rows.append(
                {"question_id": f"q{i}", "system": "RAG", "m": base + float(rng.normal(0.2, 0.05))}
            )
        result = compare_metric(pd.DataFrame(rows), "m", seed=42)
        assert result.test_performed is True
        assert result.effect_size_descriptive_only is False
        assert "†" not in format_statistics_markdown([result])

    def test_json_payload_documents_the_flag(self, isolated_runs_dir):
        import json

        from provenance import new_run_id
        from stats_analysis import write_statistics_json

        result = compare_metric(self._two_pair_frame(), "m", seed=42)
        run_id = new_run_id()
        payload = json.loads(write_statistics_json([result], run_id).read_text(encoding="utf-8"))
        assert payload["comparisons"][0]["effect_size_descriptive_only"] is True
        assert "descriptive_only" in payload["interpretation_note"]
