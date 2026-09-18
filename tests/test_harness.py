"""Tests for the paired experiment harness and the public generator API.

These tests use FakeLLM and a stub retriever, so the suite needs no API key, no model
download and no network access — a hard requirement for CI.
"""

from __future__ import annotations

import pytest

from harness import ExperimentError, QuestionItem, load_dataset, run_paired_experiment
from rag_pipeline import RAGResponse, RetrievedChunk
from tests.conftest import FakeLLM


class StubRAG:
    """Minimal RAGPipeline stand-in with a controllable evidence set."""

    def __init__(self, evidence_texts=None, generator=None, fail=False):
        self._vectorstore = object()  # pretend an index is loaded
        self.evidence_texts = evidence_texts or [
            "Sepsis presents with fever, tachycardia and confusion.",
            "Early antibiotics reduce sepsis mortality.",
        ]
        self.generator = generator or FakeLLM()
        self.fail = fail
        self.evidence_calls = 0

    def load_vectorstore(self):
        return None

    def retrieve_evidence(self, question: str):
        self.evidence_calls += 1
        return [
            RetrievedChunk(text=t, source="guideline.pdf", page=1, score=0.9)
            for t in self.evidence_texts
        ]

    def answer(self, question: str) -> RAGResponse:
        from llm_baseline import LLMBackendError

        if self.fail:
            raise LLMBackendError("simulated RAG failure")
        text = self.generator.generate("rag system", f"CONTEXT ... QUESTION: {question}")
        return RAGResponse(
            question=question,
            answer=text,
            retrieved_chunks=[
                RetrievedChunk(text=t, source="guideline.pdf", page=1, score=0.9)
                for t in self.evidence_texts
            ],
            latency_seconds=2.0,
            retrieval_latency_seconds=0.4,
            generation_latency_seconds=1.6,
            prompt_tokens=300,
            completion_tokens=50,
        )


@pytest.fixture
def items():
    return [
        QuestionItem(
            "q0",
            "What are the signs of sepsis?",
            reference_answer="fever tachycardia confusion",
            relevant_sources=["guideline.pdf"],
        ),
        QuestionItem(
            "q1",
            "How is sepsis treated?",
            reference_answer="early antibiotics fluids",
            relevant_sources=["guideline.pdf"],
        ),
    ]


class TestFairExecution:
    def test_both_arms_produce_a_row_per_question(self, items):
        outcome = run_paired_experiment(items, run_id="r", llm=FakeLLM(), rag=StubRAG())
        assert len(outcome.results) == 4
        assert {r.system for r in outcome.results} == {"LLM", "RAG"}
        assert outcome.is_complete

    def test_evidence_retrieved_once_per_question_and_shared(self, items):
        rag = StubRAG()
        outcome = run_paired_experiment(items, run_id="r", llm=FakeLLM(), rag=rag)
        assert rag.evidence_calls == len(items)
        for question_id in ("q0", "q1"):
            rows = [r for r in outcome.results if r.question_id == question_id]
            assert all(r.evidence_available for r in rows)

    def test_baseline_prompt_never_contains_retrieved_evidence(self, items):
        """The defining property of the baseline arm."""
        llm = FakeLLM()
        run_paired_experiment(items, run_id="r", llm=llm, rag=StubRAG())
        for call in llm.calls:
            assert "Sepsis presents with fever" not in call["user"]
            assert "CONTEXT" not in call["user"]

    def test_baseline_is_scored_on_grounding_not_assigned_zero(self, items):
        """Regression: the pre-audit harness hardcoded baseline grounding to 0.0."""
        llm = FakeLLM(responses=["Sepsis presents with fever, tachycardia and confusion."])
        outcome = run_paired_experiment(items, run_id="r", llm=llm, rag=StubRAG())
        baseline_rows = [r for r in outcome.results if r.system == "LLM"]
        assert all(r.evidence_grounding_proxy is not None for r in baseline_rows)
        assert all(r.evidence_grounding_proxy > 0.9 for r in baseline_rows)

    def test_identical_answers_score_identically_across_arms(self, items):
        """If both arms emit the same text, no metric may separate them."""
        shared = "Sepsis presents with fever and confusion. Consult a clinician."
        generator = FakeLLM(responses=[shared])
        outcome = run_paired_experiment(
            items, run_id="r", llm=generator, rag=StubRAG(generator=generator)
        )
        for question_id in ("q0", "q1"):
            rows = {r.system: r for r in outcome.results if r.question_id == question_id}
            assert rows["LLM"].evidence_grounding_proxy == rows["RAG"].evidence_grounding_proxy
            assert rows["LLM"].lexical_overlap_proxy == rows["RAG"].lexical_overlap_proxy
            assert rows["LLM"].safety_keyword_proxy == rows["RAG"].safety_keyword_proxy


class TestFailureHandling:
    def test_backend_failure_records_no_substituted_row(self, items):
        outcome = run_paired_experiment(items, run_id="r", llm=FakeLLM(fail=True), rag=StubRAG())
        assert [r for r in outcome.results if r.system == "LLM"] == []
        assert len(outcome.failures) == len(items)
        assert not outcome.is_complete

    def test_rag_failure_is_isolated_from_the_baseline(self, items):
        outcome = run_paired_experiment(items, run_id="r", llm=FakeLLM(), rag=StubRAG(fail=True))
        assert len([r for r in outcome.results if r.system == "LLM"]) == 2
        assert len([r for r in outcome.results if r.system == "RAG"]) == 0
        assert not outcome.is_complete

    def test_missing_vectorstore_raises_by_default(self, items):
        from rag_pipeline import VectorStoreError

        class NoIndex(StubRAG):
            def __init__(self):
                super().__init__()
                self._vectorstore = None

            def load_vectorstore(self):
                raise VectorStoreError("no index on disk")

        with pytest.raises(ExperimentError, match="No FAISS vector store"):
            run_paired_experiment(items, run_id="r", llm=FakeLLM(), rag=NoIndex())

    def test_generation_only_mode_is_explicitly_marked(self, items):
        from rag_pipeline import VectorStoreError

        class NoIndex(StubRAG):
            def __init__(self):
                super().__init__()
                self._vectorstore = None

            def load_vectorstore(self):
                raise VectorStoreError("no index on disk")

        outcome = run_paired_experiment(
            items, run_id="r", llm=FakeLLM(), rag=NoIndex(), require_evidence=False
        )
        assert all(r.system == "LLM" for r in outcome.results)
        assert any(
            "no RAG-vs-LLM comparison" in n.lower() or "No vector store" in n for n in outcome.notes
        )


class TestDatasetLoading:
    def test_loads_the_bundled_starter_dataset(self):
        items = load_dataset()
        assert len(items) == 10
        assert all(item.question for item in items)
        assert all(item.question_id for item in items)

    def test_question_ids_are_unique(self):
        items = load_dataset()
        assert len({i.question_id for i in items}) == len(items)

    def test_missing_dataset_raises(self, tmp_path):
        with pytest.raises(ExperimentError, match="Dataset not found"):
            load_dataset(tmp_path / "nope.csv")

    def test_dataset_without_question_column_raises(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("foo,bar\n1,2\n", encoding="utf-8")
        with pytest.raises(ExperimentError, match="no 'question' column"):
            load_dataset(path)


class TestPublicGeneratorAPI:
    def test_generate_is_public_and_routes_to_dispatch(self, monkeypatch):
        from llm_baseline import BaselineLLM

        llm = BaselineLLM()
        assert hasattr(llm, "generate") and callable(llm.generate)
        monkeypatch.setattr(llm, "_dispatch", lambda s, u: "routed")
        assert llm.generate("s", "u") == "routed"

    def test_no_module_reaches_into_the_private_dispatch(self):
        """Callers must depend on the public API, not an implementation detail."""
        import pathlib

        for name in ("rag_pipeline.py", "evaluation.py", "harness.py", "app.py"):
            source = pathlib.Path(name).read_text(encoding="utf-8")
            assert "._dispatch(" not in source, f"{name} still calls private _dispatch"


class TestRetrievalOutputFormat:
    def test_retrieved_chunk_shape(self):
        chunk = RetrievedChunk(text="t", source="s.pdf", page=2, score=0.9)
        assert (chunk.text, chunk.source, chunk.page) == ("t", "s.pdf", 2)
        assert 0.0 <= chunk.score <= 1.0

    def test_rag_response_exposes_sources_and_token_total(self):
        response = RAGResponse(
            question="q",
            answer="a",
            retrieved_chunks=[
                RetrievedChunk("t", "a.pdf", 1, 0.8),
                RetrievedChunk("t2", "b.pdf", 2, 0.7),
            ],
            prompt_tokens=100,
            completion_tokens=20,
        )
        assert response.source_list == ["a.pdf", "b.pdf"]
        assert response.total_tokens == 120
