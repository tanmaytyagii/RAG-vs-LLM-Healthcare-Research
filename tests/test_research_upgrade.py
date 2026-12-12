"""Small synthetic fixtures for research invariants and the offline CLI lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import benchmarks
import config
import provenance
from annotations import annotation_metrics, apply_reference_annotations, cohens_kappa
from judge_evaluation import parse_judge
from research import citation_resolution, leakage_findings, retrieval_at_k
from stats_analysis import build_pairs, compare_metric


def test_native_medqa_keeps_options_and_labels(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(
        json.dumps(
            {
                "question": "Fixture choice?",
                "options": {"A": "One", "B": "Two"},
                "answer": "Two",
                "answer_idx": "B",
            }
        )
        + "\n"
    )
    (item,) = benchmarks.load_benchmark("medqa", path)
    assert item.native_label == "B"
    assert item.allowed_labels == ("A", "B")
    assert item.options["A"] == "One"
    with pytest.raises(benchmarks.BenchmarkError, match="positive"):
        benchmarks.load_benchmark("medqa", path, 0)


def test_bioasq_list_and_reference_sidecar(tmp_path):
    path = tmp_path / "bioasq.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "q",
                    "body": "Fixture?",
                    "ideal_answer": ["answer"],
                    "documents": ["some-source"],
                    "snippets": [{"text": "held out"}],
                }
            ]
        )
    )
    (item,) = benchmarks.load_benchmark("bioasq", path)
    assert item.reference_evidence == ["held out"]
    annotation = tmp_path / "references.json"
    annotation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "revision": "fixture",
                "questions": {"q": {"answerable": False, "gold_facts": ["fact"]}},
            }
        )
    )
    apply_reference_annotations([item], annotation)
    assert item.answerable is False
    assert item.gold_facts == ["fact"]


def test_independent_evidence_checks_allow_supporting_document_overlap_only():
    from harness import QuestionItem

    text = "Fixture text with enough tokens to detect a normalized exact overlap."
    item = QuestionItem("q", "Question?", reference_evidence=[text], reference_sources=["source"])
    assert leakage_findings({"source.txt": text.upper()}, [item])
    assert leakage_findings({"source.txt": text.upper()}, [item], allow_source_overlap=True) == []
    item.reference_answer = text
    assert leakage_findings({"source.txt": text.upper()}, [item], allow_source_overlap=True)


def test_pair_boundaries_both_null_and_attempts():
    frame = pd.DataFrame(
        [
            ("r", "complete", "LLM", 1),
            ("r", "complete", "RAG", 0),
            ("r", "both-null", "LLM", None),
            ("r", "both-null", "RAG", float("inf")),
        ],
        columns=["run_id", "question_id", "system", "metric"],
    )
    llm, rag, ids, missing = build_pairs(frame, "metric", question_ids=["both-failed"])
    assert (list(llm), list(rag), ids, missing) == ([1.0], [0.0], ["complete"], 2)
    frame.loc[1, "run_id"] = "other"
    with pytest.raises(ValueError, match="cross-run"):
        build_pairs(frame, "metric")


def test_exact_mcnemar_and_label_dependent_metrics():
    frame = pd.DataFrame(
        [(str(i), arm, value) for i in range(4) for arm, value in (("LLM", 0), ("RAG", 1))],
        columns=["question_id", "system", "native_correctness"],
    )
    result = compare_metric(frame, "native_correctness", method="mcnemar")
    assert result.mcnemar_p_value == pytest.approx(0.125)
    assert result.wilcoxon_p_value is None
    metrics = retrieval_at_k(["wrong", "a", "a"], {"a": 2, "b": 1}, 3)
    assert metrics["precision_at_k"] == pytest.approx(1 / 3)
    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr_at_k"] == 0.5
    assert citation_resolution("Fixture [Source 1] and [Source 7]", 2) == 0.5
    assert all(value is None for value in retrieval_at_k([], None, 3).values())


def test_human_and_judge_validation():
    assert annotation_metrics(
        {
            "facts": {"1": "supported", "2": "missing"},
            "claims": {"1": "contradicted", "2": "unassessable"},
        }
    ) == {
        "gold_fact_coverage": 0.5,
        "gold_fact_contradiction": 0,
        "claim_support": 0,
        "unsupported_claim_proportion": 0,
        "claim_contradiction": 1,
    }
    assert cohens_kappa(["yes", "no"], ["yes", "no"]) == 1
    with pytest.raises(ValueError):
        parse_judge(
            '{"correctness": NaN, "reference_support": null, "contradiction": 0, '
            '"relevance": 0, "unsupported_claims": 0}'
        )
    with pytest.raises(ValueError, match="Duplicate"):
        parse_judge('{"correctness": 0, "correctness": 1}')


def test_provenance_rejects_parent_git(tmp_path, monkeypatch):
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    nested = tmp_path / "snapshot"
    nested.mkdir()
    monkeypatch.setattr(config, "BASE_DIR", nested)
    assert provenance.git_commit() is None
    assert provenance.git_is_dirty() is None


@pytest.mark.parametrize("failure", [None, "backend", "blank"])
def test_cli_offline_faiss_workflow(tmp_path, monkeypatch, failure):
    pytest.importorskip("faiss")
    pytest.importorskip("langchain_community")
    pytest.importorskip("langchain_text_splitters")
    from langchain_core.embeddings import Embeddings

    from llm_baseline import BaselineLLM, EmptyModelAnswer, LLMBackendError
    from rag_pipeline import RAGPipeline
    from scripts import reproduce

    class Deterministic(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

        def embed_query(self, text):
            return [float(len(text) % 7), 1.0]

    documents = tmp_path / "corpus"
    documents.mkdir()
    (documents / "fixture.txt").write_text("Synthetic orchid context for integration testing only.")
    dataset = tmp_path / "fixture.csv"
    dataset.write_text(
        "question_id,question,reference_answer\n001,Fixture question?,synthetic gold\n"
    )
    reference = tmp_path / "reference.json"
    reference.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "revision": "test",
                "questions": {"001": {"reference_evidence": ["independent fixture"]}},
            }
        )
    )
    calls = []

    def generate(self, system, user):
        calls.append((system, user))
        if failure == "backend":
            raise LLMBackendError("Synthetic failure")
        if failure == "blank":
            raise EmptyModelAnswer(" ")
        return "Synthetic output."

    monkeypatch.setattr(BaselineLLM, "generate", generate)
    monkeypatch.setattr(BaselineLLM, "resolved_digest", lambda *_: "synthetic-fixture-digest")
    monkeypatch.setattr(RAGPipeline, "embeddings", property(lambda _: Deterministic()))
    runs = tmp_path / "runs"
    monkeypatch.setattr(config, "RUNS_DIR", runs)
    monkeypatch.setattr(
        "sys.argv",
        [
            "reproduce",
            "--corpus-dir",
            str(documents),
            "--dataset-path",
            str(dataset),
            "--experiment",
            "controlled",
            "--annotations",
            str(reference),
            "--retain-inputs",
            "--no-figures",
            "--test-fixture",
        ],
    )
    assert reproduce.main() == int(failure is not None)
    (directory,) = runs.iterdir()
    assert json.loads((directory / "run_status.json").read_text())["status"] == (
        "failed" if failure else "complete"
    )
    assert len(calls) == 2 and calls[0][0] == calls[1][0]
    assert sum("orchid context" in user for _, user in calls) == 1
    assert all(
        "synthetic gold" not in user and "independent fixture" not in user for _, user in calls
    )
    content = (directory / "comparison_report.md").read_text()
    assert "Selected questions: 1" in content
    states = {None: "completed", "backend": "failed", "blank": "unscorable"}
    assert f"LLM {states[failure]}: 1" in content
    if failure == "blank":
        records = [
            json.loads(line) for line in (directory / "raw_outputs.jsonl").read_text().splitlines()
        ]
        assert len(records) == 2
        assert all(
            record["answer"] == " " and record["answer_flags"] == ["empty_answer"]
            for record in records
        )
    monkeypatch.setattr("sys.argv", ["reproduce", "--report", directory.name, "--no-figures"])
    assert reproduce.main() == 0
    assert len(calls) == 2

    if not failure:
        from annotations import export_blind
        from run_artifacts import rescore

        rescored = pd.read_csv(rescore(directory))
        original = pd.read_csv(directory / "metrics.csv")
        assert list(rescored["lexical_overlap_proxy"]) == list(original["lexical_overlap_proxy"])
        assert len(calls) == 2

        export_blind(directory, tmp_path / "blind", seed=1)
        public = json.loads((tmp_path / "blind" / "blinded.json").read_text())
        assert all("arm" not in row for row in public["answers"])


def test_index_storage_roundtrip_without_pickle(tmp_path, monkeypatch):
    pytest.importorskip("faiss")
    pytest.importorskip("langchain_community")
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings

    from rag_pipeline import RAGPipeline

    class Deterministic(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

        def embed_query(self, text):
            return [float(len(text)), 1.0]

    monkeypatch.setattr(RAGPipeline, "embeddings", property(lambda _: Deterministic()))
    pipeline = RAGPipeline()
    pipeline.build_vectorstore([Document(page_content="Synthetic")])
    pipeline.persist_vectorstore(str(tmp_path))
    loaded = RAGPipeline()
    loaded.load_vectorstore(str(tmp_path))
    assert loaded.retrieve("Synthetic")[0].text == "Synthetic"
    assert [path.suffix for path in tmp_path.iterdir()] == [".json"]


def test_static_check_does_not_access_backend(monkeypatch):
    from llm_baseline import BaselineLLM
    from scripts import reproduce

    def forbidden(*args, **kwargs):
        raise AssertionError("offline check called the generation backend")

    monkeypatch.setattr(BaselineLLM, "generate", forbidden)
    monkeypatch.setattr("sys.argv", ["reproduce", "--check"])
    assert reproduce.main() == 0


def test_dataset_rejects_missing_question(tmp_path: Path):
    from harness import ExperimentError, load_dataset

    source = tmp_path / "questions.csv"
    source.write_text("question_id,question\n001,\n")
    with pytest.raises(ExperimentError, match="Invalid"):
        load_dataset(source)


def test_sample_planning_and_missingness_bounds():
    from stats_analysis import binary_missingness_bounds, paired_binary_power

    assert paired_binary_power(5, difference=1, disagreement=1) == 0
    assert paired_binary_power(6, difference=1, disagreement=1) == 1
    assert binary_missingness_bounds([1, 0], 2) == (-0.25, 0.75)


def test_judge_calibration_and_human_citations():
    from annotations import calibrate_judge

    label = annotation_metrics(
        {
            "correctness": 0.5,
            "citation_claims": {
                "claim-1": {"required": True, "citations": {"1": "supports", "2": "unsupported"}},
                "claim-2": {"required": True, "citations": {}},
            },
        }
    )
    assert label["human_citation_support"] == 0.5
    assert label["human_citation_completeness"] == 0.5
    identity = {"run_id": "fixture", "question_id": "q", "arm": "RAG"}
    report = calibrate_judge(
        {
            "revision": "fixture",
            "adjudicated_scores": [
                {**identity, **label},
            ],
        },
        [{**identity, "scores": {"correctness": 0.75}}],
    )
    assert report["matched"] == 1
    assert report["mean_absolute_error"] == 0.25


def test_fixture_plot_rendering(tmp_path, isolated_runs_dir):
    pytest.importorskip("matplotlib")
    from evaluation import ScoredResponse, save_run_metrics
    from visualize import generate_all_charts

    run_id = "synthetic-figure-test"
    save_run_metrics(
        [
            ScoredResponse(
                run_id, "test", "Fixture?", "LLM", "No", native_correctness=0, latency_seconds=0.1
            ),
            ScoredResponse(
                run_id, "test", "Fixture?", "RAG", "Yes", native_correctness=1, latency_seconds=0.2
            ),
        ],
        run_id,
    )
    outputs = generate_all_charts(run_id)
    assert any(path.name == "native_correctness_paired_differences.png" for path in outputs)
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in outputs)
