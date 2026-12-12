"""Targeted review regressions for claims made by the release workflow."""

from __future__ import annotations

import json
from dataclasses import replace
from random import Random

import pytest

import benchmarks
import config
from evaluation import ScoredResponse
from harness import QuestionItem
from judge_evaluation import KEYS, evaluate_judge
from run_artifacts import RunArtifacts, read_jsonl
from scripts import reproduce


def test_pubmedqa_native_fields_remain_separate_from_public_input(tmp_path):
    from research import task_question

    source = tmp_path / "pubmedqa.json"
    source.write_text(
        json.dumps(
            {
                "123": {
                    "QUESTION": "Was the study hypothesis supported?",
                    "LONG_ANSWER": "This is a held-out explanation.",
                    "final_decision": "yes",
                    "CONTEXTS": ["This is an upstream abstract."],
                }
            }
        )
    )
    (item,) = benchmarks.load_benchmark("pubmedqa", source)
    question = task_question(item, "native")
    assert question.startswith(item.question)
    assert question.endswith("yes, no, maybe.")
    assert item.native_label == "yes"
    assert item.metadata["context"] == ["This is an upstream abstract."]
    assert item.reference_answer not in question
    assert item.metadata["context"][0] not in question


def test_pubmedqa_rejects_invalid_native_label(tmp_path):
    source = tmp_path / "pubmedqa.json"
    source.write_text(json.dumps({"123": {"QUESTION": "Fixture?", "final_decision": "unknown"}}))
    with pytest.raises(benchmarks.BenchmarkError, match="decision"):
        benchmarks.load_benchmark("pubmedqa", source)


def test_run_ledger_persists_interruption_as_distinct_from_skips(tmp_path):
    run = RunArtifacts(tmp_path / "run", "r", experiment="controlled", dataset="starter")
    run.plan(["q"])
    run.append("attempts", {"question_id": "q", "arm": "RAG", "attempt": 1, "status": "running"})
    run.close_unfinished()
    events = read_jsonl(run.directory / "attempts.jsonl")
    assert [(event["arm"], event["status"]) for event in events[-2:]] == [
        ("LLM", "skipped"),
        ("RAG", "aborted"),
    ]


def test_independent_judge_blinds_input_and_tracks_unscorable(tmp_path):
    class Judge:
        def generate(self, system, user):
            payload = json.loads(user)
            assert "arm" not in payload
            assert payload["reference_answer"] == "Independent reference"
            return json.dumps(dict.fromkeys(KEYS, 0.5))

    run = RunArtifacts(tmp_path / "run", "r", experiment="controlled", dataset="starter")
    rows = [
        ScoredResponse("r", "q0", "Question", "RAG", "Candidate"),
        ScoredResponse("r", "q1", "Question", "LLM", "Candidate"),
    ]
    inputs = [
        QuestionItem("q0", "Question", "Independent reference"),
        QuestionItem("q1", "Question"),
    ]
    evaluate_judge(rows, inputs, Judge(), rng=Random(7), artifacts=run, retain_inputs=True)
    assert rows[0].judge_factual_accuracy == 0.5 and rows[1].judge_factual_accuracy is None
    records = {x["question_id"]: x for x in read_jsonl(run.directory / "judge_records.jsonl")}
    assert records["q0"]["status"] == "completed"
    assert records["q1"]["status"] == "unscorable"


def test_remote_model_requires_explicit_permission():
    remote = replace(config.MODEL_CONFIG, backend="ollama", ollama_base_url="https://example.test")
    with pytest.raises(reproduce.PreflightError, match="allow-remote"):
        reproduce.require_remote_consent(remote, False)
    reproduce.require_remote_consent(remote, True)


def test_bad_corpus_manifest_halts_before_model(tmp_path):
    (tmp_path / "fixture.txt").write_text("Test fixture")
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps({"documents": [{"filename": "fixture.txt", "sha256": "invalid"}]})
    )
    with pytest.raises(reproduce.PreflightError, match="do not match"):
        reproduce.corpus_inputs(tmp_path)
