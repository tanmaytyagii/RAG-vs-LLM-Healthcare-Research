"""Native contracts and reliability accounting with no service or model weights."""

from dataclasses import replace

import pytest
import requests

import config
from harness import ExperimentError, QuestionItem, run_paired_experiment
from llm_baseline import BaselineLLM, MalformedModelResponse
from native_output import LABEL, SCHEMA, GenerationRequest, generation_request, parse, summarize
from rag_pipeline import RAGPipeline, RetrievedChunk
from run_artifacts import RunArtifacts, read_jsonl
from tests.test_backends import Response


@pytest.mark.parametrize(
    ("contract", "text", "state", "label"),
    [
        (LABEL, " Yes\n", "valid", "yes"),
        (LABEL, "maybe", "valid", "maybe"),
        (LABEL, "No.", "invalid", None),
        (LABEL, "yes\nno", "invalid", None),
        (SCHEMA, '{"answer":"no"}', "valid", "no"),
        (SCHEMA, '{"answer":"NO"}', "invalid", None),
        (SCHEMA, '{"answer":"yes","answer":"no"}', "invalid", None),
        (SCHEMA, '{"answer":"yes","other":1}', "invalid", None),
        (SCHEMA, '{"answer":"yes"', "invalid", None),
        (SCHEMA, '{"answer":true}', "invalid", None),
        (SCHEMA, '["answer","yes"]', "invalid", None),
        (SCHEMA, '{"answer":"yes"} yes', "invalid", None),
        (SCHEMA, " ABSTAIN ", "abstained", None),
        (SCHEMA, " ", "empty", None),
    ],
)
def test_contract_cases(contract, text, state, label):
    assert parse(text, ("yes", "no", "maybe"), contract) == (state, label)


def test_option_identifiers_follow_question():
    assert parse('{"answer":"D"}', ("A", "C", "D"), SCHEMA) == ("valid", "D")
    assert parse('{"answer":"B"}', ("A", "C", "D"), SCHEMA) == ("invalid", None)


def test_same_request_contract_and_separate_provider_fields(monkeypatch, tmp_path):
    calls = []
    provider = {
        "message": {"content": ' {"answer":"no"} ', "thinking": "yes is misleading"},
        "done_reason": "stop",
        "eval_count": 27,
        "prompt_eval_count": 20,
    }

    def post(_url, **kwargs):
        calls.append(kwargs["json"])
        return Response(provider)

    monkeypatch.setattr(requests, "post", post)
    generator = BaselineLLM(replace(config.MODEL_CONFIG, backend="ollama"))
    rag = RAGPipeline(generator=generator)
    monkeypatch.setattr(rag, "_vectorstore", object())
    monkeypatch.setattr(
        rag,
        "retrieve",
        lambda question, **kwargs: [RetrievedChunk("Private corpus evidence", "s", 1, 0.7)],
    )
    item = QuestionItem(
        "q",
        "Public question?",
        reference_answer="Hidden gold reference",
        native_label="yes",
        allowed_labels=("yes", "no", "maybe"),
    )
    run = RunArtifacts(tmp_path / "run", "run", experiment="controlled", dataset="fixture")
    run.plan(["q"])
    outcome = run_paired_experiment(
        [item],
        run_id="run",
        llm=generator,
        rag=rag,
        experiment="controlled",
        task="native",
        artifacts=run,
        retain_inputs=True,
        native_contract=SCHEMA,
    )
    assert [row.native_correctness for row in outcome.results] == [0, 0]
    assert len(calls) == 2
    assert calls[0]["format"] == calls[1]["format"]
    assert calls[0]["options"] == calls[1]["options"]
    prompt_texts = [request["messages"][1]["content"] for request in calls]
    assert sum("Private corpus evidence" in text for text in prompt_texts) == 1
    assert all("Hidden gold reference" not in text for text in prompt_texts)
    raw = read_jsonl(run.directory / "raw_outputs.jsonl")
    for record in raw:
        assert record["provider_response"] == provider
        assert record["provider_final_answer"] == provider["message"]["content"]
        assert record["provider_reasoning"] == provider["message"]["thinking"]
        assert record["parsed_label"] == "no"
        assert record["parser_version"] == SCHEMA
        assert record["usage"]["eval_count"] == 27


def test_provider_shape_retained_even_on_error(monkeypatch):
    response = {"message": {"thinking": "unusable"}}
    monkeypatch.setattr(requests, "post", lambda *a, **k: Response(response))
    request = GenerationRequest(SCHEMA, ("yes", "no"), True)
    with generation_request(request), pytest.raises(MalformedModelResponse):
        BaselineLLM(replace(config.MODEL_CONFIG, backend="ollama")).generate("system", "public")
    assert request.artifact()["provider_response"] == response
    assert request.artifact()["provider_final_answer"] is None


def test_unsupported_backend_rejected_before_dispatch():
    generator = BaselineLLM(replace(config.MODEL_CONFIG, backend="local"))
    with pytest.raises(ExperimentError, match="requires the Ollama backend"):
        run_paired_experiment(
            [QuestionItem("q", "Public?", native_label="yes", allowed_labels=("yes", "no"))],
            llm=generator,
            run_id="run",
            task="native",
            experiment="controlled",
            native_contract=SCHEMA,
        )


def test_native_denominators_keep_invalid_and_missing_separate():
    records = [
        {"native_validation": "valid", "generation_outcome": "completed", "native_correct": 1},
        {"native_validation": "invalid", "generation_outcome": "completed", "native_correct": 0},
        {"native_validation": "abstained", "generation_outcome": "completed", "native_correct": 0},
        {"native_validation": "empty", "failure_origin": "no_answer"},
        {"failure_origin": "execution"},
    ]
    report = summarize([{"arm": "LLM", **record} for record in records])["LLM"]
    assert report["first_attempt_execution_success"] == [4, 5]
    assert report["first_attempt_format_compliance"] == [1, 5]
    assert report["strict_native_correctness"] == [1, 3]
    assert report["conditional_correctness"] == [1, 1]
    assert (
        report["invalid_outputs"] == report["abstentions"] == report["infrastructure_failures"] == 1
    )
    assert report["unscorable"] == 2


def test_retrieval_query_does_not_change_with_format(monkeypatch):
    searches = []
    rag = RAGPipeline(generator=BaselineLLM(replace(config.MODEL_CONFIG, backend="ollama")))
    monkeypatch.setattr(rag, "_vectorstore", object())

    def retrieve(question, **_kwargs):
        searches.append(question)
        return []

    monkeypatch.setattr(rag, "retrieve", retrieve)
    monkeypatch.setattr(rag.generator, "generate", lambda *_: "no")
    item = QuestionItem("q", "Public question?", native_label="yes", allowed_labels=("yes", "no"))
    for contract in (LABEL, SCHEMA):
        run_paired_experiment(
            [item],
            run_id="run",
            llm=rag.generator,
            rag=rag,
            experiment="controlled",
            task="native",
            native_contract=contract,
        )
    assert searches == ["Public question?", "Public question?"]
