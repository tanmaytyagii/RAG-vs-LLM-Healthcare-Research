"""Backend adapters verified without external model or API calls."""

from __future__ import annotations

from dataclasses import replace

import pytest
import requests

import config
from llm_baseline import BaselineLLM, LLMBackendError


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_ollama_usage_and_seed(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return Response(
            {
                "message": {"content": "reply"},
                "prompt_eval_count": 7,
                "eval_count": 1,
                "load_duration": 40,
                "done_reason": "stop",
            }
        )

    monkeypatch.setattr(requests, "post", post)
    response = BaselineLLM(
        replace(config.MODEL_CONFIG, backend="ollama", seed=42, ollama_think=False)
    ).answer("fixture")
    assert response.answer == "reply"
    assert response.prompt_tokens == 7 and response.completion_tokens == 1
    assert response.usage == {
        "token_measurement": "provider",
        "prompt_eval_count": 7,
        "eval_count": 1,
        "load_duration": 40,
        "done_reason": "stop",
    }
    assert response.usage["done_reason"] == "stop"
    assert calls[0]["json"]["options"]["seed"] == 42
    assert calls[0]["json"]["think"] is False


@pytest.mark.parametrize("payload", [{"message": {"content": ""}}, [], {"message": None}])
def test_ollama_malformed_response(monkeypatch, payload):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: Response(payload))
    with pytest.raises(LLMBackendError, match="Backend returned"):
        BaselineLLM(replace(config.MODEL_CONFIG, backend="ollama")).generate("system", "fixture")


def test_timeout_preserves_typed_failure(monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(requests, "post", timeout)
    with pytest.raises(LLMBackendError, match="Could not reach"):
        BaselineLLM(replace(config.MODEL_CONFIG, backend="ollama")).generate("system", "fixture")


def test_hf_contract(monkeypatch):
    settings = replace(config.MODEL_CONFIG, backend="hf_inference", hf_token="synthetic")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: Response({"choices": [{"message": {"content": "yes"}}]}),
    )
    assert BaselineLLM(settings).generate("system", "fixture") == "yes"
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: Response({"error": "test"}))
    with pytest.raises(LLMBackendError, match="response shape"):
        BaselineLLM(settings).generate("system", "fixture")


def test_local_contract_without_weights():
    model = BaselineLLM(replace(config.MODEL_CONFIG, backend="local", seed=None))
    model._local_pipeline = lambda messages, **kwargs: [
        {
            "generated_text": [
                *messages,
                {"role": "assistant", "content": "maybe"},
            ]
        }
    ]
    assert model.generate("system", "fixture") == "maybe"
