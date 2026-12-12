"""
llm_baseline.py
================
Baseline Large Language Model (LLM) system: direct question answering
using Llama 3 8B Instruct with NO retrieval component. This serves as the
control arm in the RAG vs. LLM comparative study, mirroring the "standard
LLM" baseline described in Section III-B-2 and Table II of the source
paper.

Supports three interchangeable inference backends, selected via
config.MODEL_CONFIG.backend:
  - "ollama":        calls a local Ollama server (recommended for
                      reproducing this project on a laptop/workstation).
  - "hf_inference":   calls a HuggingFace Inference Endpoint / API.
  - "local":          loads the model in-process via transformers
                      (requires a GPU with sufficient VRAM for 8B params).

Usage:
    from llm_baseline import BaselineLLM

    llm = BaselineLLM()
    response = llm.answer("What are the symptoms of type 2 diabetes?")
    print(response.answer, response.latency_seconds, response.token_count)
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from dataclasses import dataclass

import requests

import config
import prompts
from logging_utils import get_logger
from native_output import SCHEMA, active_request, schema
from research import controlled_prompt, language_instruction, text_hash

logger = get_logger(__name__)
_USAGE: ContextVar[dict | None] = ContextVar("generation_usage", default=None)


@dataclass
class LLMResponse:
    """Container for a single baseline-LLM generation result."""

    question: str
    answer: str
    latency_seconds: float
    prompt_tokens: int
    completion_tokens: int

    system_prompt_sha256: str | None = None
    user_prompt_sha256: str | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    usage: dict | None = None
    raw_answer: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMBackendError(RuntimeError):
    """Raised when the configured inference backend fails or is unreachable."""


class MalformedModelResponse(LLMBackendError):
    """Provider returned a response that could not be parsed."""


class EmptyModelAnswer(LLMBackendError):
    """Provider returned no answer text, separately from transport failure."""

    def __init__(self, raw_answer: str | None):
        super().__init__("Backend returned no answer text")
        self.raw_answer = raw_answer


def _estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token heuristic).

    Used as a fallback when the backend does not report exact token usage,
    so that latency/efficiency comparisons in evaluation.py always have a
    token-usage figure to plot.
    """
    return max(1, len(text) // 4)


def generation_usage(system_prompt: str, user_prompt: str, answer: str) -> tuple[int, int, dict]:
    """Use a complete provider token pair or consistently tag the character estimate."""
    usage = _USAGE.get() or {}
    _USAGE.set(None)
    if "prompt_eval_count" in usage and "eval_count" in usage:
        return (
            usage["prompt_eval_count"],
            usage["eval_count"],
            {**usage, "token_measurement": "provider"},
        )
    return (
        _estimate_tokens(system_prompt + user_prompt),
        _estimate_tokens(answer),
        {**usage, "token_measurement": "character_approximation"},
    )


class BaselineLLM:
    """Direct-answer LLM system with no retrieval augmentation.

    This class is intentionally backend-agnostic: it builds the same
    system/user prompt regardless of where the model actually runs, which
    keeps the experimental comparison against rag_pipeline.RAGPipeline
    fair (identical prompting style, only the presence/absence of
    retrieved context differs).
    """

    def __init__(self, model_config: config.ModelConfig | None = None) -> None:
        self.cfg = model_config or config.MODEL_CONFIG
        logger.info(
            "Initialized BaselineLLM with backend=%s model_id=%s",
            self.cfg.backend,
            self.cfg.model_id if self.cfg.backend != "ollama" else self.cfg.ollama_model_name,
        )
        self._local_pipeline = None  # lazy-loaded only for backend == "local"

    @property
    def model_identity(self) -> tuple[str, str]:
        name = self.cfg.ollama_model_name if self.cfg.backend == "ollama" else self.cfg.model_id
        return self.cfg.backend, name

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def resolved_digest(self) -> str | None:
        """Query an Ollama tag without generating; other backends have no digest probe."""
        if self.cfg.backend != "ollama":
            return None
        try:
            response = requests.get(f"{self.cfg.ollama_base_url}/api/tags", timeout=5)
            response.raise_for_status()
            tag = self.cfg.ollama_model_name
            names = {tag, f"{tag}:latest"} if ":" not in tag else {tag}
            return next(
                (
                    model.get("digest")
                    for model in response.json()["models"]
                    if model.get("name") in names
                ),
                None,
            )
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
            return None

    def answer(self, question: str, *, controlled: bool = False) -> LLMResponse:
        """Generate a direct answer to `question` with no retrieval.

        Args:
            question: The healthcare question posed by the user.

        Returns:
            LLMResponse with the generated text, latency, and token usage.

        Raises:
            LLMBackendError: If the configured backend fails after the
                generation attempt (network error, missing model, etc.).
        """
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        system_prompt = prompts.LLM_SYSTEM_PROMPT
        user_prompt = prompts.LLM_USER_TEMPLATE.format(question=question.strip())
        if controlled:
            system_prompt, user_prompt = controlled_prompt(
                question.strip(), expected_language=self.cfg.expected_answer_language
            )

        if not controlled:
            system_prompt = language_instruction(system_prompt, self.cfg.expected_answer_language)
        start = time.perf_counter()
        try:
            answer_text = self.generate(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001 - we re-raise as a typed error
            logger.warning("Baseline LLM generation failed (%s)", type(exc).__name__)
            if isinstance(exc, LLMBackendError):
                raise
            raise LLMBackendError(str(exc)) from exc
        latency = time.perf_counter() - start

        prompt_tokens, completion_tokens, usage = generation_usage(
            system_prompt, user_prompt, answer_text
        )

        logger.info(
            "Baseline LLM answered in %.2fs (%d completion tokens)",
            latency,
            completion_tokens,
        )

        return LLMResponse(
            question=question,
            answer=answer_text.strip(),
            latency_seconds=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            system_prompt_sha256=text_hash(system_prompt),
            user_prompt_sha256=text_hash(user_prompt),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            usage=usage,
            raw_answer=answer_text,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate raw text from the configured backend. **Public API.**

        This is the supported entry point for any caller that needs to drive the
        underlying model with its own prompts — the RAG pipeline's generation stage and
        the LLM-as-judge in ``evaluation.py`` both use it. Those callers previously
        reached into ``_dispatch``, a private method, which meant two modules depended on
        an implementation detail that carried no compatibility guarantee.

        Unlike :meth:`answer`, this method applies no prompt template and returns the
        backend's text verbatim, so callers own their own prompting.

        Raises:
            LLMBackendError: If the configured backend is unknown or unreachable.
        """
        _USAGE.set(None)
        try:
            answer = self._dispatch(system_prompt, user_prompt)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise MalformedModelResponse("Backend returned a malformed response") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise EmptyModelAnswer(answer if isinstance(answer, str) else None)
        return answer

    # ------------------------------------------------------------------ #
    # Backend dispatch
    # ------------------------------------------------------------------ #
    def _dispatch(self, system_prompt: str, user_prompt: str) -> str:
        """Internal backend router. External callers should use :meth:`generate`."""
        if self.cfg.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        if self.cfg.backend == "hf_inference":
            return self._call_hf_inference(system_prompt, user_prompt)
        if self.cfg.backend == "local":
            return self._call_local(system_prompt, user_prompt)
        raise LLMBackendError(f"Unknown backend: {self.cfg.backend!r}")

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        """Call a local Ollama server running `ollama pull llama3:8b-instruct`."""
        url = f"{self.cfg.ollama_base_url}/api/chat"
        payload = {
            "model": self.cfg.ollama_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.cfg.temperature,
                "top_p": self.cfg.top_p,
                "num_predict": self.cfg.max_new_tokens,
                "repeat_penalty": self.cfg.repetition_penalty,
            },
        }
        request = active_request.get()
        if request is not None and request.contract == SCHEMA:
            payload["format"] = schema(request.labels)
        if self.cfg.ollama_think is not None:
            payload["think"] = self.cfg.ollama_think
        if self.cfg.seed is not None:
            payload["options"]["seed"] = self.cfg.seed
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMBackendError(
                f"Could not reach Ollama at {url}. Is `ollama serve` running and "
                f"have you run `ollama pull {self.cfg.ollama_model_name}`? "
                f"Original error: {exc}"
            ) from exc
        data = resp.json()
        if request is not None and request.retain_provider:
            request.provider = data
        usage = {
            key: data[key]
            for key in (
                "prompt_eval_count",
                "eval_count",
                "load_duration",
                "total_duration",
                "eval_duration",
                "prompt_eval_duration",
            )
            if type(data.get(key)) is int and data[key] >= 0
        }
        if isinstance(data.get("done_reason"), str):
            usage["done_reason"] = data["done_reason"]
        _USAGE.set(usage)
        message = data["message"]
        content = message["content"]
        if not isinstance(content, str):
            raise TypeError("Ollama message.content must be a string")
        return content

    def _call_hf_inference(self, system_prompt: str, user_prompt: str) -> str:
        """Call a HuggingFace Inference Endpoint / Serverless API."""
        if not self.cfg.hf_token:
            raise LLMBackendError(
                "HF_TOKEN environment variable is required for the hf_inference backend."
            )
        url = "https://router.huggingface.co/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.cfg.hf_token}"}
        payload = {
            "model": self.cfg.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_new_tokens,
            "stream": False,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMBackendError(
                f"HF chat completion request failed ({type(exc).__name__})"
            ) from exc
        data = resp.json()
        try:
            answer = data["choices"][0]["message"]["content"]
        except (TypeError, KeyError, IndexError) as exc:
            raise LLMBackendError("Unexpected HF Inference API response shape") from exc
        usage = data.get("usage") or {}
        counts = {}
        for field, name in (
            ("prompt_tokens", "prompt_eval_count"),
            ("completion_tokens", "eval_count"),
        ):
            if type(usage.get(field)) is int and usage[field] >= 0:
                counts[name] = usage[field]
        _USAGE.set(counts)
        return answer

    def _call_local(self, system_prompt: str, user_prompt: str) -> str:
        """Run inference in-process via transformers. Requires `transformers`,
        `torch`, and sufficient GPU VRAM (~16GB+ recommended for 8B in fp16)."""
        if self._local_pipeline is None:
            try:
                import torch
                from transformers import pipeline
            except ImportError as exc:
                raise LLMBackendError(
                    "backend='local' requires `pip install transformers torch accelerate`."
                ) from exc
            logger.info("Loading local model %s ... this may take a while.", self.cfg.model_id)
            self._local_pipeline = pipeline(
                "text-generation",
                model=self.cfg.model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                revision=self.cfg.model_revision,
            )

        if self.cfg.seed is not None:
            from transformers import set_seed

            set_seed(self.cfg.seed)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        outputs = self._local_pipeline(
            messages,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            repetition_penalty=self.cfg.repetition_penalty,
            do_sample=self.cfg.temperature > 0,
        )
        generated = outputs[0]["generated_text"]
        if isinstance(generated, list):
            # chat-formatted output: last message is the assistant turn
            return generated[-1]["content"]
        return str(generated)


if __name__ == "__main__":
    # Quick manual smoke test: `python llm_baseline.py`
    sample_question = "What are the early warning signs of sepsis?"
    baseline = BaselineLLM()
    try:
        result = baseline.answer(sample_question)
        print(f"Q: {sample_question}\n\nA: {result.answer}\n")
        print(f"Latency: {result.latency_seconds:.2f}s | Tokens: {result.total_tokens}")
    except LLMBackendError as e:
        print(f"[Backend unavailable in this environment] {e}")
