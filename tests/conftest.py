"""Shared fixtures. No test in this suite may contact a network or require an API key."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from evaluation import ScoredResponse  # noqa: E402


class FakeLLM:
    """Stand-in for BaselineLLM. Records prompts so tests can assert on what was sent.

    Using a fake rather than a live backend is what lets the whole suite run in CI with
    no credentials, and lets a test assert the baseline prompt never contains retrieved
    evidence — the property that makes the comparison fair.
    """

    def __init__(self, responses: list[str] | None = None, fail: bool = False):
        self.responses = list(responses or ["A generated answer. Consult a clinician."])
        self.fail = fail
        self.calls: list[dict] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from llm_baseline import LLMBackendError

        self.calls.append({"system": system_prompt, "user": user_prompt})
        if self.fail:
            raise LLMBackendError("simulated backend failure")
        return self.responses[(len(self.calls) - 1) % len(self.responses)]

    def answer(self, question: str):
        from llm_baseline import LLMResponse, _estimate_tokens

        text = self.generate("system", f"Question: {question}")
        return LLMResponse(
            question=question,
            answer=text,
            latency_seconds=1.0,
            prompt_tokens=_estimate_tokens(question),
            completion_tokens=_estimate_tokens(text),
        )


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def isolated_runs_dir(tmp_path, monkeypatch):
    """Redirect config.RUNS_DIR into tmp_path so tests never touch results/."""
    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "RUNS_DIR", runs)

    def _run_paths(run_id: str):
        base = runs / run_id
        return {
            "dir": base,
            "manifest": base / "manifest.json",
            "metrics_csv": base / "metrics.csv",
            "summary_json": base / "summary.json",
            "statistics_json": base / "statistics.json",
            "comparison_report": base / "comparison_report.md",
            "evaluation_report": base / "evaluation_report.md",
            "plots": base / "plots",
        }

    monkeypatch.setattr(config, "run_paths", _run_paths)
    return runs


def make_row(question_id: str, system: str, **overrides) -> ScoredResponse:
    """Build a ScoredResponse with sensible defaults, for aggregation/stats tests."""
    base = {
        "run_id": "testrun",
        "question_id": question_id,
        "question": f"Question {question_id}?",
        "system": system,
        "answer": f"Answer from {system}.",
    }
    base.update(overrides)
    return ScoredResponse(**base)


@pytest.fixture
def paired_frame() -> pd.DataFrame:
    """A 10-question paired frame where RAG beats LLM on grounding by a constant margin."""
    from evaluation import results_to_dataframe

    rows = []
    for i in range(10):
        rows.append(make_row(f"q{i}", "LLM", evidence_grounding_proxy=0.50 + i * 0.01))
        rows.append(make_row(f"q{i}", "RAG", evidence_grounding_proxy=0.70 + i * 0.01))
    return results_to_dataframe(rows)
