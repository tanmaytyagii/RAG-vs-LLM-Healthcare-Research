"""Versioned native classification contracts and attempt-scoped provider capture."""

import json
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

LABEL = "label-v1"
SCHEMA = "schema-v1"
CONTRACTS = (LABEL, SCHEMA)


def schema(labels: tuple[str, ...]) -> dict:
    return {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": list(labels)}},
        "required": ["answer"],
        "additionalProperties": False,
    }


def parse(answer: str, labels: tuple[str, ...], contract: str) -> tuple[str, str | None]:
    """Return validation state and canonical label using only the public options."""
    if contract not in CONTRACTS:
        raise ValueError("Unknown native output contract")
    if not answer.strip():
        return "empty", None
    if answer.strip().casefold() == "abstain":
        return "abstained", None
    if contract == LABEL:
        candidate = answer.strip().casefold()
        for label in labels:
            if candidate == label.casefold():
                return "valid", label
    else:
        try:
            fields = json.loads(answer, object_pairs_hook=tuple)
        except (ValueError, RecursionError):
            return "invalid", None
        if (
            isinstance(fields, tuple)
            and len(fields) == 1
            and fields[0][0] == "answer"
            and fields[0][1] in labels
        ):
            return "valid", fields[0][1]
    return "invalid", None


@dataclass
class GenerationRequest:
    contract: str
    labels: tuple[str, ...]
    retain_provider: bool
    provider: Any = None

    def artifact(self) -> dict:
        if not self.retain_provider or self.provider is None:
            return {}
        message = self.provider.get("message") if isinstance(self.provider, dict) else None
        return {
            "provider_response": self.provider,
            "provider_final_answer": message.get("content") if isinstance(message, dict) else None,
            "provider_reasoning": message.get("thinking") if isinstance(message, dict) else None,
            "response_extraction": "ollama-chat-message-content-v1",
        }


active_request: ContextVar[GenerationRequest | None] = ContextVar(
    "native_generation_request", default=None
)


@contextmanager
def generation_request(request: GenerationRequest | None):
    token = active_request.set(request)
    try:
        yield
    finally:
        active_request.reset(token)


def summarize(attempts: list[dict]) -> dict[str, dict]:
    """Summarize terminal attempt records without dropping invalid or missing answers."""
    report = {}
    for arm in ("LLM", "RAG"):
        records = [record for record in attempts if record["arm"] == arm]
        counts = Counter(record.get("native_validation", "unavailable") for record in records)
        executed = sum(record.get("generation_outcome") == "completed" for record in records)
        executed += counts["empty"]
        scored = sum(record.get("native_correct") is not None for record in records)
        correct = sum(record.get("native_correct") == 1 for record in records)
        valid_scored = sum(
            record.get("native_validation") == "valid" and record.get("native_correct") is not None
            for record in records
        )
        infrastructure = sum(
            record.get("failure_origin") in {"execution", "provider_schema"} for record in records
        )
        report[arm] = {
            "selected": len(records),
            "first_attempt_execution_success": [executed, len(records)],
            "first_attempt_format_compliance": [counts["valid"], len(records)],
            "format_compliance_among_executed": [counts["valid"], executed],
            "strict_native_correctness": [correct, scored],
            "conditional_correctness": [correct, valid_scored],
            "valid_answer_coverage": [counts["valid"], len(records)],
            "nonempty_answer_coverage": [
                counts["valid"] + counts["invalid"] + counts["abstained"],
                len(records),
            ],
            "invalid_outputs": counts["invalid"],
            "abstentions": counts["abstained"],
            "empty_answers": counts["empty"],
            "infrastructure_failures": infrastructure,
            "unscorable": len(records) - scored,
            "validation_counts": dict(counts),
        }
    return report
