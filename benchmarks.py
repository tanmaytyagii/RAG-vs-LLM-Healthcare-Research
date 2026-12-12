"""
benchmarks.py
=============
A uniform interface over the healthcare QA benchmarks used in this study.

Every loader returns the same normalized shape — a list of ``harness.QuestionItem`` — so
the experiment harness is agnostic to which benchmark is running, and the benchmark name
and version land in the run manifest.

Licensing and redistribution
----------------------------
Nothing here is vendored into the repository. Each loader reads data the user has
downloaded explicitly via ``scripts/download_dataset.py``, because the three benchmarks
have materially different terms:

======================  ==========================  =====================================
Benchmark               License                     Redistributable here?
======================  ==========================  =====================================
PubMedQA                MIT                         Permitted, but still not vendored —
                                                    downloading keeps one source of truth.
MedQA                   MIT                         Same.
BioASQ                  Registration required;      **No.** Must be obtained by the user
                        non-redistributable         from the BioASQ organizers directly.
======================  ==========================  =====================================

Benchmark questions are **never** modified. Loaders normalize field *names* and nothing
else: no rewording, no filtering on difficulty, no dropping of items the models find hard.
Where a benchmark's answer format does not fit the reference-answer field, the loader says
so rather than fabricating a reference.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import config
from harness import QuestionItem
from logging_utils import get_logger

logger = get_logger(__name__)


class BenchmarkError(RuntimeError):
    """Raised when a benchmark cannot be loaded."""


@dataclass(frozen=True)
class BenchmarkSpec:
    """Static metadata for one benchmark, recorded in the run manifest."""

    name: str
    license: str
    redistributable: bool
    homepage: str
    citation: str
    download_note: str


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "pubmedqa": BenchmarkSpec(
        name="PubMedQA",
        license="MIT",
        redistributable=True,
        homepage="https://pubmedqa.github.io/",
        citation="Jin et al. 2019, 'PubMedQA: A Dataset for Biomedical Research Question Answering', EMNLP-IJCNLP.",
        download_note="python scripts/download_dataset.py --dataset pubmedqa",
    ),
    "medqa": BenchmarkSpec(
        name="MedQA",
        license="Check terms for the particular dataset distribution",
        redistributable=False,
        homepage="https://github.com/jind11/MedQA",
        citation="Jin et al. 2021, 'What Disease does this Patient Have?', Applied Sciences 11(14).",
        download_note="python scripts/download_dataset.py --dataset medqa",
    ),
    "bioasq": BenchmarkSpec(
        name="BioASQ",
        license="Registration required; redistribution not permitted",
        redistributable=False,
        homepage="http://bioasq.org/",
        citation="Tsatsaronis et al. 2015, 'An overview of the BIOASQ large-scale biomedical semantic indexing and question answering competition', BMC Bioinformatics 16:138.",
        download_note=(
            "BioASQ cannot be downloaded automatically. Register at http://bioasq.org/, "
            "accept the terms, download the QA dataset, then point the loader at it with "
            "--path. It is deliberately not vendored or mirrored here."
        ),
    ),
    "starter": BenchmarkSpec(
        name="Bundled starter set",
        license="MIT (authored for this repository)",
        redistributable=True,
        homepage="",
        citation="Authored for this repository; not an external benchmark.",
        download_note="Bundled at data/healthcare_dataset.csv; no download needed.",
    ),
}


def _dataset_dir(name: str) -> Path:
    return config.DATA_DIR / "benchmarks" / name


def load_starter(path: Path | None = None, limit: int | None = None) -> list[QuestionItem]:
    """Load the 10-question starter set bundled with the repository.

    This set was hand-written for smoke-testing the pipeline. It is **not** a benchmark:
    10 questions cannot support a statistical claim, and every analysis run on it is
    flagged underpowered by ``stats_analysis``. Use it to verify plumbing, then move to
    PubMedQA or MedQA for any reportable result.
    """
    from harness import load_dataset

    items = load_dataset(path or config.HEALTHCARE_DATASET_CSV)
    return items[:limit] if limit else items


def load_pubmedqa(path: Path | None = None, limit: int | None = None) -> list[QuestionItem]:
    """Load PubMedQA from a downloaded JSON file.

    Uses the ``long_answer`` field as the reference, since it is free text and comparable
    to a generated answer. The ``final_decision`` field (yes/no/maybe) is *not* used as a
    reference: a three-way label is not something a generated paragraph can be scored
    against by lexical overlap, and pretending otherwise would manufacture a metric.
    """
    target = benchmark_path("pubmedqa", path)
    if not target.exists():
        raise BenchmarkError(
            f"PubMedQA not found at {target}. Download it first:\n"
            f"    {BENCHMARKS['pubmedqa'].download_note}"
        )
    payload = json.loads(target.read_text(encoding="utf-8"))
    items: list[QuestionItem] = []
    if not isinstance(payload, dict):
        raise BenchmarkError("PubMedQA input must be an object keyed by question ID")
    for key, record in payload.items():
        label = record.get("final_decision", record.get("FINAL_DECISION"))
        if label is not None and label not in ("yes", "no", "maybe"):
            raise BenchmarkError(f"Invalid PubMedQA decision for {key}")
        long_answer = record.get("LONG_ANSWER") or record.get("long_answer")
        items.append(
            QuestionItem(
                question_id=f"pubmedqa_{key}",
                question=record.get("QUESTION") or record.get("question", ""),
                reference_answer=long_answer if isinstance(long_answer, str) else None,
                relevant_sources=[],
                category="pubmedqa",
                native_label=label,
                allowed_labels=("yes", "no", "maybe"),
                metadata={
                    "source_id": key,
                    "context": record.get("CONTEXTS") or record.get("contexts"),
                    "pubmed_id": record.get("PUBMED_ID") or key,
                },
            )
        )
        if limit and len(items) >= limit:
            break
    logger.info("Loaded %d PubMedQA item(s) from %s", len(items), target)
    return items


def load_medqa(path: Path | None = None, limit: int | None = None) -> list[QuestionItem]:
    """Load MedQA from a downloaded JSONL file.

    MedQA is multiple-choice. The text of the correct option is used as the reference
    answer. Note the mismatch this creates: a short option string is a weak reference for
    a free-text generated answer, so ``lexical_overlap_proxy`` is especially uninformative
    here. For MedQA specifically, prefer LLM-judge scoring — this is documented in
    ``docs/METRICS.md`` rather than hidden behind a number.
    """
    target = benchmark_path("medqa", path)
    if not target.exists():
        raise BenchmarkError(
            f"MedQA not found at {target}. Download it first:\n"
            f"    {BENCHMARKS['medqa'].download_note}"
        )
    items: list[QuestionItem] = []
    with target.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            options = record.get("options") or {}
            if isinstance(options, list):
                normalized = {entry["key"]: entry["value"] for entry in options}
                if len(normalized) != len(options):
                    raise BenchmarkError(f"Duplicate MedQA option labels at line {index + 1}")
                options = normalized
            if not isinstance(options, dict) or any(
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(value, str)
                or not value.strip()
                for key, value in options.items()
            ):
                raise BenchmarkError(f"Invalid MedQA options at line {index + 1}")
            label = record.get("answer_idx") or record.get("answer_label")
            if label is not None and label not in options:
                raise BenchmarkError(f"Invalid MedQA answer label at line {index + 1}")
            items.append(
                QuestionItem(
                    question_id=str(record.get("id") or f"medqa_{index:05d}"),
                    question=record.get("question", ""),
                    reference_answer=record.get("answer"),
                    relevant_sources=[],
                    category="medqa",
                    options=options,
                    native_label=label,
                    allowed_labels=tuple(options),
                    metadata={
                        "answer_idx": record.get("answer_idx"),
                        "source": record.get("meta_info"),
                    },
                )
            )
            if limit and len(items) >= limit:
                break
    logger.info("Loaded %d MedQA item(s) from %s", len(items), target)
    return items


def load_bioasq(path: Path | None = None, limit: int | None = None) -> list[QuestionItem]:
    """Load BioASQ from a user-supplied JSON file.

    ``path`` is required: BioASQ requires registration and its terms do not permit
    redistribution, so this repository neither ships nor downloads it.
    """
    if path is None:
        raise BenchmarkError(BENCHMARKS["bioasq"].download_note)
    target = Path(path)
    if not target.exists():
        raise BenchmarkError(f"BioASQ file not found: {target}")

    payload = json.loads(target.read_text(encoding="utf-8"))
    questions = (
        payload
        if isinstance(payload, list)
        else payload.get("questions")
        if isinstance(payload, dict)
        else None
    )
    if not isinstance(questions, list):
        raise BenchmarkError("BioASQ input must be a list or an object with a questions list")
    items: list[QuestionItem] = []
    for index, record in enumerate(questions):
        ideal = record.get("ideal_answer")
        if isinstance(ideal, list):
            ideal = ideal[0] if ideal else None
        items.append(
            QuestionItem(
                question_id=str(record.get("id") or f"bioasq_{index:05d}"),
                question=record.get("body", ""),
                reference_answer=ideal if isinstance(ideal, str) else None,
                relevant_sources=[],
                category=record.get("type", "bioasq"),
                reference_sources=record.get("documents") or [],
                reference_evidence=[
                    snippet["text"]
                    for snippet in record.get("snippets") or []
                    if isinstance(snippet.get("text"), str)
                ],
                metadata={
                    "exact_answer": record.get("exact_answer"),
                    "ideal_answer": record.get("ideal_answer"),
                    "snippets": record.get("snippets"),
                    "version": record.get("version"),
                },
            )
        )
        if limit and len(items) >= limit:
            break
    logger.info("Loaded %d BioASQ item(s) from %s", len(items), target)
    return items


LOADERS: dict[str, Callable[..., list[QuestionItem]]] = {
    "starter": load_starter,
    "pubmedqa": load_pubmedqa,
    "medqa": load_medqa,
    "bioasq": load_bioasq,
}


def benchmark_path(name: str, path: Path | None = None) -> Path:
    """Resolve the exact input consumed by a benchmark adapter."""
    if path is not None:
        return Path(path)
    if name == "starter":
        return config.HEALTHCARE_DATASET_CSV
    filenames = {"pubmedqa": "ori_pqal.json", "medqa": "test.jsonl"}
    if name not in filenames:
        raise BenchmarkError(f"An explicit dataset path is required for {name!r}")
    return _dataset_dir(name) / filenames[name]


def load_benchmark(
    name: str, path: Path | None = None, limit: int | None = None
) -> list[QuestionItem]:
    """Load a benchmark by name. Raises :class:`BenchmarkError` for unknown names."""
    key = name.lower()
    if key not in LOADERS:
        raise BenchmarkError(f"Unknown benchmark {name!r}. Available: {', '.join(sorted(LOADERS))}")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise BenchmarkError("Question limit must be a positive integer")
    try:
        items = LOADERS[key](path=path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise BenchmarkError(f"Invalid {key} input: {exc}") from exc
    seen: set[str] = set()
    for item in items:
        if (
            not item.question_id.strip()
            or item.question_id in seen
            or not isinstance(item.question, str)
            or not item.question.strip()
        ):
            raise BenchmarkError(f"Invalid question or duplicate ID: {item.question_id!r}")
        seen.add(item.question_id)
    if not items:
        raise BenchmarkError(f"Dataset {key!r} contains no eligible questions")
    return items[:limit]


def describe(name: str) -> BenchmarkSpec:
    """Return the licensing/citation metadata for a benchmark."""
    key = name.lower()
    if key not in BENCHMARKS:
        raise BenchmarkError(f"Unknown benchmark {name!r}")
    return BENCHMARKS[key]
