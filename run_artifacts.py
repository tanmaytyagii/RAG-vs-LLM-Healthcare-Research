"""Durable run lifecycle and append-only records for a single writer."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from research import fingerprint


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data) -> None:
    """Publish a JSON object only after its complete contents are on disk."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class RunArtifacts:
    """Reserve a run directory and persist each attempt transition before proceeding."""

    def __init__(
        self, directory: Path, run_id: str, *, experiment: str, dataset: str, fixture: bool = False
    ) -> None:
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.directory = directory
        self.identity = {
            "schema_version": 1,
            "run_id": run_id,
            "experiment": experiment,
            "dataset": dataset,
            "fixture": fixture,
        }
        self.status("running")

    def status(self, state: str) -> None:
        atomic_json(
            self.directory / "run_status.json",
            {
                **self.identity,
                "status": state,
                "updated_utc": utc_now(),
            },
        )

    def append(self, artifact: str, record: dict) -> None:
        payload = json.dumps(
            {**self.identity, "timestamp_utc": utc_now(), **record}, allow_nan=False
        )
        with (self.directory / f"{artifact}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def plan(self, question_ids: Iterable[str]) -> None:
        for question_id in question_ids:
            for arm in ("LLM", "RAG"):
                self.append(
                    "attempts",
                    {
                        "question_id": question_id,
                        "arm": arm,
                        "attempt": 1,
                        "status": "planned",
                    },
                )

    def close_unfinished(self) -> None:
        latest = {
            (entry["question_id"], entry["arm"]): entry
            for entry in read_jsonl(self.directory / "attempts.jsonl")
        }
        for entry in latest.values():
            if entry["status"] not in {"running", "planned"}:
                continue
            record = {key: entry[key] for key in ("question_id", "arm", "attempt")}
            self.append(
                "attempts",
                {
                    **record,
                    "ended_utc": utc_now(),
                    "status": "aborted" if entry["status"] == "running" else "skipped",
                },
            )

    def checksums(self) -> None:
        paths = sorted(
            p
            for p in self.directory.rglob("*")
            if p.is_file() and p.name not in {"artifact_checksums.json", "run_status.json"}
        )
        atomic_json(
            self.directory / "artifact_checksums.json",
            {p.relative_to(self.directory).as_posix(): fingerprint(p) for p in paths},
        )


def read_jsonl(path: Path) -> list[dict]:
    """Read records, tolerating only a torn last line in an interrupted run."""
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    return records


def rescore(directory: Path) -> Path:
    """Rescore saved answers with local objective scorers and retain the original audit trail."""
    from evaluation import results_to_dataframe, score_answer
    from native_output import LABEL, parse
    from research import citation_resolution, retrieval_at_k

    checksums = json.loads((directory / "artifact_checksums.json").read_text(encoding="utf-8"))
    for name in ("raw_outputs.jsonl", "scoring_inputs.jsonl", "manifest.json"):
        path = directory / name
        if path.is_symlink() or not path.is_file() or checksums.get(name) != fingerprint(path):
            raise ValueError(f"Required rescoring input is unavailable or changed: {name}")
    result_records = read_jsonl(directory / "raw_outputs.jsonl")
    joined = {
        (record["question_id"], record["arm"]): record
        for record in read_jsonl(directory / "scoring_inputs.jsonl")
    }
    retrieved: dict[tuple[str, str], list[dict]] = {}
    path = directory / "retrieval_records.jsonl"
    if path.exists():
        if path.is_symlink() or checksums.get(path.name) != fingerprint(path):
            raise ValueError("Retrieval records failed checksum verification")
        for record in read_jsonl(path):
            retrieved.setdefault((record["question_id"], record["arm"]), []).append(record)
    details = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["details"]
    rows = []
    for raw in result_records:
        key = raw["question_id"], raw["arm"]
        if key not in joined or not isinstance(raw["answer"], str):
            continue
        source = joined[key]
        row = score_answer(
            run_id=raw["run_id"],
            question_id=key[0],
            system=key[1],
            question=source["question"],
            answer=raw["answer"],
            evidence=source["reference_evidence"],
            reference_answer=source["reference_answer"],
            native_label=source["native_label"] if details["task"] == "native" else None,
            answerable=source.get("answerable"),
            standardized_abstention=details["experiment"] == "controlled",
        )
        if details["task"] == "native" and "native_contract" in details:
            _, parsed = parse(
                raw["answer"], tuple(source["allowed_labels"]), details["native_contract"] or LABEL
            )
            row.native_correctness = float(
                (parsed or "").casefold() == source["native_label"].casefold()
            )
        if key[1] == "RAG":
            passages = sorted(retrieved.get(key, ()), key=lambda record: record["rank"])
            row.citation_resolution = citation_resolution(row.answer, len(passages))
            for prefix, field, labels in (
                ("retrieval", "document_id", source["document_judgments"]),
                ("passage", "passage_id", source["passage_judgments"]),
            ):
                ids = [record[field] for record in passages if record.get(field)]
                for metric, value in retrieval_at_k(ids, labels, details["retrieval_k"]).items():
                    setattr(row, f"{prefix}_{metric}", value)
        rows.append(row)
    if not rows:
        raise ValueError("No saved answers have retained scoring inputs")
    target = directory / "rescored_metrics.csv"
    with target.open("x", encoding="utf-8", newline="") as stream:
        results_to_dataframe(rows).to_csv(stream, index=False)
    return target
