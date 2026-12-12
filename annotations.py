"""Independent reference import, blinded export, and human scoring utilities."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

from run_artifacts import atomic_json, read_jsonl

if TYPE_CHECKING:
    from harness import QuestionItem


def apply_reference_annotations(items: Sequence[QuestionItem], path: Path) -> None:
    """Load a versioned sidecar keyed by question ID. No annotation is inferred."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Expected reference annotation schema_version 1")
    records = payload.get("questions")
    if not isinstance(records, dict) or not payload.get("revision"):
        raise ValueError("Annotations require a revision and question records")
    by_id = {item.question_id: item for item in items}
    if set(records) - set(by_id):
        raise ValueError("Reference annotations contain unknown question IDs")
    for question_id, record in records.items():
        item = by_id[question_id]
        for key in ("gold_facts", "reference_evidence", "reference_sources"):
            if key not in record:
                continue
            values = record[key]
            if not isinstance(values, list) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"{question_id}: {key} must be a list of nonempty strings")
            setattr(item, key, values)
        if "reference_answer" in record:
            value = record["reference_answer"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{question_id}: invalid reference_answer")
            item.reference_answer = value
        if "answerable" in record:
            value = record["answerable"]
            if value is not None and type(value) is not bool:
                raise ValueError(f"{question_id}: answerable must be boolean or null")
            item.answerable = value
        for key in ("document_judgments", "passage_judgments"):
            if key not in record:
                continue
            values = record[key]
            if not isinstance(values, dict) or any(
                not name.strip() or type(value) is not int or not 0 <= value <= 10
                for name, value in values.items()
            ):
                raise ValueError(f"{question_id}: {key} must map IDs to integer grades [0, 10]")
            setattr(item, key, values)


def export_blind(run_dir: Path, output: Path, *, seed: int, limit: int | None = None) -> None:
    """Sample available paired answers by question and write a private identity key."""
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    records = read_jsonl(run_dir / "raw_outputs.jsonl")
    sources = read_jsonl(run_dir / "scoring_inputs.jsonl")
    if not records or not sources:
        raise ValueError("Export needs saved outputs and licensed scoring inputs")
    by_question: dict[str, dict] = {}
    for record in records:
        arms = by_question.setdefault(record["question_id"], {})
        if record["arm"] in arms:
            raise ValueError("Export requires one answer per arm and question")
        arms[record["arm"]] = record
    source_by_id = {record["question_id"]: record for record in sources}
    rng = Random(seed)
    eligible = sorted(
        key
        for key, arms in by_question.items()
        if set(arms) == {"LLM", "RAG"} and key in source_by_id
    )
    rng.shuffle(eligible)
    if not eligible:
        raise ValueError("No complete pairs eligible for annotation")
    sample = [answer for key in eligible[:limit] for answer in by_question[key].values()]
    rng.shuffle(sample)
    public, private = [], {}
    for index, record in enumerate(sample, 1):
        blind_id = f"answer-{index:06d}"
        reference = source_by_id[record["question_id"]]
        public.append(
            {
                "blind_id": blind_id,
                "question": reference["question"],
                "answer": record["answer"],
                "reference_answer": reference["reference_answer"],
                "reference_evidence": reference["reference_evidence"],
                "gold_facts": reference["gold_facts"],
            }
        )
        private[blind_id] = {key: record[key] for key in ("question_id", "arm", "run_id")}
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    atomic_json(output / "blinded.json", {"schema_version": 1, "answers": public})
    atomic_json(output / "private_key.json", {"schema_version": 1, "seed": seed, "ids": private})


def annotation_metrics(annotation: dict) -> dict[str, float | None]:
    """Calculate metrics from declared human labels on one answer."""
    facts = annotation.get("facts", {})
    claims = annotation.get("claims", {})
    if any(
        value not in {"supported", "missing", "contradicted", "unassessable"}
        for value in facts.values()
    ) or any(
        value not in {"supported", "unsupported", "contradicted", "unassessable"}
        for value in claims.values()
    ):
        raise ValueError("Unrecognized fact or claim label")
    eligible_facts = [value for value in facts.values() if value != "unassessable"]
    eligible_claims = [value for value in claims.values() if value != "unassessable"]
    metrics = {
        "gold_fact_coverage": eligible_facts.count("supported") / len(eligible_facts)
        if eligible_facts
        else None,
        "gold_fact_contradiction": eligible_facts.count("contradicted") / len(eligible_facts)
        if eligible_facts
        else None,
        "claim_support": eligible_claims.count("supported") / len(eligible_claims)
        if eligible_claims
        else None,
        "unsupported_claim_proportion": eligible_claims.count("unsupported") / len(eligible_claims)
        if eligible_claims
        else None,
        "claim_contradiction": eligible_claims.count("contradicted") / len(eligible_claims)
        if eligible_claims
        else None,
    }
    if "correctness" in annotation:
        value = annotation["correctness"]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Human correctness must be a finite value in [0, 1]")
        metrics["human_correctness"] = float(value)
    if "citation_claims" in annotation:
        claims_with_citations = annotation["citation_claims"]
        supports = total_assessed = required = covered = 0
        for claim in claims_with_citations.values():
            if type(claim.get("required")) is not bool:
                raise ValueError("Citation claims require a boolean required flag")
            labels = list(claim["citations"].values())
            if any(label not in {"supports", "unsupported", "unassessable"} for label in labels):
                raise ValueError("Invalid citation alignment label")
            supports += labels.count("supports")
            total_assessed += sum(label != "unassessable" for label in labels)
            required += int(claim["required"])
            covered += int(claim["required"] and "supports" in labels)
        metrics["human_citation_support"] = supports / total_assessed if total_assessed else None
        metrics["human_citation_completeness"] = covered / required if required else None
    return metrics


def cohens_kappa(left: Sequence[str], right: Sequence[str]) -> float | None:
    if len(left) != len(right):
        raise ValueError("Agreement requires aligned items")
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    expected = sum(left.count(label) * right.count(label) for label in set(left) | set(right))
    expected_probability = expected / len(left) ** 2
    return (
        (observed - expected_probability) / (1 - expected_probability)
        if expected_probability < 1
        else None
    )


def score_annotations(path: Path, key_path: Path) -> dict:
    """Validate annotations and report independent agreement and adjudicated scores."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = json.loads(key_path.read_text(encoding="utf-8"))["ids"]
    if payload.get("schema_version") != 1 or not payload.get("revision"):
        raise ValueError("Expected versioned human annotations")
    independent: dict[str, dict] = {}
    adjudicated = {}
    seen = set()
    for row in payload["annotations"]:
        blind, annotator = row["blind_id"], row["annotator_id"]
        if blind not in keys or not isinstance(annotator, str) or not annotator.strip():
            raise ValueError("Unknown blind ID or invalid annotator ID")
        key = (blind, annotator)
        if key in seen:
            raise ValueError("Duplicate annotator and answer")
        seen.add(key)
        scores = annotation_metrics(row)
        if row.get("adjudicated"):
            if blind in adjudicated:
                raise ValueError("Multiple adjudications for one answer")
            adjudicated[blind] = {**keys[blind], "annotator_id": annotator, **scores}
            continue
        observations = independent.setdefault(annotator, {})
        for field in ("facts", "claims"):
            for claim_id, label in row.get(field, {}).items():
                observations[(blind, field, claim_id)] = label
    agreement = []
    annotators = sorted(independent)
    for index, left in enumerate(annotators):
        for right in annotators[index + 1 :]:
            a, b = independent[left], independent[right]
            for field in ("facts", "claims"):
                shared = sorted(key for key in a.keys() & b.keys() if key[1] == field)
                agreement.append(
                    {
                        "left": left,
                        "right": right,
                        "rubric": field,
                        "n": len(shared),
                        "disagreements": sum(a[key] != b[key] for key in shared),
                        "cohens_kappa": cohens_kappa(
                            [a[key] for key in shared], [b[key] for key in shared]
                        ),
                    }
                )
    return {
        "revision": payload["revision"],
        "agreement": agreement,
        "adjudicated_scores": list(adjudicated.values()),
    }


def calibrate_judge(human_report: dict, judge_records: Sequence[dict]) -> dict:
    """Compare matched question correctness ratings without imputing absent labels."""
    judged: dict[tuple[str, str, str], float] = {}
    for record in judge_records:
        value = record.get("scores", {}).get("correctness")
        if type(value) not in (int, float) or not 0 <= value <= 1:
            continue
        key = tuple(record[field] for field in ("run_id", "question_id", "arm"))
        if key in judged:
            raise ValueError("Duplicate judge record")
        judged[(key[0], key[1], key[2])] = float(value)
    human_count = 0
    differences = []
    for record in human_report["adjudicated_scores"]:
        value = record.get("human_correctness")
        if value is None:
            continue
        human_count += 1
        key = tuple(record[field] for field in ("run_id", "question_id", "arm"))
        judge_value = judged.get((key[0], key[1], key[2]))
        if judge_value is not None:
            differences.append(judge_value - value)
    n = len(differences)
    return {
        "human_revision": human_report["revision"],
        "human_rated": human_count,
        "matched": n,
        "judge_coverage": n / human_count if human_count else None,
        "mean_absolute_error": sum(abs(value) for value in differences) / n if n else None,
        "mean_signed_error": sum(differences) / n if n else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    export = modes.add_parser("export")
    export.add_argument("run_dir", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--seed", type=int, required=True)
    export.add_argument("--limit", type=int)
    score = modes.add_parser("score")
    score.add_argument("annotations", type=Path)
    score.add_argument("private_key", type=Path)
    calibrate = modes.add_parser("calibrate")
    calibrate.add_argument("human_report", type=Path)
    calibrate.add_argument("judge_records", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export_blind(args.run_dir, args.output, seed=args.seed, limit=args.limit)
    elif args.command == "score":
        print(json.dumps(score_annotations(args.annotations, args.private_key), indent=2))
    else:
        human = json.loads(args.human_report.read_text(encoding="utf-8"))
        print(json.dumps(calibrate_judge(human, read_jsonl(args.judge_records)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
