"""Rank-preserving context selection and output-format diagnostics."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from prompts import format_context_chunks
from research import normalize

if TYPE_CHECKING:
    from rag_pipeline import RetrievedChunk


def context_counter(tokenizer_path: str | None) -> tuple[Callable[[str], int], str]:
    if tokenizer_path is None:
        return lambda text: len(text.encode("utf-8")), "utf8_bytes_proxy"
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids), "local_tokenizer"


def select_context(
    candidates: Sequence[RetrievedChunk],
    *,
    top_k: int,
    budget: int | None,
    deduplicate: bool,
    count: Callable[[str], int],
) -> tuple[list[RetrievedChunk], list[dict], int | None]:
    """Preserve rank order, count the rendered passage block and record each decision."""
    selected: list[RetrievedChunk] = []
    decisions = []
    seen: set[str] = set()
    if budget is not None and count(format_context_chunks([])) > budget:
        raise ValueError("Context budget is too small for the empty-context sentinel")
    for rank, chunk in enumerate(candidates, 1):
        key = normalize(chunk.text)
        if deduplicate and key in seen:
            reason = "duplicate_text"
        elif len(selected) == top_k:
            reason = "top_k"
        elif (
            budget is not None
            and count(format_context_chunks([*(item.text for item in selected), chunk.text]))
            > budget
        ):
            reason = "context_budget"
        else:
            reason = "selected"
            selected.append(chunk)
            seen.add(key)
        decisions.append(
            {
                "candidate_rank": chunk.candidate_rank or rank,
                "passage_id": chunk.passage_id,
                "document_id": chunk.document_id,
                "score": chunk.score,
                "section": chunk.section_type,
                "reason": reason,
                "citation_rank": len(selected) if reason == "selected" else None,
            }
        )
    used = (
        count(format_context_chunks([item.text for item in selected]))
        if budget is not None
        else None
    )
    return selected, decisions, used


def answer_flags(
    text: str,
    *,
    expected_language: str | None,
    labels: tuple[str, ...] = (),
    passage_count: int = 0,
    finish_reason: str | None = None,
) -> list[str]:
    flags = []
    answer = text.strip()
    if not answer:
        flags.append("empty_answer")
    elif answer.casefold() == "abstain":
        flags.append("abstention")
    elif labels and answer.casefold() not in {label.casefold() for label in labels}:
        flags.append("invalid_native_label")
    prose = re.sub(r"\[Source\s+[^\]]*\]", "", answer, flags=re.I)
    letters = [char for char in prose if char.isalpha()]
    if expected_language == "en" and letters:
        non_latin = sum(
            not (char.isascii() or "LATIN" in unicodedata.name(char, "")) for char in letters
        )
        if non_latin >= 3 and 2 * non_latin >= len(letters):
            flags.append("unexpected_language_script")
    for citation in re.findall(r"\[Source\s+([^\]]*)\]", answer, flags=re.I):
        if not re.fullmatch(r"[0-9]{1,6}", citation):
            flags.append("malformed_citation")
        elif not 1 <= int(citation) <= passage_count:
            flags.append("unresolvable_citation")
    if finish_reason == "length":
        flags.append("truncated")
    return list(dict.fromkeys(flags))
