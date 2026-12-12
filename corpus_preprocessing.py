"""Versioned structure-aware corpus extraction without rewriting source files."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

from research import text_hash

VERSION = "1"
DEFAULT_EXCLUDED = ("references", "acknowledgments", "funding", "conflict")
KINDS = {
    "abstract": "abstract",
    "intro": "introduction",
    "introduction": "introduction",
    "background": "introduction",
    "methods": "methods",
    "materials and methods": "methods",
    "results": "results",
    "discussion": "discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "ref-list": "references",
    "references": "references",
    "bibliography": "references",
    "ack": "acknowledgments",
    "acknowledgments": "acknowledgments",
    "acknowledgements": "acknowledgments",
    "funding": "funding",
    "funding-group": "funding",
    "coi": "conflict",
    "conflict of interest": "conflict",
    "conflicts of interest": "conflict",
    "competing interests": "conflict",
    "supplementary material": "supplement",
    "supplementary-material": "supplement",
    "table-wrap": "table",
    "fig": "figure",
}
SECTION_TYPES = {*KINDS.values(), "other"}
CONTAINERS = {
    "sec",
    "ref-list",
    "ack",
    "funding-group",
    "fn",
    "fig",
    "table-wrap",
    "supplementary-material",
    "boxed-text",
    "p",
}


@dataclass(frozen=True)
class Section:
    identifier: str
    kind: str
    heading: str
    text: str


def _text(node: ET.Element) -> str:
    return " ".join("".join(node.itertext()).split())


def jats_sections(payload: str, *, legacy: bool = False) -> tuple[list[Section], str | None]:
    if re.search(r"<!\s*ENTITY", payload, re.I):
        raise ValueError("JATS entity definitions are unsupported")
    root = ET.fromstring(payload)
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    articles = [root] if root.tag == "article" else root.findall("./article")
    if len(articles) != 1:
        raise ValueError("Each JATS file must contain exactly one article")
    article = articles[0]
    identifier = next(
        (
            item.text
            for item in article.findall("./front/article-meta/article-id")
            if item.get("pub-id-type") in {"pmc", "pmcid"}
        ),
        None,
    )
    if legacy:
        text = "\n\n".join(
            " ".join(node.itertext())
            for tag in ("abstract", "body")
            if (node := article.find(f".//{tag}")) is not None
        )
        text = re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()
        return [Section("legacy", "other", "", text)] if text else [], identifier

    sections: list[Section] = []

    def emit(path: str, kind: str, heading: str, blocks: list[str]) -> None:
        text = "\n\n".join(block for block in blocks if block)
        if text:
            sections.append(Section(path, kind, heading, text))

    def visit(
        node: ET.Element, path: str, inherited: str = "other", parent_heading: str = ""
    ) -> None:
        title = node.find("title")
        heading = _text(title) if title is not None else ""
        kind = next(
            (
                KINDS[key]
                for value in (node.tag, node.get("sec-type", ""), node.get("fn-type", ""), heading)
                if (key := value.lower().strip()) in KINDS
            ),
            inherited,
        )
        heading = heading or parent_heading
        if kind in DEFAULT_EXCLUDED:
            emit(path, kind, heading, [_text(node)])
            return
        caption = node.find("caption")
        if node.tag == "fig":
            emit(path, kind, heading, [_text(caption)] if caption is not None else [])
            return
        if node.tag == "table-wrap":
            rows = [
                " | ".join(_text(cell) for cell in row if cell.tag in {"td", "th"})
                for row in node.findall(".//tr")
            ]
            emit(
                path,
                kind,
                heading,
                [
                    *([_text(caption)] if caption is not None else []),
                    "\n".join(rows),
                    *map(_text, node.findall("./table-wrap-foot")),
                ],
            )
            return
        blocks = []
        if node.text and node.text.strip():
            blocks.append(node.text.strip())
        for index, child in enumerate(node):
            nested = child.tag in CONTAINERS - {"p"} or (
                child.tag == "p" and any(item.tag in CONTAINERS - {"p"} for item in child)
            )
            if nested:
                emit(f"{path}.{index}", kind, heading, blocks)
                blocks = []
                visit(child, f"{path}/{index}", kind, heading)
            elif child.tag != "title":
                blocks.append(_text(child))
            if child.tail and child.tail.strip():
                blocks.append(child.tail.strip())
        emit(f"{path}.end", kind, heading, blocks)

    for path in ("front/article-meta/abstract", "body", "back", "front/article-meta/funding-group"):
        for index, node in enumerate(article.findall(f"./{path}")):
            visit(node, f"{path}/{index}")
    return sections, identifier


def plain_sections(text: str) -> tuple[list[Section], str]:
    """Require a terminal heading and multiple numbered entries before removing a tail."""
    for heading in reversed(
        list(re.finditer(r"(?im)^[ \t]*(?:references|bibliography)[ \t]*$", text))
    ):
        tail = text[heading.end() :]
        if any(line.strip().lower() in KINDS for line in tail.splitlines()):
            continue
        if len(re.findall(r"(?m)^\s*(?:\[\d+\]|\d+[.)])\s+\S", tail)) >= 2:
            return [
                Section("body", "other", "", text[: heading.start()].strip()),
                Section("references", "references", "", text[heading.start() :].strip()),
            ], "heuristic_reference_tail"
    return [Section("body", "other", "", text)], "structure_unverified"


def processed_sections(
    sections: list[Section],
    excluded: tuple[str, ...],
    *,
    source_hash: str,
    method: str,
    article_id: str | None,
) -> tuple[list[Section], dict]:
    kept = [
        section for section in sections if section.text.strip() and section.kind not in excluded
    ]
    removed = [section for section in sections if section.kind in excluded]
    return kept, {
        "version": VERSION,
        "method": method,
        "original_sha256": source_hash,
        "processed_sha256": text_hash("\n\n".join(section.text for section in kept)),
        "article_id": article_id,
        "excluded_types": dict(Counter(section.kind for section in removed)),
        "removed_characters": sum(len(section.text) for section in removed),
        "removed_word_tokens_estimate": sum(
            len(re.findall(r"\w+", section.text)) for section in removed
        ),
        "retained_sections": [section.identifier for section in kept],
    }
