"""Synthetic fixtures for post-pilot retrieval and output invariants."""

from __future__ import annotations

from dataclasses import replace

import pytest

import config
from context_selection import answer_flags, context_counter, select_context
from corpus_preprocessing import DEFAULT_EXCLUDED, jats_sections, plain_sections, processed_sections
from llm_baseline import BaselineLLM, EmptyModelAnswer
from rag_pipeline import RAGPipeline, RetrievedChunk
from research import controlled_prompt

XML = """<article><front><article-meta><article-id pub-id-type="pmc">PMC123</article-id>
<abstract><p>Abstract evidence.</p></abstract></article-meta></front>
<body><sec sec-type="methods"><title>Methods</title><p>Methods include <xref>8</xref>.</p></sec>
<sec><title>Results</title><p>Results matter. <ref-list><ref>Bibliography decoy.</ref></ref-list></p>
<table-wrap><caption><p>Table details.</p></caption><table><tr><th>Measurement</th><th>Value</th></tr>
<tr><td>Quality</td><td>High</td></tr></table></table-wrap>
<fig><caption><p>Figure details.</p></caption></fig></sec>
<sec><title>Empty</title></sec></body><back><ack><p>Acknowledgment.</p></ack>
<sec sec-type="coi"><p>Conflict statement.</p></sec>
<supplementary-material><p>Supplementary evidence.</p></supplementary-material></back></article>"""


def test_structured_legacy_vs_clean_and_provenance():
    sections, article = jats_sections(XML)
    kept, audit = processed_sections(
        sections,
        DEFAULT_EXCLUDED,
        source_hash="fixture",
        method="jats_section",
        article_id=article,
    )
    legacy, _ = jats_sections(XML, legacy=True)
    assert "Bibliography decoy" in legacy[0].text
    assert article == "PMC123"
    assert {"abstract", "methods", "results", "table", "figure", "supplement"} <= {
        item.kind for item in kept
    }
    assert "Methods include 8." in " ".join(item.text for item in kept)
    assert any("Measurement | Value" in item.text for item in kept if item.kind == "table")
    assert audit["excluded_types"] == {"references": 1, "acknowledgments": 1, "conflict": 1}
    assert audit["original_sha256"] == "fixture" and audit["processed_sha256"] != "fixture"
    assert audit["removed_characters"] > 0 and audit["removed_word_tokens_estimate"] > 0


def test_jats_rejects_entity_declarations_and_multiple_articles():
    with pytest.raises(ValueError, match="entity"):
        jats_sections('<!DOCTYPE article [<!ENTITY n "text">]><article/>')
    with pytest.raises(ValueError, match="exactly one"):
        jats_sections("<articles><article/><article/></articles>")


@pytest.mark.parametrize(
    ("text", "method"),
    [
        ("Body [1].\nReferences\n1. Alpha\n2. Beta", "heuristic_reference_tail"),
        ("Body with references in a sentence.", "structure_unverified"),
        ("Body\nReferences\n1. Alpha\n2. Beta\nResults\nRetain these.", "structure_unverified"),
    ],
)
def test_plain_fallback(text, method):
    sections, observed = plain_sections(text)
    assert observed == method
    assert sections[0].text.startswith("Body")
    assert len(sections) == (2 if method.startswith("heuristic") else 1)


def test_section_and_legacy_ids_are_stable(tmp_path):
    pytest.importorskip("langchain_text_splitters")
    pytest.importorskip("langchain_community")
    src = tmp_path / "sample.xml"
    src.write_text(XML)
    pipe = RAGPipeline(
        chunking_config=replace(config.CHUNKING_CONFIG, chunk_size=64, chunk_overlap=8)
    )
    first = pipe.load_and_chunk_documents([str(src)])
    second = pipe.load_and_chunk_documents([str(src)])
    assert [item.metadata["passage_id"] for item in first] == [
        item.metadata["passage_id"] for item in second
    ]
    assert len({item.metadata["passage_id"] for item in first}) == len(first)
    assert all(len(chunk.page_content) <= 64 for chunk in first)
    assert all(chunk.metadata["article_id"] == "PMC123" for chunk in first)
    assert all("Bibliography" not in chunk.page_content for chunk in first)
    assert any(chunk.metadata["section_type"] == "methods" for chunk in first)


def test_budget_and_normalized_dedup_preserve_rank_and_citation():
    entries = [
        RetrievedChunk("First passage", "fixture", None, 0.9, passage_id="p1"),
        RetrievedChunk("First PASSAGE!", "fixture", None, 0.8, passage_id="p2"),
        RetrievedChunk("Oversized " * 100, "fixture", None, 0.7, passage_id="p3"),
        RetrievedChunk("末 tail", "fixture", None, 0.6, passage_id="p4"),
    ]
    count, unit = context_counter(None)
    chosen, decisions, used = select_context(
        entries,
        top_k=2,
        budget=64,
        deduplicate=True,
        count=count,
    )
    assert [record.passage_id for record in chosen] == ["p1", "p4"]
    assert [record["reason"] for record in decisions] == [
        "selected",
        "duplicate_text",
        "context_budget",
        "selected",
    ]
    assert [record["citation_rank"] for record in decisions] == [1, None, None, 2]
    assert unit == "utf8_bytes_proxy" and used is not None and used <= 64
    with pytest.raises(ValueError, match="sentinel"):
        select_context([], top_k=2, budget=1, deduplicate=False, count=count)


def test_language_and_quality_flags_do_not_rewrite_output():
    closed, question = controlled_prompt("Fixture question?", expected_language="en")
    rag, with_context = controlled_prompt("Fixture question?", "Context", expected_language="en")
    assert closed == rag and "Answer in English." in closed
    assert "Context" not in question and with_context.endswith("Context")
    text = "回答示例文本 [Source 2] [Source bad]"
    assert set(
        answer_flags(
            text,
            expected_language="en",
            labels=("yes", "no"),
            passage_count=1,
            finish_reason="length",
        )
    ) == {
        "unexpected_language_script",
        "invalid_native_label",
        "unresolvable_citation",
        "malformed_citation",
        "truncated",
    }
    assert answer_flags("ABSTAIN", expected_language="en") == ["abstention"]
    assert answer_flags(" ", expected_language="en") == ["empty_answer"]
    assert answer_flags("yes", expected_language="en", labels=("yes", "no")) == []


def test_blank_provider_output_remains_distinguishable(monkeypatch):
    provider = BaselineLLM()
    monkeypatch.setattr(provider, "_dispatch", lambda *args: "  ")
    with pytest.raises(EmptyModelAnswer) as exc:
        provider.answer("Fixture?")
    assert exc.value.raw_answer == "  "


def test_local_exact_tokenizer_counts_rendered_block(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    model = tokenizers.models.WordLevel({"[UNK]": 0, "Hello": 1}, unk_token="[UNK]")
    tokenizer = tokenizers.Tokenizer(model)
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "test-tokenizer.json"
    tokenizer.save(str(path))
    count, method = context_counter(str(path))
    assert method == "local_tokenizer" and count("Hello Hello") == 2


def test_pdf_fallback_with_mock_extractor(tmp_path, monkeypatch):
    loaders = pytest.importorskip("langchain_community.document_loaders")
    pytest.importorskip("langchain_text_splitters")
    from langchain_core.documents import Document

    class Loader:
        def __init__(self, path):
            self.path = path

        def load(self):
            return [
                Document(
                    page_content="Substantive paragraph.\nReferences\n1. A\n2. B",
                    metadata={"page": 0},
                )
            ]

    monkeypatch.setattr(loaders, "PyPDFLoader", Loader)
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"synthetic test")
    rag = RAGPipeline(chunking_config=replace(config.CHUNKING_CONFIG, preprocessing="clean"))
    chunks = rag.load_and_chunk_documents([str(path)])
    assert [chunk.page_content for chunk in chunks] == ["Substantive paragraph."]
    assert rag.preprocessing_records[0]["method"] == "heuristic_reference_tail"
    assert rag.preprocessing_records[0]["excluded_types"] == {"references": 1}


def test_answer_wrapper_retains_provider_whitespace(monkeypatch):
    provider = BaselineLLM()
    monkeypatch.setattr(provider, "_dispatch", lambda *args: "  yes\n")
    response = provider.answer("Fixture?")
    assert response.answer == "yes"
    assert response.raw_answer == "  yes\n"
