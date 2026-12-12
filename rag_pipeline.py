"""
rag_pipeline.py
================
Retrieval-Augmented Generation (RAG) system for healthcare question
answering, implementing the pipeline described in Section III-B of the
source paper:

    PDFs -> Chunking -> Embeddings -> FAISS -> Retriever -> Llama 3 -> Answer

Stages:
  1. PDF ingestion       (PyPDFLoader via LangChain, or raw pypdf fallback)
  2. Text chunking        (RecursiveCharacterTextSplitter)
  3. Embedding generation (HuggingFace / SentenceTransformers)
  4. FAISS vector store   (build, persist, load)
  5. Semantic retrieval   (top-k similarity search)
  6. Context injection    (prompts.RAG_USER_TEMPLATE)
  7. Answer generation    (reuses llm_baseline backends for a fair
                           apples-to-apples comparison against the
                           non-retrieval baseline)

Usage:
    from rag_pipeline import RAGPipeline

    rag = RAGPipeline()
    rag.ingest_pdfs(["data/sample_medical_papers/diabetes_guideline.pdf"])
    response = rag.answer("What is the first-line treatment for type 2 diabetes?")
    print(response.answer)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import config
import prompts
from llm_baseline import BaselineLLM, LLMBackendError, generation_usage
from logging_utils import get_logger
from research import controlled_prompt, fingerprint, text_hash

logger = get_logger(__name__)


class IngestionError(RuntimeError):
    """Raised when PDF loading or chunking fails."""


class VectorStoreError(RuntimeError):
    """Raised when FAISS index build/load/save operations fail."""


@dataclass
class RetrievedChunk:
    """A single retrieved passage with provenance metadata."""

    text: str
    source: str
    page: int | None
    score: float
    document_id: str | None = None
    passage_id: str | None = None


@dataclass
class RAGResponse:
    """Container for a single RAG generation result."""

    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    latency_seconds: float = 0.0
    retrieval_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    system_prompt_sha256: str | None = None
    user_prompt_sha256: str | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    context_sha256: str | None = None
    usage: dict | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def source_list(self) -> list[str]:
        return [c.source for c in self.retrieved_chunks]


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline for healthcare QA.

    The pipeline lazily imports `langchain`, `langchain_community`, and
    `sentence_transformers` so that the rest of the codebase (e.g. the
    baseline LLM or evaluation utilities) can run without these heavier
    dependencies installed.
    """

    def __init__(
        self,
        chunking_config: config.ChunkingConfig | None = None,
        embedding_config: config.EmbeddingConfig | None = None,
        retrieval_config: config.RetrievalConfig | None = None,
        generator: BaselineLLM | None = None,
    ) -> None:
        self.chunk_cfg = chunking_config or config.CHUNKING_CONFIG
        self.embed_cfg = embedding_config or config.EMBEDDING_CONFIG
        self.retrieval_cfg = retrieval_config or config.RETRIEVAL_CONFIG
        # Reuse BaselineLLM purely as the generation backend so that the
        # RAG arm and the no-retrieval arm use an identical inference
        # backend/model, isolating "retrieval vs. no retrieval" as the
        # only experimental variable.
        self.generator = generator or BaselineLLM()

        self._embeddings = None
        self._vectorstore = None
        self.document_texts: dict[str, str] = {}
        self.corpus_files: list[dict[str, str]] = []
        self.chunk_count = 0
        logger.info(
            "Initialized RAGPipeline (chunk_size=%d, overlap=%d, top_k=%d, embed_model=%s)",
            self.chunk_cfg.chunk_size,
            self.chunk_cfg.chunk_overlap,
            self.retrieval_cfg.top_k,
            self.embed_cfg.model_name,
        )

    # ------------------------------------------------------------------ #
    # Embeddings
    # ------------------------------------------------------------------ #
    @property
    def embeddings(self):
        """Lazily instantiate the HuggingFace embedding model."""
        if self._embeddings is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                try:
                    from langchain_community.embeddings import HuggingFaceEmbeddings
                except ImportError as exc:
                    raise VectorStoreError(
                        "Embedding support requires `pip install langchain-huggingface "
                        "sentence-transformers`."
                    ) from exc
            logger.info("Loading embedding model: %s", self.embed_cfg.model_name)
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embed_cfg.model_name,
                model_kwargs={
                    "device": self.embed_cfg.device,
                    "revision": self.embed_cfg.revision,
                },
                encode_kwargs={"normalize_embeddings": self.embed_cfg.normalize_embeddings},
            )
        return self._embeddings

    # ------------------------------------------------------------------ #
    # Stage 1-2: PDF ingestion + chunking
    # ------------------------------------------------------------------ #
    def load_and_chunk_documents(self, doc_paths: list[str]):
        """Load documents and split them into overlapping text chunks.

        Accepts ``.pdf`` and ``.txt``. Plain text is supported because
        ``scripts/fetch_corpus.py`` builds the reproducible corpus from PubMed Central
        JATS XML, which yields text rather than PDFs; restricting ingestion to PDFs
        would have left that corpus unusable.

        Args:
            doc_paths: Paths to ``.pdf`` or ``.txt`` files on disk.

        Returns:
            List of LangChain Document objects (chunked).

        Raises:
            IngestionError: If a file is missing, unreadable, of an unsupported type,
                or yields no extractable text.
        """
        try:
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_core.documents import Document
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise IngestionError(
                "Document ingestion requires `pip install langchain-community pypdf "
                "langchain-text-splitters`."
            ) from exc

        documents = []
        self.document_texts = {}
        self.corpus_files = []
        for doc_path in doc_paths:
            path = Path(doc_path)
            if not path.is_file() or path.is_symlink():
                raise IngestionError(f"Document not found: {doc_path}")

            if path.name in self.document_texts:
                raise IngestionError(f"Duplicate corpus filename: {path.name}")
            digest = fingerprint(path)
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                try:
                    docs = PyPDFLoader(str(path)).load()
                except Exception as exc:  # noqa: BLE001
                    raise IngestionError(f"Failed to load PDF {doc_path}: {exc}") from exc
            elif suffix == ".txt":
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    raise IngestionError(f"Failed to read {doc_path}: {exc}") from exc
                docs = (
                    [Document(page_content=text, metadata={"page": None})] if text.strip() else []
                )
            else:
                raise IngestionError(
                    f"Unsupported document type {suffix!r} for {doc_path}. Supported: .pdf, .txt"
                )

            if not docs:
                raise IngestionError(f"No content extracted from {path.name}")

            for d in docs:
                d.metadata["source"] = path.name
                d.metadata["document_id"] = digest
            self.document_texts[path.name] = "\n".join(d.page_content for d in docs)
            self.corpus_files.append({"filename": path.name, "sha256": digest})
            documents.extend(docs)
            logger.info("Loaded %d section(s) from %s", len(docs), path.name)

        if not documents:
            raise IngestionError("No text could be extracted from the provided documents.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_cfg.chunk_size,
            chunk_overlap=self.chunk_cfg.chunk_overlap,
            separators=list(self.chunk_cfg.separators),
        )
        chunks = splitter.split_documents(documents)
        positions: dict[str, int] = {}
        for chunk in chunks:
            source = chunk.metadata["source"]
            index = positions.get(source, 0)
            positions[source] = index + 1
            chunk.metadata["passage_id"] = text_hash(
                f"{chunk.metadata['document_id']}:{index}:{chunk.page_content}"
            )
        self.chunk_count = len(chunks)
        if not chunks:
            raise IngestionError("No usable chunks were extracted.")
        logger.info("Split %d page(s) into %d chunk(s)", len(documents), len(chunks))
        return chunks

    # ------------------------------------------------------------------ #
    # Stage 3-4: Embedding + FAISS index build / persist / load
    # ------------------------------------------------------------------ #
    def build_vectorstore(self, chunks) -> None:
        """Embed chunks and build an in-memory FAISS index.

        Args:
            chunks: LangChain Document objects, typically the output of
                load_and_chunk_pdfs().
        """
        try:
            from langchain_community.vectorstores import FAISS
        except ImportError as exc:
            raise VectorStoreError(
                "FAISS support requires `pip install faiss-cpu langchain-community`."
            ) from exc

        if len(chunks) > 10000:
            raise VectorStoreError("Corpus produces more than the supported 10000 index vectors.")
        if not chunks:
            raise VectorStoreError("Cannot build a vector store from zero chunks.")

        logger.info("Embedding %d chunks and building FAISS index...", len(chunks))
        self._vectorstore = FAISS.from_documents(chunks, self.embeddings)
        logger.info("FAISS index built with %d vectors.", len(chunks))

    def persist_vectorstore(self, directory: str | None = None) -> None:
        """Persist text and flat index vectors as JSON without native index deserialization."""
        from run_artifacts import atomic_json

        store = self._vectorstore
        if store is None:
            raise VectorStoreError("No vector store to persist; call build_vectorstore first.")
        target = Path(directory) if directory else config.VECTORSTORE_DIR
        target.mkdir(parents=True, exist_ok=True)
        index = store.index
        if not 0 < index.ntotal <= 10000 or not 0 < index.d <= 4096:
            raise VectorStoreError("Index exceeds local persistence limits")
        documents = [
            store.docstore.search(store.index_to_docstore_id[i]) for i in range(index.ntotal)
        ]
        atomic_json(
            target / f"{self.retrieval_cfg.index_name}.json",
            {
                "schema": 1,
                "embedding": self.embed_cfg.model_name,
                "embedding_revision": self.embed_cfg.revision,
                "normalize": self.embed_cfg.normalize_embeddings,
                "documents": [
                    {"text": doc.page_content, "metadata": doc.metadata} for doc in documents
                ],
                "vectors": index.reconstruct_n(0, index.ntotal).tolist(),
            },
        )

    def load_vectorstore(self, directory: str | None = None) -> None:
        """Read the bounded JSON format. Legacy indexes must be rebuilt from source."""
        try:
            import faiss
            import numpy as np
            from langchain_community.docstore.in_memory import InMemoryDocstore
            from langchain_community.vectorstores import FAISS
            from langchain_core.documents import Document
        except ImportError as exc:
            raise VectorStoreError("Install the retrieval extra to load an index") from exc
        source = Path(directory) if directory else config.VECTORSTORE_DIR
        path = source / f"{self.retrieval_cfg.index_name}.json"
        try:
            if path.is_symlink() or not path.is_file():
                if not path.exists():
                    raise FileNotFoundError(path)
                raise ValueError("Index must be a regular file")
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Index exceeds 64 MiB")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload["schema"] != 1
                or payload["embedding"] != self.embed_cfg.model_name
                or payload.get("embedding_revision") != self.embed_cfg.revision
                or payload["normalize"] != self.embed_cfg.normalize_embeddings
            ):
                raise ValueError("Index schema or embedding configuration mismatch")
            vectors = np.asarray(payload["vectors"], dtype=np.float32)
            documents = payload["documents"]
            if (
                vectors.ndim != 2
                or not 0 < vectors.shape[0] <= 10000
                or not 0 < vectors.shape[1] <= 4096
                or len(documents) != len(vectors)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Invalid index vectors or document count")
            ids = {i: str(i) for i in range(len(documents))}
            docstore = InMemoryDocstore(
                {
                    ids[i]: Document(page_content=doc["text"], metadata=doc["metadata"])
                    for i, doc in enumerate(documents)
                }
            )
            index = faiss.IndexFlatL2(vectors.shape[1])
            index.add(vectors)
            self._vectorstore = FAISS(self.embeddings, index, docstore, ids)
            self.chunk_count = len(documents)
        except FileNotFoundError as exc:
            raise VectorStoreError(
                f"No JSON index at {path}; rebuild from source documents"
            ) from exc
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise VectorStoreError(
                "Invalid persisted index; rebuild from source documents"
            ) from exc

    def load_and_chunk_pdfs(self, pdf_paths: list[str]):
        """Deprecated alias for :meth:`load_and_chunk_documents`, kept so existing
        notebooks and scripts continue to work."""
        return self.load_and_chunk_documents(pdf_paths)

    def ingest_documents(self, doc_paths: list[str], persist: bool = True) -> None:
        """Load, chunk, embed, index and (optionally) persist documents in one call."""
        chunks = self.load_and_chunk_documents(doc_paths)
        self.build_vectorstore(chunks)
        if persist:
            self.persist_vectorstore()

    def ingest_pdfs(self, pdf_paths: list[str], persist: bool = True) -> None:
        """Deprecated alias for :meth:`ingest_documents`."""
        self.ingest_documents(pdf_paths, persist=persist)

    # ------------------------------------------------------------------ #
    # Stage 5: Semantic retrieval
    # ------------------------------------------------------------------ #
    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks for a question.

        Args:
            question: The user's natural-language query.
            top_k: Override the configured number of chunks to retrieve.

        Returns:
            List of RetrievedChunk, ordered by descending relevance
            (ascending FAISS L2 distance is converted to a similarity-like
            score for readability).
        """
        if self._vectorstore is None:
            raise VectorStoreError(
                "No vector store loaded. Call ingest_pdfs() or load_vectorstore() first."
            )
        k = top_k or self.retrieval_cfg.top_k
        results = self._vectorstore.similarity_search_with_score(question, k=k)

        retrieved = []
        for doc, distance in results:
            # FAISS returns L2 distance for normalized embeddings; convert
            # to a bounded [0,1]-ish similarity score for reporting.
            similarity = 1.0 / (1.0 + float(distance))
            if similarity < self.retrieval_cfg.score_threshold:
                continue
            retrieved.append(
                RetrievedChunk(
                    text=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    page=doc.metadata.get("page"),
                    score=round(similarity, 4),
                    document_id=doc.metadata.get("document_id"),
                    passage_id=doc.metadata.get("passage_id"),
                )
            )
        logger.info("Retrieved %d chunk(s)", len(retrieved))
        return retrieved

    def retrieve_evidence(self, question: str) -> list[RetrievedChunk]:
        """Retrieve the **evaluation evidence** for a question.

        This is deliberately a separate method from :meth:`retrieve`, which supplies the
        RAG arm's generation context. The evidence returned here is used only for
        *scoring*, and it is scored against **both** arms' answers — the baseline LLM
        never sees it while generating.

        It pulls ``RetrievalConfig.evidence_top_k`` chunks (default 8) rather than the
        generation ``top_k`` (default 4). Scoring the RAG arm against exactly the passages
        that were pasted into its own prompt would largely measure prompt copying; drawing
        evaluation evidence from a wider pool weakens that coupling. It does not remove it
        — the generation context remains a subset of the evidence pool — and that residual
        confound is stated plainly in ``docs/EVALUATION_PROTOCOL.md`` rather than hidden.

        Args:
            question: The question whose supporting evidence should be retrieved.

        Returns:
            Up to ``evidence_top_k`` chunks, most relevant first.
        """
        return self.retrieve(question, top_k=self.retrieval_cfg.evidence_top_k)

    # ------------------------------------------------------------------ #
    # Stage 6-7: Context injection + answer generation
    # ------------------------------------------------------------------ #
    def answer(
        self, question: str, top_k: int | None = None, *, controlled: bool = False
    ) -> RAGResponse:
        """Run the full retrieve -> inject -> generate pipeline for a question.

        Args:
            question: The healthcare question posed by the user.
            top_k: Optional override for number of retrieved chunks.

        Returns:
            RAGResponse containing the answer, retrieved sources, latency
            breakdown, and token usage estimates.
        """
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        overall_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        try:
            retrieved_chunks = self.retrieve(question, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("Generation-context retrieval failed") from exc
        retrieval_latency = time.perf_counter() - retrieval_start

        context_block = prompts.format_context_chunks([c.text for c in retrieved_chunks])
        system_prompt = prompts.RAG_SYSTEM_PROMPT
        user_prompt = prompts.RAG_USER_TEMPLATE.format(
            context=context_block, question=question.strip()
        )

        if controlled:
            system_prompt, user_prompt = controlled_prompt(question.strip(), context_block)
        generation_start = time.perf_counter()
        try:
            answer_text = self.generator.generate(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG generation failed (%s)", type(exc).__name__)
            raise LLMBackendError(str(exc)) from exc
        generation_latency = time.perf_counter() - generation_start

        overall_latency = time.perf_counter() - overall_start
        prompt_tokens, completion_tokens, usage = generation_usage(
            system_prompt, user_prompt, answer_text
        )

        logger.info(
            "RAG answered in %.2fs (retrieval=%.2fs, generation=%.2fs, %d completion tokens)",
            overall_latency,
            retrieval_latency,
            generation_latency,
            completion_tokens,
        )

        return RAGResponse(
            question=question,
            answer=answer_text.strip(),
            retrieved_chunks=retrieved_chunks,
            latency_seconds=overall_latency,
            retrieval_latency_seconds=retrieval_latency,
            generation_latency_seconds=generation_latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            system_prompt_sha256=text_hash(system_prompt),
            user_prompt_sha256=text_hash(user_prompt),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context_sha256=text_hash(context_block),
            usage=usage,
        )


if __name__ == "__main__":
    # Quick manual smoke test: `python rag_pipeline.py`
    # Requires at least one PDF in data/sample_medical_papers/.
    sample_dir = config.SAMPLE_PAPERS_DIR
    pdfs = sorted(str(p) for p in sample_dir.glob("*.pdf"))

    if not pdfs:
        print(
            f"No PDFs found in {sample_dir}. Add a medical PDF there and re-run "
            "to test the full ingestion -> retrieval -> generation pipeline."
        )
    else:
        rag = RAGPipeline()
        rag.ingest_pdfs(pdfs)
        sample_question = "What is the recommended first-line treatment discussed in this document?"
        try:
            result = rag.answer(sample_question)
            print(f"Q: {sample_question}\n\nA: {result.answer}\n")
            print(f"Sources: {result.source_list}")
            print(f"Latency: {result.latency_seconds:.2f}s | Tokens: {result.total_tokens}")
        except LLMBackendError as e:
            print(f"[Backend unavailable in this environment] {e}")
