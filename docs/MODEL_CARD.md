# Model Card

The models this repository orchestrates. It trains and fine-tunes nothing; all models are
third-party components used as configured.

## System overview

| | Baseline LLM arm | RAG arm |
|---|---|---|
| Generator | `MODEL_CONFIG` backbone | **the same** backbone |
| Retriever | none | FAISS over `EMBEDDING_CONFIG` embeddings |
| Prompt | `prompts.LLM_SYSTEM_PROMPT` | `prompts.RAG_SYSTEM_PROMPT` |
| Decoding | identical | identical |

Sharing one backbone is what isolates retrieval as the experimental variable. See
[`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md).

## Generator

**Default:** `llama3:8b-instruct` via Ollama. Configurable to any Ollama tag, a
HuggingFace Inference Endpoint, or an in-process `transformers` pipeline.

| Parameter | Default | Env var |
|---|---|---|
| Backend | `ollama` | `LLM_BACKEND` |
| Model | `llama3:8b-instruct` | `OLLAMA_MODEL_NAME` / `LLM_MODEL_ID` |
| Temperature | 0.2 | `LLM_TEMPERATURE` |
| `max_new_tokens` | 512 | `LLM_MAX_NEW_TOKENS` |
| `top_p` | 0.9 | `LLM_TOP_P` |
| Repetition penalty | 1.1 | `LLM_REPETITION_PENALTY` |

The resolved model name and every decoding parameter are recorded in each run manifest.

**Limitations inherited from the backbone**

- **Knowledge cutoff.** The baseline arm answers from parametric memory with a fixed
  cutoff. Guidance published after it is unavailable to that arm — which is precisely the
  gap RAG is meant to close, and precisely why an apparent RAG advantage on recent topics
  is expected rather than surprising.
- **Not medically fine-tuned.** Llama 3 8B Instruct is a general-purpose model. Results
  should not be read as characterizing medically-adapted models (Meditron, BioMistral).
- **Scale.** An 8B model is small. Conclusions may not transfer to frontier-scale models,
  where parametric knowledge is stronger and the retrieval advantage may narrow.
- **Temperature > 0** makes generation non-deterministic; see
  [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
- **Licence.** Llama 3 is governed by Meta's community licence, which the user accepts on
  download. It is not redistributed here.

## Retriever

| Component | Default | Env var |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | `EMBEDDING_MODEL_NAME` |
| Vector store | FAISS (flat, exact) | — |
| Chunk size / overlap | 800 / 120 characters | `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| Generation `top_k` | 4 | `RETRIEVAL_TOP_K` |
| Evidence `top_k` | 8 | `EVIDENCE_TOP_K` |

**Limitations**

- **The default embedding model is not biomedical.** MiniLM-L6-v2 is a fast
  general-purpose encoder chosen so the pipeline runs on CPU. Domain encoders
  (PubMedBERT, BioSentVec, MedCPT) will retrieve better. A weak retriever
  *understates* the RAG arm, so results with this default are conservative for RAG — worth
  stating explicitly when reporting.
- **Fixed-size character chunking** splits tables, dosage schedules and list items
  mid-structure.
- **Dense retrieval only.** No hybrid (BM25 + dense), no reranking, no query expansion —
  all of which the surveyed literature finds helpful.
- Similarity scores are reported as `1 / (1 + L2_distance)`, a readability transform. Not
  a probability; not comparable across embedding models.

## LLM-as-judge

Off by default; enabled with `--judge`. The judge defaults to the **same model that
generated the answers**, which is a real methodological weakness: models favour their own
outputs. For paper-grade results use a different judge model and record both. Full
limitations in [`METRICS.md`](METRICS.md#llm-judge-limitations).

## Intended and out-of-scope use

**Intended:** comparative research on retrieval augmentation; reproducing and extending
the paper's protocol; teaching evaluation methodology.

**Out of scope:** clinical decision support, diagnosis, treatment selection, triage,
patient-facing advice, and any deployment where a wrong answer reaches a patient. **This
is not a medical device.** It has no regulatory clearance, no clinical validation, and no
human-in-the-loop safeguards.

## Safety

The prompts instruct both arms to include a safety disclaimer and to refuse dosage
guidance for controlled substances. `safety_keyword_proxy` screens for four unsafe
phrases. **These are weak controls**: prompt instructions are not guarantees, and a
four-phrase keyword screen cannot assess clinical safety. Any safety claim requires expert
human review.

## Environmental note

The default configuration runs on CPU with an 8B model and a small embedding model, chosen
partly to keep the cost of reproduction low. The `[local]` extra and GPU inference
increase energy use substantially; the corpus fetcher and dataset downloaders are the only
network-heavy steps and each runs once.
