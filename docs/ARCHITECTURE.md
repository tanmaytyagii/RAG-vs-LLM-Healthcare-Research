# Architecture

The reproduction CLI validates local configuration and dataset identity, reserves a run directory, records both expected arms for each question, verifies the corpus, and builds a run-local, in-memory FAISS index. The Streamlit corpus tool uses a bounded JSON index for local reuse. Rebuild legacy indexes from their original documents.

Benchmark adapters normalize input to QuestionItem. An independent sidecar can add references and retrieval labels. The harness sends only public task input to the baseline and adds retrieved text for RAG. A shared scorer receives independent correctness inputs after generation. Optional judge scoring runs in randomized order after both arms.

Rank, document ID, passage ID, score and citation number are recorded. Passage text is retained only on explicit opt-in. Scored outputs and the attempt ledger drive reports. The CLI exposes controlled and practical modes. The Python harness retains its historical legacy evaluator for API compatibility and regression tests.

Reported observations must match the manifest question and arm keys and the ledger entries marked completed. Model and retrieval records are retained locally for inspection. Exact rendered prompts require the same explicit rights-cleared retention opt-in as passage text.
