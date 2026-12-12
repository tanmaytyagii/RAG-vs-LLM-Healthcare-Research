# Model card

The harness compares two generation paths using a shared, configurable model. The default configuration uses Ollama and a Llama 3 8B instruct tag. Hosted Hugging Face and local Transformers are optional. Model availability, licenses, and API compatibility depend on the selected backend and revision.

Retrieval defaults to MiniLM embeddings on CPU, overlapping character chunks, and FAISS L2 search. Index sources and chunking are configurable. Domain coverage, truncation, and similarity scores limit what retrieved passages can support.

The optional independent judge is separate from the generation model, with its own settings and recorded identity. It is exploratory pending human calibration. No tool actions are granted to model outputs. The software is intended for research and education on rights-cleared data. It has no qualified clinical validation. Review [limitations](LIMITATIONS.md) and [metric definitions](METRICS.md) before interpretation.
