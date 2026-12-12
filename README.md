# RAG vs. closed-book LLMs for healthcare QA

A research harness for paired healthcare question-answering experiments, retrieval inspection, and auditing each attempted answer.

## IEEE paper and artifact status

*Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI*, iSmartComp 2026, IEEE. Tanmay Tyagi, Ashok Kumar Rai, Khushi Saroha, Rohan Sharma, and Jallipalli Pramod, School of Computer Science and Technology, Bennett University, Greater Noida, Uttar Pradesh, India.

The paper synthesizes findings from 20 published studies. The software runs separate experiments and the paper's survey tables are outside its reproduction scope. Paper DOI `10.1109/iSmartComp69669.2026.11801337` was verified against IEEE-deposited Crossref metadata. The DOI redirects to IEEE Xplore. [DOI](https://doi.org/10.1109/iSmartComp69669.2026.11801337) · [IEEE Xplore](https://ieeexplore.ieee.org/document/11801337) · [Paper notes](docs/paper/README.md)

Two genuine local runs verified the pipeline. A five-question exploratory pilot observed lower lexical overlap and higher latency with RAG. The observations are limited to this sample and configuration. Raw outputs are retained locally outside version control. See the [validation report](docs/FINAL_VALIDATION_REPORT.md). The historical files under [`results/synthetic_demo/`](results/synthetic_demo/README.md) contain labeled synthetic demonstration data retained for audit. The software has no assigned archival DOI.

## Experimental design

| Mode | Research question | Generation policy |
|---|---|---|
| `controlled` | What changes when the model receives retrieved evidence? | Shared instructions, decoding and answer format. Only the RAG arm receives evidence. |
| `practical` | How do a conventional closed-book LLM and an evidence-grounded RAG system compare? | System-specific instructions for answering, citations and abstention. |

~~~mermaid
flowchart LR
    Q[Same question] --> L[Closed-book generation]
    Q --> R[FAISS retrieval]
    C[Raw JATS, PDF or TXT] --> X[Versioned extraction and section chunks]
    X --> R
    R --> Ctx[Ranked context selection and budget]
    Ctx --> G[RAG generation]
    R --> T[Retrieval records]
    E[Independent labels and references] --> S[Shared answer scoring]
    L --> S
    G --> S
    T --> M[Retrieval and citation diagnostics]
    S --> A[Attempts, metrics and reports]
    M --> A
~~~

Correctness, support from the retrieved prompt, and retrieval relevance are distinct measurements. Keyword checks are exploratory text diagnostics. The software is for research and education. Clinical use requires independent qualified validation. [Protocol](docs/EVALUATION_PROTOCOL.md) · [Metrics](docs/METRICS.md) · [Limitations](docs/LIMITATIONS.md)

## Install and verify offline

The base/dev suite targets Python 3.10–3.12. Use Python 3.11 or 3.12 for retrieval. The integration extra installs chunking and FAISS for tests with deterministic embeddings and mocked generation. The core extra adds actual embeddings.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,integration]'
make validate
make integrity
make smoke-test
make coverage
~~~

For a live run install `.[core,app]`, supply a rights-cleared corpus, and configure an available backend. Ollama is the default. Hosted inference requires explicit CLI opt-in. [Reproducibility](docs/REPRODUCIBILITY.md) · [Model card](docs/MODEL_CARD.md)

~~~bash
python scripts/reproduce.py --check-environment --corpus-dir /path/to/corpus
python scripts/reproduce.py --check-backend
python scripts/reproduce.py --experiment controlled --dataset starter --limit 2 \
  --corpus-dir /path/to/corpus --no-figures
python scripts/reproduce.py --inspect RUN_ID
python scripts/reproduce.py --report RUN_ID
streamlit run app.py
~~~

The starter set is for smoke tests. For benchmark-native label scoring, supply a licensed local MedQA or PubMedQA file, select `--experiment controlled --task native`, and record `--split` and `--revision`. Native refers to answer format and labels. Input context and retrieval can differ from the upstream protocol. BioASQ supports open-ended evaluation from authorized local files. [Data card](docs/DATA_CARD.md)

Current validation and coverage are recorded in the [optimization report](docs/POST_PILOT_OPTIMIZATION_REPORT.md). Each run stores status, attempts, provenance, answers, retrieval records, and reports where available. Use `--retain-inputs` only when licenses permit keeping the excerpts. [Human evaluation](docs/HUMAN_EVALUATION.md)

## Project map and citation

| Path | Purpose |
|---|---|
| `benchmarks.py`, `research.py`, `annotations.py` | Dataset adapters, protocol and evidence checks, human evaluation |
| `harness.py`, `llm_baseline.py`, `rag_pipeline.py` | Paired execution, generation, and retrieval |
| `evaluation.py`, `judge_evaluation.py`, `stats_analysis.py` | Metrics, independent judge, and paired analysis |
| `scripts/reproduce.py`, `run_artifacts.py`, `provenance.py` | CLI, durable run records, and provenance |
| `app.py`, `visualize.py` | Streamlit run browser and figures |
| `tests/`, `.github/workflows/` | Offline tests, integrity invariants, and CI |

Use [`CITATION.cff`](CITATION.cff) for software and paper citations. [Tanmay Tyagi ORCID](https://orcid.org/0009-0004-9929-4025) · [Khushi Saroha ORCID](https://orcid.org/0009-0008-3915-7466). Software contributor roles follow the project's attribution records. [Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT software license](LICENSE)

The post-pilot release candidate adds JATS bibliography filtering, optional section-aware chunking, auditable context budget decisions and answer-format diagnostics. A separate three-question PubMedQA development exercise completed all four ablations. Every output failed the prespecified single-label format. See the [development observations](docs/DEVELOPMENT_ABLATION_REPORT.md) for retrieval and cost measurements.
