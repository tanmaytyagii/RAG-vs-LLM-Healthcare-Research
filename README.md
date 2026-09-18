<div align="center">

# 🩺 Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI

**Companion implementation for the iSmartComp 2026 paper — a paired evaluation harness in
which both systems share one backbone and are scored by identical code against identical
evidence.**

[![CI](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/actions/workflows/ci.yml/badge.svg)](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-156-brightgreen.svg)](tests/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

[Paper](#1-paper) · [Setup](#6-reproduction) · [Protocol](docs/EVALUATION_PROTOCOL.md) · [Metrics](docs/METRICS.md) · [Audit](docs/REPOSITORY_AUDIT.md) · [Cite](#10-citation)

</div>

---

## 1. Paper

> **Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI**
> Tanmay Tyagi, Ashok Kumar Rai, Khushi Saroha, Rohan Sharma, Jallipalli Pramod
> School of Computer Science and Technology, Bennett University, Uttar Pradesh, India
> *2026 International Conference on Intelligent and Smart Computing (iSmartComp)* · IEEE
> eCF Paper ID: `ismartcomp2026-1197`

The paper is a **survey-based comparative study**. Its Section III is titled
*"Methodology: Survey-Based Comparative Framework"*, and Section III-D states that "all
quantitative values from the selected papers were normalized to a [0,1] scale", with
Table II captioned *"Aggregated Comparative Performance … (Normalized Scores)"* and
described in Section IV-A as "normalized performance scores averaged across multiple
studies". **The paper's reported figures are therefore aggregates of twenty published
studies, not measurements produced by this code.**

**This repository is a separate artifact** — a runnable harness implementing the same
comparison so it can be tested directly rather than only synthesized from the literature.
It does not reproduce the paper's tables and does not attempt to. See
[§7](#7-results), and [`docs/paper/`](docs/paper/README.md) for the evidence behind this
framing and the one point the authors should confirm.

## 2. Research question

Large language models answer healthcare questions from parametric memory, which is fixed
at training time and can be confidently wrong. Retrieval-augmented generation grounds
answers in retrieved documents. **Does retrieval measurably improve factual grounding, and
at what cost?**

The design isolates retrieval as the only variable:

- **Baseline arm** — question → LLM → answer. No retrieval.
- **RAG arm** — question → retrieval → context injection → LLM → answer.

Both arms use the **same backbone model**, the **same decoding parameters**, and the
**same prompting style**. Both answers are scored by **the same function** against **the
same evidence**. The baseline never sees that evidence while generating.

> [!IMPORTANT]
> This is a research and educational tool. It is **not** a certified medical device and
> must not inform clinical decisions. See [MODEL_CARD.md](docs/MODEL_CARD.md).

## 3. Architecture

```mermaid
flowchart LR
    subgraph Corpus
        A[PMC Open Access] --> B[Chunking]
        B --> C[Embeddings]
        C --> D[(FAISS)]
    end

    Q[Question] --> E[Evidence retrieval<br/>m = 8 chunks]
    D --> E

    Q --> L1[Baseline: LLM<br/>no context]
    Q --> R1[RAG: retrieve k = 4<br/>→ inject → LLM]
    D --> R1

    L1 --> S[score_answer<br/>ONE code path]
    R1 --> S
    E -->|same evidence<br/>for both arms| S

    S --> M[metrics.csv]
    M --> ST[paired statistics]
    ST --> RP[reports + figures]

    style E fill:#2EB872,color:#fff
    style S fill:#E8743B,color:#fff
    style L1 fill:#4C72B0,color:#fff
    style R1 fill:#4C72B0,color:#fff
```

The green node is the fix at the centre of this repository's
[pre-publication audit](docs/REPOSITORY_AUDIT.md): evidence belongs to the *question*, not
to either arm.

## 4. Experimental setup

| Component | Default | Configurable via |
|---|---|---|
| Generator | `llama3:8b-instruct` (Ollama) | `LLM_BACKEND`, `OLLAMA_MODEL_NAME`, `LLM_MODEL_ID` |
| Backends | Ollama · HF Inference · local `transformers` | `LLM_BACKEND` |
| Temperature | 0.2 | `LLM_TEMPERATURE` |
| Embeddings | `all-MiniLM-L6-v2` | `EMBEDDING_MODEL_NAME` |
| Vector store | FAISS (flat, exact) | — |
| Chunking | 800 chars / 120 overlap | `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| Generation `top_k` | 4 | `RETRIEVAL_TOP_K` |
| Evidence `top_k` | 8 | `EVIDENCE_TOP_K` |
| Seed | 42 | `RANDOM_SEED` |

Datasets: a bundled 10-question starter set (smoke tests only), plus loaders for
**PubMedQA**, **MedQA** and **BioASQ**. Corpus: PubMed Central Open Access, fetched with
recorded licences and checksums. See [DATA_CARD.md](docs/DATA_CARD.md).

## 5. Evaluation methodology

Metrics are grouped into five families, named so that no reader mistakes a surface
statistic for a measure of correctness. Full definitions and limitations in
[METRICS.md](docs/METRICS.md).

| Family | Metrics | Claim it supports |
|---|---|---|
| Lexical proxies | `lexical_overlap_proxy`, `distinct_1_diversity`, `fluency_proxy` | Surface similarity only |
| Evidence grounding | `evidence_grounding_proxy`, `ungrounded_token_ratio` | Token support in evidence |
| Retrieval | `retrieval_precision`, `retrieval_recall` | Retrieval quality |
| Safety | `safety_keyword_proxy` | Screen for known unsafe phrases |
| LLM-judge | `judge_factual_accuracy`, `judge_faithfulness`, `judge_hallucination_rate`, `judge_clinical_safety` | Model-assessed quality |

Three rules govern every number this repository produces:

1. **A metric without its input is missing, not estimated.** It is recorded as `None`, and
   aggregates report the `n` behind every mean.
2. **Both arms are scored by identical code against identical evidence.**
3. **Means are not evidence.** Every metric gets a paired bootstrap 95% CI, a Wilcoxon
   signed-rank test, Cohen's *d_z* and a rank-biserial *r*. Results from fewer than 20
   paired questions are flagged `underpowered`.

## 6. Reproduction

```bash
git clone https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research.git
cd RAG-vs-LLM-Healthcare-Research

python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[core,app,dev]'

python scripts/fetch_corpus.py --sample     # corpus with licences + checksums
ollama serve & ollama pull llama3:8b-instruct

python scripts/reproduce.py --check         # validate before spending compute
python scripts/reproduce.py                 # full run
```

Or: `make install-all && make corpus && make reproduce-check && make reproduce`.

Each run writes one self-contained directory:

```
results/runs/<run_id>/
├── manifest.json          commit, seed, models, dataset, corpus, package versions
├── metrics.csv            one row per (question, arm); empty cell = not measured
├── summary.json           per-metric means with the n behind each
├── statistics.json        paired CIs, Wilcoxon, effect sizes, power flags
├── comparison_report.md   aggregate + statistics
├── evaluation_report.md   per-question answers and scores
└── plots/*.png            charts, each annotated with its n
```

> [!NOTE]
> `scripts/reproduce.py` **fails loudly** when the backend, corpus or dependencies are
> unavailable. There is no demo mode and no synthetic fallback: no code path writes a
> metric that did not come from a live model call.

Full details, including what a random seed does and does not control:
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## 7. Results

> [!WARNING]
> **This repository contains no experimental results.** No evaluation run has been
> executed and committed. The paper's numbers are survey aggregates (Section III-D), not
> outputs of this code, and nothing here has reproduced them.

That is a deliberate statement of fact, not an omission. Before the pre-publication audit,
`results/` held a metrics file, two reports and four charts presented as experimental
findings. They were generated from placeholder strings — the `answer` column literally
read `sample llm answer text here for testing diversity metrics`. Those artifacts are
retained, clearly labelled, in
[`results/synthetic_demo/`](results/synthetic_demo/README.md) as an audit trail. **They
are not data and must not be cited.**

To produce real results, follow [§6](#6-reproduction). To understand what the harness
will and will not let you claim from them, read [METRICS.md](docs/METRICS.md).

**Three categories, kept strictly separate:**

| Category | Where | Status |
|---|---|---|
| Survey-derived figures | The paper, Tables II–III | Aggregated from 20 publications |
| Experimental results | `results/runs/<run_id>/` | **None yet** |
| Synthetic demo artifacts | `results/synthetic_demo/` | Placeholder data, not evidence |

## 8. Limitations

**Known and unresolved.** Stated here rather than buried in the docs.

- **Evidence overlap.** The RAG arm's generation context is drawn from the same retriever
  as the evaluation evidence and is a **strict subset** of it: every chunk the RAG arm saw
  sits inside the pool both arms are scored against, and the baseline saw none of it. The
  widened pool withholds half the evidence from both arms but does not remove the
  advantage. **A RAG advantage on `evidence_grounding_proxy` alone is weak evidence.**
  [Details](docs/EVALUATION_PROTOCOL.md#known-confound-evidence-overlap).
- **The starter set is 10 questions** and cannot support a statistical claim. Every
  analysis over it is flagged underpowered.
- **Proxy metrics are blind to meaning.** `lexical_overlap_proxy` scores "metformin is
  contraindicated" and "metformin is indicated" almost identically.
- **The safety screen is four keywords.** It cannot assess clinical safety; expert review
  is required for any safety claim.
- **The default judge is the model being judged**, which biases toward its own outputs.
- **The default embedding model is not biomedical**, which *understates* the RAG arm.
- **Generation is not deterministic** at temperature > 0, whatever the seed.
- **An 8B backbone** may not generalize to frontier-scale models.

## 9. Dataset and corpus

Nothing is vendored. Benchmarks are downloaded explicitly and never modified:

```bash
python scripts/download_dataset.py --list
python scripts/download_dataset.py --dataset pubmedqa
```

| Benchmark | Licence | Auto-download |
|---|---|---|
| PubMedQA | MIT | yes |
| MedQA | MIT | yes (needs `[benchmarks]`) |
| BioASQ | Registration required | **no** — obtain it yourself |
| Starter set | MIT (authored here) | bundled; smoke tests only |

The corpus is built from PubMed Central Open Access with a licence filter — only CC and
public-domain articles are kept — and every document records its source URL, licence,
timestamp and SHA-256. Verify with `python scripts/fetch_corpus.py --verify`.

See [DATA_CARD.md](docs/DATA_CARD.md).

## 10. Citation

Please cite the paper:

```bibtex
@inproceedings{tyagi2026evaluating,
  title     = {Evaluating {RAG} and {LLM} Architectures for Evidence-Grounded Healthcare {AI}},
  author    = {Tyagi, Tanmay and Rai, Ashok Kumar and Saroha, Khushi and
               Sharma, Rohan and Pramod, Jallipalli},
  booktitle = {2026 International Conference on Intelligent and Smart Computing (iSmartComp)},
  year      = {2026},
  publisher = {IEEE},
}
```

GitHub renders a "Cite this repository" button from [`CITATION.cff`](CITATION.cff).

> No DOI has been minted for this repository yet. See [RELEASE.md](docs/RELEASE.md) for
> the Zenodo procedure — please do not cite a DOI until one exists.

## 11. License

[MIT](LICENSE). Third-party models, datasets and articles carry their own licences; see
[DATA_CARD.md](docs/DATA_CARD.md) and [MODEL_CARD.md](docs/MODEL_CARD.md).

> [!WARNING]
> Not a certified medical device. Must not be used for clinical decision-making without
> validation, regulatory clearance and expert human oversight.

---

<div align="center">

**Documentation** · [Audit](docs/REPOSITORY_AUDIT.md) · [Protocol](docs/EVALUATION_PROTOCOL.md) · [Metrics](docs/METRICS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Data](docs/DATA_CARD.md) · [Model](docs/MODEL_CARD.md) · [Release](docs/RELEASE.md)

**Contributing** · [Guide](CONTRIBUTING.md) · [Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)

</div>
