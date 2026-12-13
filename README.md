# Healthcare RAG vs LLM Research Framework

A reproducible framework for evaluating retrieval-augmented generation (RAG) and closed-book language models on healthcare question answering. Run both systems on the same questions, inspect the evidence RAG received, and trace every score and failure to its original run.

[![GitHub Actions on main](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/actions/workflows/ci.yml)

**Status:** Software version 2.0.0 · MIT license · Exploratory experiments · Research and education only

[Install and run](#installation-and-quick-start) · [Architecture](#architecture) · [Methodology](#experimental-methodology) · [Results](#experimental-results) · [Reproduce](#reproducibility-workflow) · [Contribute](#contributing-and-forking) · [Cite](#published-ieee-paper)

## Research overview

**What changes when a language model receives retrieved evidence for the same healthcare question?** In the closed-book arm, the model answers without external passages in its prompt. The RAG arm searches a corpus, selects passages, and includes them as context. The controlled protocol isolates that intervention by sharing the model, questions, decoding configuration, and answer contract.

Useful evidence has to exist in the corpus, survive retrieval and context selection, and support the generated claims. A relevant passage can still be cited incorrectly. A plausible answer can still be unsupported. The harness records retrieval, correctness, citation resolution, output failures, token use, and latency separately so researchers can examine those differences.

## Architecture

```mermaid
flowchart LR
    subgraph Index["Corpus preparation"]
        A["JATS XML, PDF, or text"] --> B["Parse and preprocess documents"]
        B --> C["Chunk documents by configured policy"]
        C --> D["Embed chunks with MiniLM"]
        D --> E["Build run-local FAISS index"]
    end
    subgraph Pair["Controlled paired experiment"]
        Q["Same question and public options"] --> L["Closed-book prompt"]
        Q --> R["Embed question and rank passages"]
        E --> R
        R --> S["Select context by rank, deduplication, or budget"]
        Q --> G["RAG prompt"]
        S --> G
        L --> M["Shared language model and decoding settings"]
        G --> M
    end
    M --> V["Record attempts and validate native outputs"]
    V --> K["Score answers and account for missingness"]
    X["Independent references and official labels"] --> K
    J["Optional retrieval judgments"] --> T["Document and passage ranking metrics"]
    S --> T
    T --> O["Run manifest, metrics, and paired reports"]
    K --> O
```

| Stage | What the software does |
| --- | --- |
| Index | Ingests JATS XML, PDF, or text. JATS preprocessing can filter bibliography and administrative sections, then chunk within section boundaries. MiniLM embeddings run on CPU by default. FAISS indexes the resulting vectors. |
| Retrieve and generate | Ranks passages for the RAG arm. Native retrieval uses the original question text. Context controls include candidate depth, deduplication, and a budget measured in UTF-8 bytes by default or tokens with a compatible local tokenizer. The experiment CLI builds its own index. The Streamlit corpus tool can reuse a bounded JSON index. |
| Validate and evaluate | Checks native output contracts, scores approved labels or independent references, and records selected passage IDs, ranks, scores, and citation mappings. Optional human review and an independent model judge have separate roles. |
| Preserve and analyze | Writes run manifests, attempt events, raw outputs, per-question metrics, checksums, and paired reports. The Streamlit Run Dashboard browses saved analyses. |

[Architecture details](docs/ARCHITECTURE.md) · [Corpus preprocessing](docs/CORPUS_PREPROCESSING.md) · [Retrieval and context selection](docs/RETRIEVAL_OPTIMIZATION.md)

## Experimental methodology

| Protocol | Shared inputs | Intervention |
| --- | --- | --- |
| `controlled` | Same question and options, generation model and decoding, output instructions, and scoring rules. Arm order alternates with a seeded starting order. | Only RAG receives retrieved passages. Context selection and length are part of the intervention. |
| `practical` | The same benchmark questions are evaluated in both arms. | The two systems use their own answer policies. The practical RAG prompt requests citations and context-dependent abstention. |

Official labels, gold facts, and independent scoring references stay outside generation. An optional annotation sidecar supplies independent evidence, answerability, or relevance judgments for corpus IDs. Native classification is a controlled task. `label-v1` accepts one allowed label after trimming and case folding. On a compatible Ollama deployment, `schema-v1` requests a JSON object with a single `answer` key and checks the entire final answer.

The ledger records a first attempt for each question and arm. A completed nonempty invalid native response scores zero under strict correctness. Empty outputs and infrastructure failures stay unscored and remain visible in the ledger and missingness accounting. Results report the selected, executed, scorable, valid, and paired denominators as applicable. Inputs requiring retention rights are opt-in. Replay and rescoring should use a copy of verified artifacts.

[Evaluation protocol](docs/EVALUATION_PROTOCOL.md) · [Native contracts and denominators](docs/NATIVE_OUTPUT.md) · [Human evaluation](docs/HUMAN_EVALUATION.md)

## Datasets and models

| Input | Supported use | What to supply |
| --- | --- | --- |
| Bundled starter CSV | Open-ended smoke testing | Ten authored questions come with the checkout. |
| PubMedQA | Native `yes` / `no` / `maybe` scoring or open-ended comparison | A permitted pinned PQA-L JSON file. The paired protocol keeps its abstracts out of generation. |
| MedQA | Native option scoring or open-ended comparison | A permitted JSONL export with public options and official labels. Confirm rights for the specific distribution. |
| BioASQ | Open-ended comparison | An authorized local list or object JSON export under the relevant edition’s terms. |
| Retrieval corpus | Evidence for the RAG arm | Rights-cleared JATS XML (`.xml` or `.nxml`), PDF, or text documents. |

**Generation.** Ollama is the default backend, with `llama3:8b-instruct` as the default configured tag. The reported local comparisons used `deepseek-r1:1.5b`. Local Transformers and hosted Hugging Face inference are optional; remote requests through the experiment CLI require `--allow-remote`. Verify the exact model and runtime before using schema-constrained generation.

**Retrieval.** The default embedding model is `sentence-transformers/all-MiniLM-L6-v2` on CPU, with FAISS L2 search. Model weights, benchmark downloads, and external corpora are obtained separately. [Data card](docs/DATA_CARD.md) · [Model card](docs/MODEL_CARD.md)

## Experimental results

### Historical starter pilot

Five open-ended starter questions were run with a four-source corpus and the same local model in both arms. The means below use five observations per arm. The two-question operational smoke run overlaps this set.

| Measurement | Closed-book | RAG |
| --- | ---: | ---: |
| Lexical overlap proxy | 0.37394 | 0.33488 |
| End-to-end answer latency | 3.322 s | 6.656 s |
| Prompt tokens | 58.6 | 757.6 |
| Completion tokens | 109.8 | 178.6 |

Lexical overlap measures shared reference words. In this pilot, native accuracy, independent evidence grounding, and citation resolution had zero valid pairs. [Historical validation report](docs/FINAL_VALIDATION_REPORT.md) · [Post-pilot error analysis](docs/POST_PILOT_ERROR_ANALYSIS.md)

### Three-question PubMedQA development ablation

The four variants below used the same three questions. Tokens and answer latency are means for the RAG arm. Bibliography counts describe the selected passages.

| Retrieval profile | Bibliography-only passages | Mean prompt tokens | Mean answer latency |
| --- | ---: | ---: | ---: |
| Legacy | 5/12 | 987.3 | 1.769 s |
| Cleaned corpus | 0/12 | 589.0 | 1.382 s |
| Section-aware | 0/12 | 549.3 | 1.262 s |
| Budgeted section-aware | 0/9 | 394.0 | 1.028 s |

The budgeted profile used **60.1% fewer prompt tokens** and **41.88% less mean answer time** than legacy, approximately 42%. Cleaned profiles returned zero bibliography-only passages in this sample. All 24 outputs across arms and variants violated the frozen exact-label contract, so strict correctness was 0/3 per arm in every variant. The measurements describe a warm, fixed-order run. [Frozen ablation and run IDs](docs/DEVELOPMENT_ABLATION_REPORT.md)

### Ten-question PubMedQA output reliability

This separate, corrected comparison kept the ranked RAG passages and scores identical between the two output contracts. Each arm and contract used ten first attempts. All attempts executed.

| Contract | Format valid: closed-book | Format valid: RAG | Strict correct: closed-book | Strict correct: RAG |
| --- | ---: | ---: | ---: | ---: |
| Exact label | 0/10 | 1/10 | 0/10 | 0/10 |
| JSON schema | 10/10 | 10/10 | 5/10 | 3/10 |

Format compliance measures whether a response can be scored under the contract. Strict correctness measures official-label agreement and counts completed nonempty format violations against the arm. The observed counts are exploratory and provide no basis for a general ranking of the architectures. [Release readiness report and complete configuration results](docs/FINAL_RELEASE_READINESS_REPORT.md)

### Planned confirmatory study

The proposed MedQA study requires an authorized dataset export, an independent corpus, a separately validated output contract, and prespecified effect, sampling, and missingness plans. It is a future experiment. [Formal study plan](docs/FORMAL_STUDY_PLAN.md)

## Installation and quick start

Use **Python 3.11** for the examples. The hosted base/development test matrix covers Python 3.10–3.12. Use Python 3.11 or 3.12 for the retrieval stack. CPU retrieval is supported. Local generation requires enough memory for the selected model.

```bash
git clone https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research.git
cd RAG-vs-LLM-Healthcare-Research
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/reproduce.py --check
```

The minimal installation supports the core scoring and preflight tools. For real retrieval and the dashboard, add `core` and `app`.

```bash
python -m pip install -e '.[core,app]'
```

Install [Ollama](https://ollama.com/download) and start its service. Where a desktop app is not managing it, run `ollama serve` in another terminal. To try the same model family as the local development runs, download or select the cached model. The first live retrieval run may also download the embedding model.

```bash
ollama pull deepseek-r1:1.5b
export OLLAMA_MODEL_NAME=deepseek-r1:1.5b
python scripts/reproduce.py --check-backend
```

Prepare the sample corpus from the pinned PMC article IDs or supply a directory of authorized documents. The sample fetch verifies licenses and records hashes of acquired files. Record the actual bytes you use because a source can change.

```bash
python scripts/fetch_corpus.py --sample
python scripts/fetch_corpus.py --verify
python scripts/reproduce.py --check-environment
python scripts/reproduce.py --experiment controlled --dataset starter --limit 2 \
  --seed 42 --no-thinking --no-figures
streamlit run app.py
```

The starter run builds a fresh in-memory index, executes both arms, scores the outputs, and writes reports under `results/runs/<run_id>/`. Use the **Run Dashboard** to inspect runs written there. The dashboard starts separately from the experiment CLI.

### Common setup issues

| Symptom | What to check |
| --- | --- |
| Ollama model digest cannot be verified | Start the server, verify the tag appears in `ollama list`, and check `OLLAMA_BASE_URL` and `OLLAMA_MODEL_NAME`. |
| Corpus is empty or reports a checksum mismatch | Run `scripts/fetch_corpus.py --verify` or select a rights-cleared folder with `--corpus-dir`. Rebuild stale legacy indexes from the original documents. |
| Retrieval packages or figure dependencies are missing | Use a supported Python version with `.[core]` for live embeddings and FAISS, and `.[app]` for the dashboard and figures. Use `--no-figures` for report-only workflows. |
| Native response fails validation | Inspect the response, finish reason, model digest, and selected contract. Confirm JSON schema support for the exact Ollama and model combination. Keep the failure in the ledger. |

## Reproducibility workflow

1. **Pin the environment.** Start from a clean checkout at a recorded Git commit. Record Python, dependencies, model IDs and revisions, Ollama digest when available, embedding revision, hardware, and decoding settings. There is a [tested macOS arm64 offline constraints file](constraints/offline-macos-arm64-py311.txt).
2. **Pin the benchmark and question selection.** Inspect available sources with `python scripts/download_dataset.py --list`. Obtain a permitted export, record the split, revision and file checksum, and keep the sampled question IDs. Use `--other-split` to check known comparison files for overlap. `--limit` selects in file order.
3. **Freeze the corpus.** Document permissions, source IDs and file hashes. Verify any supplied corpus manifest. Record preprocessing, chunking, embeddings, candidate depth, top-k, and budget. Keep gold scoring references independent from retrieval inputs.
4. **Make a fresh run.** Use explicit mode, task, model configuration, contract and seed. Hold the sample, scoring rules and shared settings fixed across controlled variants. Use a separate run directory for every configuration. The [frozen ablation report](docs/DEVELOPMENT_ABLATION_REPORT.md) records the historical controls.
5. **Inspect and replay.** Note the run ID printed by the CLI. Check the manifest, attempt ledger, metrics, retrieval records, checksums and report. Keep official data, restricted passages and provider outputs local where required. Record all failures and unfavorable observations.

A native PubMedQA example using a **new 10-question smoke run** follows. The first ten file-order rows are a different selection from the earlier frozen development comparison. If the downloader reports an existing file, verify its source revision and checksum before reusing it.

```bash
PUBMEDQA_REVISION=1cbae8e92f72f20c8d3747cbb3bf5bc53554d997
python scripts/download_dataset.py --dataset pubmedqa --revision "$PUBMEDQA_REVISION"
python scripts/reproduce.py --experiment controlled --dataset pubmedqa --task native \
  --dataset-path data/benchmarks/pubmedqa/ori_pqal.json --split pqa-l \
  --revision "$PUBMEDQA_REVISION" --limit 10 --seed 42 \
  --native-contract schema-v1 --no-thinking --no-figures
```

Use the following on **a working copy** of the saved run to keep the archival original intact. Replace the shell variable with the ID printed for that run. Offline rescoring is available with `--rescore` when the necessary inputs were retained with permission.

```bash
RUN_ID=REPLACE_WITH_YOUR_RUN_ID
REPLAY_DIR=$(mktemp -d)
cp -R "results/runs/$RUN_ID" "$REPLAY_DIR/"
python scripts/reproduce.py --output-dir "$REPLAY_DIR" --inspect "$RUN_ID"
python scripts/reproduce.py --output-dir "$REPLAY_DIR" --report "$RUN_ID" --no-figures
```

The manifest records available model and embedding identities, prompt hashes, seed, environment, selected IDs and actual source hashes. A local archive can preserve inputs and rendered prompts when permissions allow. Artifact hashes detect changes to saved bytes. They provide no guarantee of backend determinism or experimental independence. [Reproducibility guide](docs/REPRODUCIBILITY.md)

## Evaluation metrics

| Category | What is measured | Interpretation |
| --- | --- | --- |
| Retrieval | Document- and passage-level precision@k, recall@k, hit rate, MRR and nDCG where judgments permit | Positive grades and ranking determine the scores. Missing judgments can make metrics unavailable. |
| Native answers | Strict correctness, valid-only correctness, and first-attempt format compliance | Agreement with official labels. Always report the denominator and track format failures separately. |
| Open-ended answers | Lexical overlap, evidence word coverage, and citation resolution | Surface agreement and source-index resolution. Claim support and factual accuracy need independent assessment. |
| Efficiency | Prompt and completion tokens, retrieval and generation stages, end-to-end answer latency | Provider token counts where available, with labeled approximations otherwise. Hardware and warm-up affect timing. |
| Reliability | Attempt status, execution success, invalid or empty outputs, abstentions, and infrastructure failures | Separate system execution from answer quality. Include failures and missingness in the report. |
| Paired statistics | Complete-pair differences, bootstrap intervals, exact McNemar where applicable, and prespecified secondary tests | Report sample sizes, discordance and missingness sensitivity. Small or dependent samples constrain inference. |

An automated judge can provide an exploratory rubric score. Clinical validation requires qualified independent review. [Metric definitions](docs/METRICS.md) · [Statistical analysis](docs/STATISTICAL_ANALYSIS.md)

## Repository structure

```text
.
├── scripts/                  Corpus and dataset tools, experiment CLI, offline tests
├── tests/                    Unit and integration tests
├── docs/                     Protocols, provenance, validation and research reports
├── data/                     Starter CSV and corpus setup notes
├── results/synthetic_demo/    Labeled synthetic audit examples
├── .github/workflows/ci.yml  Hosted validation workflow
├── config.py                 Model, retrieval and experiment configuration
├── rag_pipeline.py           Document ingestion, retrieval and RAG generation
├── llm_baseline.py           Closed-book generation and backend adapters
├── harness.py                Paired experiment orchestration
├── evaluation.py             Scoring and report generation
├── stats_analysis.py         Paired estimates and uncertainty
├── app.py                    Streamlit interface
├── pyproject.toml            Package metadata and dependency groups
├── CITATION.cff              Software and preferred paper citation
└── .zenodo.json               Software archival metadata
```

The versioned synthetic demonstration files carry audit warnings. Genuine run directories and private datasets stay out of version control.

## Contributing and forking

Fork the repository on GitHub, clone your fork, and create a topic branch in your own checkout. A clean branch makes it easier for reviewers to distinguish protocol changes from results.

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/RAG-vs-LLM-Healthcare-Research.git
cd RAG-vs-LLM-Healthcare-Research
git switch -c research/my-change
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,integration]'
make validate integrity smoke-test coverage
python -m ruff check .
python -m ruff format --check .
make typecheck
```

- **Retrieval method:** start in `rag_pipeline.py` or `context_selection.py`. Preserve passage IDs, rank information and context provenance. Test with deterministic embeddings.
- **Evaluation metric:** start in `evaluation.py` or `research.py`. Document the measurement, denominator and missing-data policy. Add fixtures for both valid and unavailable values.
- **Model support:** use the backend interfaces in `llm_baseline.py` and record the exact model version. Mock external providers in automated tests.
- **Research experiment:** record authorized sources, model versions, and protocol choices. Preserve raw outputs and historical runs, and report unfavorable results. Share only data that you are permitted to redistribute.

Use Ruff and the scoped type checks, keep changes focused, and submit improvements with tests and a clear explanation of any scientific assumptions. [Contribution guide](CONTRIBUTING.md) · [Security](SECURITY.md)

## Limitations and research ethics

- The historical experiments have two, three, five, or ten questions depending on the run. Sampling, corpus composition and model settings limit generalization. Exact-label results were especially sensitive to output format.
- Retrieval depends on the corpus, embedding model, chunk boundaries and context budget. Unlabeled passages do not establish evidence relevance or coverage. Benchmarks and corpora cover only part of healthcare QA; pretraining exposure is unknown.
- Independent evidence and claim review remain necessary for factual assessment. Lexical proxies, format compliance, model judges, and software tests provide no clinical validation. Larger prespecified studies are needed for confirmatory claims.
- Use only rights-cleared materials. Keep patient-identifiable data and credentials out of inputs and shared artifacts. **Do not use this research software for diagnosis or treatment decisions.**

[Research limitations](docs/LIMITATIONS.md) · [Validation and release readiness](docs/FINAL_RELEASE_READINESS_REPORT.md)

## Software creators and citation

Tanmay Tyagi, Khushi Saroha, Ashok Kumar Rai, Rohan Sharma, and Jallipalli Pramod.

Cite *Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI — companion implementation*, version 2.0.0, with the exact Git commit used. [Citation metadata](CITATION.cff) · [Tanmay Tyagi ORCID](https://orcid.org/0009-0004-9929-4025) · [Khushi Saroha ORCID](https://orcid.org/0009-0008-3915-7466) · [MIT license](LICENSE)

## Published IEEE paper

Tanmay Tyagi, Ashok Kumar Rai, Khushi Saroha, Rohan Sharma, and Jallipalli Pramod. *Evaluating RAG and LLM Architectures for Evidence-Grounded Healthcare AI*. 2026 International Conference on Intelligent and Smart Computing (iSmartComp), IEEE. DOI `10.1109/iSmartComp69669.2026.11801337`.

The paper synthesizes findings from 20 published studies. This companion repository implements and reports separate software experiments. The paper DOI identifies the publication. [IEEE Xplore](https://ieeexplore.ieee.org/document/11801337) · [Paper DOI](https://doi.org/10.1109/iSmartComp69669.2026.11801337) · [Paper and software scope](docs/paper/README.md)
