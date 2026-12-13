# README and main publication report

## What changed

The README introduces the healthcare QA research question, then explains controlled and practical protocols, supported datasets and models, experiment execution, metrics, and limitations. It distinguishes the historical pilot, the three-question retrieval ablation, the corrected ten-question output-contract study, and the proposed MedQA confirmatory study. It includes separate software and IEEE citations, an installation path, artifact replay, and a topic-branch workflow for contributors. The existing contributor guide covers project conventions and research integrity.

The Mermaid diagram shows document processing, configurable chunking, CPU MiniLM embedding, FAISS indexing, the paired generation paths, shared output validation, and separate answer and retrieval judgments. The closed-book path has no retrieved context. Independent scoring references and official labels enter evaluation after generation.

The examples cover a Python 3.11 virtual environment, separate base and optional dependencies, Ollama readiness, a rights-cleared corpus, a starter run, a native PubMedQA smoke run, and offline report regeneration from a working copy. Run IDs, inputs and model provenance, rights-sensitive retention, missing outputs, and preservation of historical records are documented.

The changed files for this documentation phase are `README.md` and `docs/FINAL_README_AND_MAIN_PUBLICATION_REPORT.md`.

## Research and citation verification

- The five-question pilot means match the archived metrics. The four three-question variants match archived counts, timings, and prompt tokens, with bibliography-only counts checked against the recorded passage review. Raw means give 60.1% fewer prompt tokens and 41.88% lower answer latency for the budgeted profile versus legacy.
- In the matched ten-question study, saved native summaries confirm format compliance of 0/10 closed-book and 1/10 RAG for exact labels, and 10/10 in both arms for JSON schema. Schema strict correctness is 5/10 closed-book and 3/10 RAG. Sample size and model dependence limit interpretation.
- The software creator order matches CFF, project and Zenodo metadata. The IEEE paper author order and two supplied ORCIDs were verified. The IEEE DOI resolves to the paper record, and the DOI remains confined to the paper citation. [Paper DOI](https://doi.org/10.1109/iSmartComp69669.2026.11801337)
- All 16 run checksum inventories verified. The full file lists and hashes for all six historical runs match the previous inventories. The tracked synthetic demo and its warnings were preserved.

## Local verification

| Check | Outcome |
| --- | --- |
| Offline tests | 232 passed, zero failures or skips on macOS arm64, Python 3.11.7 |
| Statement coverage | 80% (2,509/3,130 statements) |
| Static checks | Ruff lint and formatting, scoped mypy, research integrity, Git diff and CFF 1.2.0 passed |
| Package metadata and provenance | Version 2.0.0, creator order, affiliations and DOI scope checked. All four existing release-package checksums verified against their declared source revision. |
| README links and commands | 23 relative links, all local anchors, seven shell block syntax checks, CLI parser checks, offline preflight, corpus verification and report regeneration on a copy passed. Crossref, ORCID, Ollama and GitHub workflow links responded. The paper DOI led to the IEEE Xplore record, which returned HTTP 202 to the read-only probe. |
| Mermaid | Mermaid 11 parsed the architecture as a flowchart. |
| Source inventory | Restricted file patterns and common credential patterns were absent from the tracked tree. |

The examples that generate model outputs were reviewed against the CLI without running new experiments. Docker remains unverified. The pre-existing verified release packages reference the metadata candidate `47602d51793f3e6efe8240883a62fb535b4ecbf3`; version 2.0.0 remains source code on main pending a separate tagging and release decision.

## GitHub publication and branch cleanup

The verified base was `c68e18a3bfbbe13101552d6f1a4ffff5d26a353a`. The README commit `bdf3834189dfea516ec9e943206a771a0cc5f4ae` was published by fast-forwarding local and remote `main` and pushing directly. The README served by GitHub matched the committed bytes. All previous candidate commits are reachable from `main`. This publication record follows the README commit. [Repository](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research) · [Published README](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/blob/main/README.md)

[GitHub Actions run 49141651330](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research/actions/runs/49141651330) completed successfully on the README publication commit. All six jobs passed: Python 3.10, 3.11 and 3.12, research integrity, offline retrieval/artifacts/citation metadata, and dependency audit. The workflow history records the run for the subsequent report-only commit separately.

Only the named temporary candidate branch was removed locally and remotely. The advertised GitHub branch list contains only `main`. The two pre-existing local phase branches were left for the owner. GitHub closed the previously opened PR #1 and recorded it as merged because its commits became reachable from `main` through the direct push. No PR merge command was used.

## Suggested GitHub presentation

**Description:** Reproducible research framework for evaluating retrieval-augmented generation and closed-book LLMs in healthcare question answering.

**Topics:** `retrieval-augmented-generation`, `rag`, `large-language-models`, `llm-evaluation`, `healthcare-ai`, `medical-question-answering`, `information-retrieval`, `reproducible-research`, `research-software`, `faiss`, `ollama`, `python`, `pubmedqa`.

**Social preview concept:** A light background and a two-lane technical diagram. One question feeds a closed-book model and a retrieval-augmented model, and both lanes converge at paired evaluation. Use the repository title and simple labels. Exclude patient imagery and performance claims.

Repository settings, topics, and social preview were left to the owner.
