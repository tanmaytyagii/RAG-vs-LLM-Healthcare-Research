# Upgrade report

## Executive summary

The upgraded snapshot supports two explicit research protocols, offline verification with real FAISS, auditable run failures, and traceable analysis. No genuine paired experiment was performed. The IEEE paper synthesizes prior studies, while this repository supplies separate experimental infrastructure. The synthetic audit artifacts are byte-for-byte unchanged.

## Original source and changes

The starting snapshot matched the 63 tracked files in upstream commit `c68e18a3bfbbe13101552d6f1a4ffff5d26a353a`. Source identity was verified in a separate temporary clone. The upgraded workspace retains its original directory and does not record the unrelated parent Git commit as research provenance. [Baseline audit](UPGRADE_AUDIT.md)

| Area | Original state | Upgraded behavior |
|---|---|---|
| Methodology | Practical arm prompts and scoring evidence from the same index | Explicit controlled and practical CLI modes, shared independent reference inputs, actual RAG passages recorded independently |
| Datasets | Mostly text references, sparse metadata | Preserved native labels and options, BioASQ list handling, validation and explicit reference sidecars |
| Statistics | Question-only pivot and fixed power labeling | Within-run pairs, planned denominators, exact McNemar, exploratory intervals, declared Holm families and binary missingness sensitivity |
| Failure handling | Partial scored CSV could lose both-arm failures | Append-only planned/running/terminal attempts and atomic run status |
| Source and outputs | Partial manifest, no verified rescoring inputs | Source and input hashes, model settings, run checksums, report regeneration, optional licensed objective rescoring |
| Index safety | Shared native FAISS/pickle persistence | Run-local CLI indexing and bounded JSON for interactive persistence |
| Review | Same-model optional judge and detached proxy scores | Separate strict judge, blinded human export, adjudicated scoring, calibration summaries |

## Implementation and architecture

Added `research.py`, `run_artifacts.py`, `annotations.py`, `judge_evaluation.py`, a network-blocked pytest entry point, backend and research regression tests, a macOS arm64 offline constraints file, academic guides, and an unreleased changelog. Updated the harness, adapters, generator, RAG pipeline, prompts, configuration, provenance, scoring, statistics, reports, CLI, dashboard, notebook, CI, build files, and citation and contributor documentation. Core module boundaries and previously tested legacy Python calls were preserved. The CLI intentionally excludes the legacy retriever-derived scoring path. Legacy persisted indexes require rebuilding from source. [Architecture](ARCHITECTURE.md) · [Protocol](EVALUATION_PROTOCOL.md) · [Metrics](METRICS.md)

## Validation

| Check | Actual result |
|---|---|
| Pre-edit snapshot | 156 tests passed under a Python networking guard. Integrity checks passed. |
| Upgraded clean Python 3.11.7 arm64 environment | 178 passed, 0 failed, 0 skipped. Statement coverage was 78% under configured coverage exclusions. |
| Offline integration | Real FAISS indexing and JSON reload, deterministic embeddings, mocked generation, both-arm failures, independent prompt inputs, report regeneration and objective rescoring passed. |
| Local quality gates | Ruff lint and formatting, targeted mypy on four core modules, compile checks, integrity script and static CLI validation passed. |
| Presentation | PNG generation from synthetic test rows passed. All four Streamlit pages rendered in AppTest and the empty dashboard was verified. Notebook code cells compiled. |
| Dependencies | Clean resolved environment passed `pip check`. After updating the advisory-affected splitter, pip and setuptools, `pip-audit` reported no known vulnerabilities in the audited environment. |
| Attribution | CFF passed schema 1.2.0 validation. The paper DOI is recorded under the paper citation as supplied. Independent publication resolution was unavailable. The original checksum finding was superseded by the amendment below. |
| Genuine model execution | An installed Ollama tag was found on disk, but the local backend digest check failed. The default corpus had no documents. No generation probe or paired pilot was executed. |
| Remote CI and Docker | GitHub Actions execution was not observed. Docker daemon access was denied in this environment, so Docker build/runtime checks were not executed. |

## Reproducibility and security

Use a clean checkout when publishing results. Pin the actual model, embeddings and dataset revisions, verify corpus bytes against the manifest, and keep private run inputs outside release artifacts. The CLI persists complete attempt records and makes statuses and exclusions visible. Retained inputs and generated answers can contain licensed excerpts. Review them before sharing. Use report-only regeneration for analysis and the licensed rescoring path to recompute objective metrics. [Steps](REPRODUCIBILITY.md) · [Security policy](../SECURITY.md)

## Readiness and blockers

| Use | Status |
|---|---|
| Local development | Ready in the tested isolated environment |
| Offline evaluation infrastructure | Verified with deterministic synthetic fixtures |
| Genuine experimental execution | Requires a reachable model, verified embedding runtime and suitable rights-cleared corpus. Live provider contracts remain unverified. |
| Academic artifact release | Pending genuine pilot, full CI, independent review, and owner authorization |
| Confirmatory research analysis | Pending approved corpus and dataset freeze, sample plan, qualified annotations where required, and actual observations |

Peak memory, billed cost, and clinical safety remain unavailable. Prompt wording mitigates some source instruction following, but prompted models may still be influenced by source text. The near-duplicate and split checks have bounded coverage. Backend use and model pretraining membership cannot be verified from the recorded artifacts alone. [Limitations](LIMITATIONS.md)

## Release preparation

Review increments in this order. First land protocol, schema and closed-book invariants. Next land artifact, security and analysis changes. Then land tests, environment and documentation. Review the first genuine run in a separate change. No commits, pushes, release, visibility changes or software DOI were created.

Suggested GitHub description: Companion research framework for reproducible evaluation of RAG and closed-book language models in healthcare question answering. Suggested topics: retrieval-augmented-generation, llm-evaluation, healthcare-ai, medical-question-answering, faiss, reproducible-research, and statistical-analysis. Keep publication metadata and release assets subject to verified attribution and redistribution rights. [Release checklist](RELEASE.md)

## ORCID amendment

The earlier manual check transcribed the first block as 0000 instead of 0009. The official MOD 11-2 algorithm applied to the actual identifiers returns check digits 5 for Tanmay Tyagi and 6 for Khushi Saroha. Both supplied IDs are in the citation file. Checksum validation establishes syntax only. Profile ownership was unverified. See the [ORCID algorithm](https://support.orcid.org/hc/en-us/articles/360006897674-Structure-of-the-ORCID-Identifier).
