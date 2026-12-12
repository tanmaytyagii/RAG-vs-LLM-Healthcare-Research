# Upgrade audit and progress

## Baseline

The inspected directory is a 63-file source snapshot under an unrelated parent Git worktree. GitHub DNS resolution failed in the shell, so development proceeds in the preserved snapshot. Its initial SHA-256 is `b7797807172598d51cdcab006c3b0533ea6bf9b8c8a99fa1526121244270e553` over sorted records of `<file SHA-256>  <relative POSIX path>\n`. The parent commit is irrelevant to this software. A byte-for-byte baseline copy was captured before editing.

Baseline on macOS 26.2 arm64 and Python 3.11.7, outside a virtual environment. The Python socket-blocked suite passed 156 tests and the integrity script passed. The installed requests stack emitted one compatibility warning. Disk availability was approximately 15 GiB. The sandbox blocked the physical-memory sysctl. Local model manifests showed Ollama DeepSeek-R1 1.5B and a cached MiniLM embedding model. Cache presence alone does not verify inference readiness. The default corpus directory contained no evaluation documents, and FAISS, Ruff and matplotlib were absent from the initial interpreter.

## Architecture and findings

The CLI loads authored or external questions, ingests PMC-derived text or PDFs into an embedding-backed FAISS index, runs the closed-book and RAG arms, scores responses, and writes statistics, Markdown and plots. Streamlit exposes interactive generation and run browsing. Keep the closed-book generation boundary, shared scorer, metric missingness, paired resampling, run-scoped output names and offline integrity tests.

The historical shared top-eight scoring search includes the same top-ranked passages used for RAG generation. System-specific prompts also change abstention and citation instructions, so that comparison estimates a system-policy effect. The judge originally reuses the generation model. Token matching and safety keywords support exploratory diagnostics. Dataset adapters lose native labels and source information, and retrieval relevance is largely unavailable. The original pairing drops all-null rows and permits cross-run complementary rows. Its fixed power threshold has no design justification.

Engineering priorities are complete attempt accounting, an atomic and inspectable run lifecycle, input validation, source and input fingerprints, no live generation during offline validation, and safe index loading. The original index uses pickle deserialization, retrieval logs query text, and CLI failures can occur before provenance is written. The existing CI matrix protects the base test suite but does not exercise the full artifact lifecycle. See [historical audit](REPOSITORY_AUDIT.md) for earlier defects and synthetic-artifact disclosure.

## Implementation order

1. Preserve baseline invariants while fixing data validation, run boundaries and provenance.
2. Implement explicitly versioned controlled and practical modes with independent reference inputs.
3. Add durable run records and offline report regeneration.
4. Add label-dependent measurements and calibration tooling, then validate the complete local workflow.

## Verified source identity

A read-only upstream clone succeeded after the network-enabled check. All 63 tracked files at upstream commit `c68e18a3bfbbe13101552d6f1a4ffff5d26a353a` matched the preserved pre-edit snapshot byte for byte. The upgraded workspace remains a snapshot. Its run provenance uses a source fingerprint and declines the unrelated parent commit.

## Implementation notes

- Added controlled and practical experiment profiles, native benchmark labels, independent references and explicit input retention.
- Added attempt status transitions, offline rescoring and report regeneration, and same-run statistical accounting.
- Replaced persisted native FAISS/pickle index loading with bounded JSON and tested a real FAISS round trip.
- The first clean dependency audit found advisories in the splitter and the install tools. Updated the compatible LangChain ranges and installer versions, then verified the updated environment.
- The original checksum finding was corrected in the [documented amendment](UPGRADE_REPORT.md#orcid-amendment).

Final clean validation passed 178 tests with 78% statement coverage, including real FAISS and synthetic plot rendering. The patched dependency environment passed pip check and the advisory audit. Docker access and real model generation were unavailable. [Final report](UPGRADE_REPORT.md)
