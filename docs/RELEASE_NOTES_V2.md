# Version 2.0.0 release notes

Local release candidate for the healthcare QA evaluation harness associated with [the IEEE paper](https://doi.org/10.1109/iSmartComp69669.2026.11801337). The harness evaluates sampled questions. The paper synthesizes 20 published studies.

## Changes

- Controlled comparisons share generation settings and independent scoring inputs. Practical comparisons retain system-specific instructions.
- Native tasks expose exact-label and Ollama schema contracts. Both arms keep first-attempt format, coverage and correctness denominators. Optional provider retention preserves full native Ollama responses for authorized local audits.
- Raw answers, retrieval decisions, paired scoring and failure events remain traceable to run manifests and artifact checksums. Statistical outputs retain paired sample sizes, missingness, exact binary testing where appropriate, and multiple-comparison controls for prespecified families.
- Structured JATS preprocessing can exclude bibliographies. Section-aware chunks and optional deduplication and context budgets record the selection policy and resource outcomes.
- The offline suite, research-integrity checks and audited index loading run without model downloads. The dashboard reads saved analyses.

## Software credits and paper citation

The software creators and published IEEE paper citation are recorded in [CITATION.cff](../CITATION.cff). [Software creator list](../README.md#software-creators) · [Published paper citation](../README.md#published-paper-citation)

## Migration

Rebuild indexes from the original rights-cleared corpus. The current index uses validated JSON storage. Legacy FAISS pickle metadata cannot be loaded and should never be deserialized to migrate it.

Select `--experiment controlled --task native --native-contract label-v1` to use exact labels. Native controlled retrieval now uses the original question text. Compare the new and historical runs as separate configurations. For structured evaluation, verify the local model/server pair and record `--native-contract schema-v1` explicitly. Keep old output directories and create a new run for any method change.

The saved experiments are development observations. Independent relevance judgments, MedQA confirmatory validation, and clinical validation remain pending. Current evidence and platform verification are listed in the [release readiness report](FINAL_RELEASE_READINESS_REPORT.md).
