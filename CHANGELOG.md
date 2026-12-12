# Changelog

## 2.0.0 (release candidate)

- Added controlled and practical experiment modes, independent scoring references, native label tasks, and corpus overlap checks.
- Added durable attempts, run provenance, output hashes, and offline report regeneration.
- Added retrieval ranking metrics, blinded human scoring support, an independent judge pass, and paired binary analysis.
- Replaced persisted pickle loading with bounded JSON index storage. Legacy indexes require rebuilding from corpus documents.
- Added network-blocked regression and FAISS integration tests. Preserved the historical synthetic artifacts and survey provenance.

- Verified two genuine local runs and independently regenerated their statistics and objective scores.
- Corrected both supplied ORCID identifiers, verified the paper metadata, and tightened corpus licensing, exact prompt retention and report reconciliation.

- Added structured JATS bibliography filtering, section-aware chunking, audited context selection, and symmetric answer-language and format diagnostics.
- Ran four separately identified PubMedQA development ablations. Preserved strict-format failures and the historical pilot. See the development report for measured context and latency observations.
- Added versioned native output contracts, first-attempt native outcome accounting, and opt-in Ollama provider-response retention.
- Synchronized the owner-confirmed software creator order across citation, package, and archival metadata. Preserved the IEEE paper citation and its author order.
