# Frozen development ablation

This exercise uses native PubMedQA labels with independently retrieved context. It differs from the upstream abstract-conditioned task, the historical starter pilot and the proposed MedQA confirmatory study.

## Frozen inputs and eligibility

The upstream PQA-L repository supplies MIT-licensed data at revision `1cbae8e92f72f20c8d3747cbb3bf5bc53554d997`. The downloaded data and license were verified locally and no upstream abstracts were included in prompts or the development subset. In topic order, select the smallest unused numeric PMID with a native yes/no/maybe label whose question title matches pneumonia, type 2 diabetes or metformin, and hypertension. This yielded `17323047`, `12145243`, and `15053041`. Neither the native label values nor generation outcomes entered the selection rule. This is a small, topic-matched diagnostic subset. Research questions concerning a specific study can remain unanswerable from general reviews. No qualified passage or claim labels were available. The original five starter questions and prospective MedQA test split were excluded. [PQA-L source](https://github.com/pubmedqa/pubmedqa)

The frozen plan was recorded 12 December 2026 at 17:55 UTC before generation. Dataset SHA-256 `50b8866beb8c44031525df96f2dc456fe6c3f79c0f644b0fcbedebdcbc5ac542`. Upstream input SHA-256 `8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d`. Corpus manifest SHA-256 `6793bacd6b2993f06d819cd8aaa354e52d9f58107696fee74807000a3c117a45`. The same four CC BY 4.0 PMC documents served every configuration. Raw JATS files matched the XML checksums retained from the historical corpus acquisition. Flattening those four raw files in mode A reproduced the original historical text hashes. Topical and question-level contamination checks were run before generation. Publication-level pretraining contamination cannot be ruled out.

## Design

One warmed loopback Ollama 0.23.0 service ran A then B then C then D with the cached DeepSeek-R1 1.5B tag and the same observed digest `e0979632db5a88d1a53884cb2a941772d10ff5d055aabaa6801c4e36f3a6c2d7`. The runs used CPU MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, FAISS, seed 42, temperature 0, no-thinking, 64 output tokens, and the same English instruction in both arms. Native correctness required a single official label, ignoring case and surrounding whitespace. Extra prose or punctuation invalidated the format. No retries or threshold changes were allowed. Saved prompts verify that only RAG received retrieved context.

| Variant | Change relative to previous stage | Run ID |
|---|---|---|
| A | Legacy abstract/body extraction and dense top four | `20261212T175805Z_73809c` |
| B | Explicit exclusions and cleaned text, with character chunking retained | `20261212T175822Z_cf843a` |
| C | Section-boundary chunking and heading prefixes | `20261212T175836Z_2daa51` |
| D | C with 12 candidates, exact normalized deduplication, and a fixed 1,800 UTF-8 byte context budget | `20261212T175849Z_4a7883` |

D was fixed from the chunk scale before runs. This is a conservative byte proxy rather than a calibrated token budget. D bundles expanded candidates and budgeting; no duplicate-text removal occurred in these recorded queries. Variant order was fixed, with no repeated cold-start trial.

## Results

Every run had three complete pairs and zero failed execution attempts. All 24 responses violated the frozen format. Twenty had provider finish reason `length`. No substantial non-Latin script was flagged. All arms therefore measured **0/3 strict native correctness**. These outcomes identify an output-contract bottleneck. The runs cannot rank configurations by underlying factual or clinical correctness. Unavailable retrieval labels, clinical scores, lexical references and citation support remain missing.

| Variant | Chunks | Bibliography-only chunks among selected | RAG / closed-book correct | RAG mean prompt tokens | Closed-book mean prompt tokens | RAG wall time, s | Closed-book wall time, s |
|---|---:|---:|---|---:|---:|---:|---:|
| A | 478 | 5 / 12 | 0/3 / 0/3 | 987.3 | 76.7 | 1.769 | .972 |
| B | 439 | 0 / 12 | 0/3 / 0/3 | 589.0 | 76.7 | 1.382 | .961 |
| C | 506 | 0 / 12 | 0/3 / 0/3 | 549.3 | 76.7 | 1.262 | .946 |
| D | 506 | 0 / 9 | 0/3 / 0/3 | 394.0 | 76.7 | 1.028 | .961 |

Bibliography-only counts are a descriptive inspection of the retained passages, not expert relevance judgments. B–D excluded four reference sections, four acknowledgments, two funding sections and two conflict sections, totaling 88,309 extracted characters and 13,277 estimated word tokens. The ranking offered more substantive passages after cleanup. Many still did not directly answer the study-specific question. D retained nine of 36 candidates and rejected 27 under its byte budget. Measured context sizes were 1,688, 1,314 and 1,575 bytes.

| Variant | Corpus processing, s | Document embedding, s | FAISS construction, s | RAG query embedding, ms | RAG vector search, ms | RAG selection, ms | RAG scoring, ms | RAG prefill, s | RAG decode, s | RAG generation, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3.086 | 3.969 | .114 | 7.49 | .86 | .07 | .15 | 1.143 | .555 | 1.760 |
| B | 2.904 | 2.675 | .093 | 8.66 | .44 | .06 | .23 | .664 | .636 | 1.372 |
| C | 2.715 | 2.764 | .114 | 8.98 | .53 | .06 | .17 | .621 | .569 | 1.252 |
| D | 2.218 | 2.795 | .091 | 6.15 | .45 | .17 | .20 | .411 | .549 | 1.021 |

A to D reduced measured RAG input by about 60% and mean answer time by about 42% in this warm, fixed-order exercise. The increased section-aware index size is a trade-off. Warm measurements and corpus processing timings are observational. A new output-format study should isolate the backend and compare an equivalent constrained native decoder in both arms on a new frozen development set. Retain A as the legacy comparison. These data do not justify choosing a best configuration for confirmatory research.

The local plan, rights-cleared inputs and saved answer records stay under ignored local directories. The run IDs above identify checksummed artifact directories. Use `scripts/summarize_development.py` for a read-only comparison. No historical pilot question was rerun.

The development code retains the original emitted answer content with outer whitespace trimmed by the existing response wrapper. Subsequent runs also retain the provider text before trimming in a separate field. No saved development artifact was changed.
