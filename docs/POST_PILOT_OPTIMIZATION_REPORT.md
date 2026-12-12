# Post-pilot optimization and release readiness

## 1. Executive summary

The post-pilot branch adds structure-aware JATS preprocessing, optional ranked context selection, and symmetric generation diagnostics. A frozen three-question PubMedQA sample completed four real development ablations with zero failed execution attempts. Cleanup removed bibliography-only hits from the inspected results. The budgeted variant used fewer prompt tokens and less wall time. All 24 outputs violated the fixed native-label contract, so these observations cannot rank factual correctness or support clinical claims.

## 2. Original failure modes

The historical starter pilot contained bibliography retrieval, language switching, CAP/COPD confusion, loss of source qualifiers, and an unsupported threshold rewarded by lexical overlap. It also showed substantial prompt growth. The entire historical run and its [error analysis](POST_PILOT_ERROR_ANALYSIS.md) were preserved byte for byte.

## 3. Root causes addressed

Added structural classification for source noise and provenance, section boundaries for context integrity, rank-preserving selection for context overhead, and explicit diagnostics for output-format problems. These changes address engineering mechanisms. They do not establish that a specific mechanism caused the original model’s language switch.

## 4. Files modified

Core changes span `corpus_preprocessing.py`, `context_selection.py`, `rag_pipeline.py`, `research.py`, `llm_baseline.py`, `harness.py`, `config.py`, `scripts/reproduce.py`, `scripts/summarize_development.py`, `app.py`, packaging and CI. Tests cover source structure, stable IDs, fallback, context budgets, output flags, raw response handling, arm isolation and offline integration. README, release and protocol documentation describe the new paths. Paper and citation records were kept as verified.

## 5. Architecture changes

Raw corpus inputs pass into versioned extraction before the existing character splitter or new section-preserving split. MiniLM embeds chunks for FAISS. Optional context selection operates after dense search. Controlled generation continues to use the same prompts and model settings, with context supplied only to RAG. Diagnostics and statistical scoring are downstream of saved generation.

## 6. Corpus preprocessing improvements

Explicit JATS exclusions support references, acknowledgments, funding and conflicts. Abstract, methods, results, tables and captions remain available by default. Audits retain original and processed hashes, excluded section kinds and counts, removed lengths, and section identifiers. Legacy and cautious PDF/TXT fallback paths remain available. Table spans and exact page attribution in cleaned PDF fallback remain limited. [Corpus preprocessing](CORPUS_PREPROCESSING.md)

## 7. Retrieval improvements

The existing embedding model and dense FAISS search remain the reference. Optional selectors preserve candidate order, remove normalized duplicate passages, enforce the rendered context budget and record reasons and citation ranks. The four ablations used provider measurements for prompts and a clearly labeled byte cap for D. Exact counting accepts a local tokenizer. No hybrid or cross-encoder reranking was implemented because this experiment lacked independent relevance labels and the strongest observed failure was structural noise. [Retrieval optimization](RETRIEVAL_OPTIMIZATION.md)

## 8. Generation reliability

Both controlled arms can receive the same explicit English instruction. Non-Latin script flags are heuristic. The pipeline records native-format, citation and length violations, keeps emitted answer content and classifies empty answer text separately from transport and schema failures. The final checkout also records provider text separately from the historical trimmed answer representation. No translation, retry or pneumonia-specific logic was added.

## 9. Evaluation improvements

Strict scoring remains unchanged and evaluates the exact single-label contract. Lexical overlap remains a secondary diagnostic. Independent fact, support and citation annotation infrastructure remains separate from native scoring. The three development questions use upstream PubMedQA native labels with independently retrieved context, a different task from upstream abstract-conditioned evaluation. No clinical annotations or substitute gold were created.

## 10. Actual experiments

A–D each used the same three frozen development IDs from PQA-L and the same four CC BY JATS articles. These IDs differ from the five starter pilot questions and the proposed future MedQA test. Generation used the verified cached Ollama model and MiniLM weights, with networking limited to the loopback service. No paid calls or model downloads were made. [Frozen development design and observed results](DEVELOPMENT_ABLATION_REPORT.md)

## 11. Ablation results

A returned five bibliography-only chunks out of twelve selected; B and C returned none out of twelve and D none out of nine by inspection. All scored arms were 0/3 because every output violated the planned format. Twenty of 24 outputs were marked length-truncated. No significant correctness claim or selection of the best retriever is warranted.

## 12. Performance trade-offs

RAG prompt tokens were 987.3, 589.0, 549.3 and 394.0 for A–D. RAG wall time was 1.769, 1.382, 1.262 and 1.028 seconds. C and D indexed 506 chunks versus 439 in B. Timer breakdowns distinguish preprocessing, document embedding, FAISS construction, query embedding, vector search, selection, scoring, provider prefill, decode and total answer time. Runs used a warmed model with fixed variant order. Cold starts and mixed-load deployment were not measured. [Timing breakdown](DEVELOPMENT_ABLATION_REPORT.md#results)

## 13. Actual tests and coverage

Original offline baseline **199 passed**, 79% statement coverage. Final socket-blocked suite **212 passed, zero failures and zero skips**, 80% of 3,006 statements with existing coverage exclusions. Exact local tokenizer tests reused the installed 0.22.2 package. The 85% target remains unmet. Ruff lint and formatting, configured scoped mypy, compilation, integrity guards, pip consistency, workflow YAML, and CFF 1.2.0 schema all passed. Streamlit AppTest exercised all pages, the actual development comparison and the preserved historical dashboard.

## 14. Historical checksum verification

Both historical runs passed all 16 manifest-listed checksums per run. Migration verified every file in both historical run trees before and after installation, including files beyond those lists. The synthetic audit files and historical error analysis were preserved exactly. Local development run IDs are separate. No historical question was rerun.

## 15. Local commits

Branch `codex/post-pilot-optimization`, based on validated release candidate `8fd4a4b`. All four live runs record clean implementation commit `c72cad32739ab1d86cfdb9461fe3554384be1161`. The following local commit contains release documentation, comparison Dashboard, and final diagnostics. Run `git log -2 --oneline` to see both local IDs.

## 16. Remaining scientific limitations

Three topical study questions and general review articles give limited answerability. Independent relevance annotations and blind expert review are unavailable. All native labels failed at the format boundary. The fixed-order warmed timings are descriptive and model pretraining exposure is unknown. These experiments should not guide clinical decisions.

## 17. Remaining infrastructure blockers

Hosted GitHub Actions and container workflow are still unverified. This run reused the existing local inference environment and did not reattempt Docker or change remote settings. The exact local tokenizer used for budgeting was not available for this model, so D enforced bytes rather than generator tokens. Pip consistency in the offline test environment does not establish compatibility across all deployment environments.

## 18. Public software release readiness

The local candidate is ready for owner review and hosted validation. A completed confirmatory clinical study is not a prerequisite for an explicitly experimental software release. Include the format failure and scope limits in release notes, and review licensure before sharing any corpus or raw outputs. No remote publication, tagging or DOI minting occurred. [Release checklist](RELEASE.md)

## 19. Confirmatory research readiness

Pending a cleared MedQA data revision, independent support and relevance labels where appropriate, stable native decoding and an approved sampling plan. The upstream repository has an MIT notice and the BigBio mirror lists the dataset license as unknown. That does not establish redistribution rights for a specific test export. No MedQA split was acquired or executed in this task. [Upstream MedQA](https://github.com/jind11/MedQA) · [BigBio mirror](https://huggingface.co/datasets/bigbio/med_qa) · [Proposed study](FORMAL_STUDY_PLAN.md)

## 20. Exact next steps

1. Inspect the saved development ablations using `python scripts/summarize_development.py results/runs/20261212T175805Z_73809c results/runs/20261212T175822Z_cf843a results/runs/20261212T175836Z_2daa51 results/runs/20261212T175849Z_4a7883`.
2. On a separate frozen set, test a shared constrained native-output contract in both arms without changing how the four saved runs were scored.
3. Collect independent relevance judgments before deciding whether to add hybrid retrieval, reranking, or a calibrated generator-token budget. Freeze configuration before held-out evaluation.
4. Run hosted CI on an owner-approved push and validate Docker if included in the release. Read the release notes before making any artifacts public.

| Phase | Status | Scope or remaining issue |
|---|---|---|
| 1 | COMPLETE | Baseline and artifact protection |
| 2–3 | COMPLETE | Structured preprocessing and opt-in section-aware chunking with fallback limits |
| 4 | COMPLETE | Incremental dense alternatives evaluated. Hybrid and reranking not justified here. |
| 5 | PARTIALLY COMPLETE | Strict byte budget verified live. Exact generator-token calibration remains pending. |
| 6–7 | COMPLETE | Symmetric instructions and downstream diagnostics. No retry policy selected. |
| 8 | PARTIALLY COMPLETE | Native-label validity tested. Qualified clinical and retrieval validation remain unavailable. |
| 9–10 | COMPLETE | Frozen independent development sample and four actual ablations |
| 11 | NOT APPLICABLE | Optional historical rerun deliberately omitted |
| 12 | PARTIALLY COMPLETE | Measured stage timings. Cold-start comparison absent. |
| 13 | PARTIALLY COMPLETE | Full local suite passed. The 85% coverage target was unmet. |
| 14–15 | COMPLETE | Dashboard and documentation, including observed results |
| 16 | PARTIALLY COMPLETE | Local release commits and notes. Hosted CI and container validation pending. |
| 17 | COMPLETE | This report and verified local handoff |
