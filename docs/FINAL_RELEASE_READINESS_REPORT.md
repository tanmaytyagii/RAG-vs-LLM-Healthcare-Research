# Final release readiness report

## Executive summary

The 2.0.0 candidate adds versioned native answer contracts, immutable per-attempt output evidence, and machine-readable reliability denominators. On the corrected ten-question PubMedQA development comparison, the schema contract met the frozen **95% first-attempt format target in each arm** with **10/10 valid per arm**. With the same ranked passages, the exact-label contract produced **0/10** valid closed-book answers and **1/10** valid RAG answers. All completed configurations and the earlier confounded batch are retained. These are development observations from one local model and corpus.

## Starting repository and historical failures

The project started clean on `codex/post-pilot-optimization` at `94a7f43cc4fb84b3b580f9fa8fdbbf95ba013446`, with the configured [GitHub origin](https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research) and no local release tags. The baseline used Python 3.11.7 for offline testing. The local Ollama runtime reported 16 GiB system memory and one suitable cached generation model, DeepSeek-R1 1.5B. FAISS and the pinned MiniLM installation were available locally.

The original two pilot runs and four three-question development runs were verified against their recorded artifact checksums. The historical development render asked for a single label and used Ollama, temperature 0, `think:false`, and a 64-token output cap. The adapter read the final `message.content` field and stored usage and finish reason. It did not persist the full response object or `thinking` field. Of 24 invalid outputs, 20 reached the cap while emitting explanatory content. Of the four that ended normally, three returned a punctuated label and one began with a label followed by explanation. There is no saved evidence that structured output was requested or that separate reasoning was mixed into final content. Truncation was observable and the label-only instruction was insufficient even on normal termination. Model capacity as an independent cause was not established.

An Ollama 0.23.0 probe with the cached DeepSeek digest used a simple arithmetic question with the JSON enum. With thinking disabled the model returned valid JSON and stopped. With thinking enabled it returned separate reasoning, hit the 256-token probe cap, and left `message.content` empty. This is limited capability evidence for the exact runtime and model. Both probe response objects are retained locally when the candidate is transferred.

## Implementation

The controlled arms use the same public labels, contract, provider settings and attempt policy. Native retrieval queries use original question text. Only RAG sees passages. The gold label is used after generation. The parser validates the entire final response; it never searches reasoning for labels. Ollama schema mode constrains a single JSON enum field and the client validates it independently. Full provider response objects and raw final/explicit reasoning fields are retained when opted in. Provider completion counts are used as reported. [Contracts and denominators](NATIVE_OUTPUT.md)

The CLI records format compliance, strict and valid-only correctness, execution, valid and nonempty coverage, explicit abstentions, invalid formats, empty responses, infrastructure failures and unscorable outcomes. The dashboard shows the relevant denominators, run type, configuration and provenance. Rescoring uses the saved contract and public options.

## Frozen development design

The candidate compared ten previously unused question IDs sampled from the PubMedQA PQA-L annotated corpus. The ten were all eligible under the title and official yes/no/maybe criteria after excluding the historical questions. The order uses ascending SHA-256 of UTF-8 `rag-output-v1:<PMID>`. Derived data contains public titles and official decisions. The original PubMedQA abstracts and long answers are outside dataset generation input. The development split is a local construction and model pretraining exposure is unknown. [Pinned upstream source](https://github.com/pubmedqa/pubmedqa/tree/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data)

| Item | Value |
| --- | --- |
| Upstream revision | `1cbae8e92f72f20c8d3747cbb3bf5bc53554d997` |
| Upstream PQA-L SHA-256 | `8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d` |
| Derived input SHA-256 | `4a2519097cb02076594cae05594fb2f21971c0fea5e745c3ff76f47ae1530ea8` |
| Corpus manifest SHA-256 | `6793bacd6b2993f06d819cd8aaa354e52d9f58107696fee74807000a3c117a45` |
| Initial plan SHA-256 | `c6c1c12b68f7854f2d13571cb7106cd4abaf4c4bbb681963536fd8cdb043f562` |
| Corrected plan SHA-256 | `82a345286e8381efc50933c3108a0180db11bbc4166254b823bb5020e826fb72` |
| Generator and digest | DeepSeek-R1 1.5B, `e0979632db5a88d1a53884cb2a941772d10ff5d055aabaa6801c4e36f3a6c2d7` |
| Embeddings and index | MiniLM-L6-v2 revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, FAISS |
| Corpus | CC BY 4.0 JATS, PMC12947527, PMC5647555, PMC6670135 and PMC9783125 |
| Decoding | Seed 42, temperature 0, top-p 0.9, repetition penalty 1.1, 128 output tokens, `think:false`, one attempt |
| Retrieval | Top 4, chunk size 800, overlap 120; D searches 12 candidates and applies deduplication and an approximate 1,800-unit context budget |

The ten IDs and native labels were frozen locally before the first requests. The initial batch used a rendered question whose format instruction also entered retrieval. It yielded exact-label format counts 0/10 closed-book and 3/10 RAG, with 10/10 per arm for each schema configuration. Its ranked passages differed across the two output instructions. That batch remains under the original IDs `20261212T182923Z_733942`, `20261212T182957Z_4051b2`, `20261212T183015Z_9e844f`, `20261212T183037Z_1e7c67` and `20261212T183055Z_3579f0`. The correction was locked before repeating the full comparison. The sample, decoding, configurations and acceptance criterion stayed fixed. In the corrected primary contrast, every ranked passage ID and score matched between L and S.

## Corrected first-attempt results

| Configuration and run ID | Format valid, LLM / RAG | Strict correct, LLM / RAG | Correct among valid, LLM / RAG |
| --- | --- | --- | --- |
| L · Section, exact label · `20261212T183201Z_b2e9a5` | 0/10 · 1/10 | 0/10 · 0/10 | Undefined (0/0) · 0/1 |
| S · Section, schema · `20261212T183230Z_ab23b6` | 10/10 · 10/10 | 5/10 · 3/10 | 5/10 · 3/10 |
| A · Legacy, schema · `20261212T183249Z_fe4b6f` | 10/10 · 10/10 | 5/10 · 7/10 | 5/10 · 7/10 |
| B · Clean, schema · `20261212T183313Z_16e255` | 10/10 · 10/10 | 5/10 · 5/10 | 5/10 · 5/10 |
| D · Budgeted section, schema · `20261212T183332Z_cd44d8` | 10/10 · 10/10 | 5/10 · 5/10 | 5/10 · 5/10 |

All 100 first attempts executed and each arm/configuration had 10/10 nonempty outputs. The closed-book and RAG exact-label arms returned 10 and nine invalid formats, respectively; one RAG output reached the cap. All 80 schema outputs stopped and passed the contract. There were zero exact abstentions, infrastructure failures, empty answers or unscorable observations. Closed-book schema predictions were identical across the four retrieval profiles. The two schema arms in S disagreed in correctness on six questions. The descriptive paired RAG-minus-LLM difference in S was −20 percentage points (95% paired bootstrap interval −60 to +30; exact McNemar p = 0.6875). Ten observations per arm cannot establish population compliance, a factual RAG effect, statistical significance, or clinical usefulness.

## Efficiency and retrieval

Every mean below uses ten measured observations per displayed arm. Prompt and completion values are provider counts. Latency is end-to-end answer wall time; RAG retrieval and generation were also timed separately. Index build is outside answer wall time. Profiles ran in sequence with one cached model, so hardware warm-up and caching can affect latency.

| Profile | Mean prompt tokens LLM / RAG | Mean completion tokens LLM / RAG | Mean wall seconds LLM / RAG | RAG retrieval seconds | RAG generation seconds | Selected passages |
| --- | --- | --- | --- | --- | --- | --- |
| L | 80.9 / 611.6 | 57.3 / 47.2 | 0.811 / 1.367 | 0.008 | 1.359 | 40 |
| S | 90.9 / 621.6 | 8.6 / 7.9 | 0.284 / 0.920 | 0.007 | 0.913 | 40 |
| A | 90.9 / 900.6 | 8.6 / 7.5 | 0.277 / 1.263 | 0.007 | 1.256 | 40 |
| B | 90.9 / 629.1 | 8.6 / 7.6 | 0.287 / 0.914 | 0.007 | 0.907 | 40 |
| D | 90.9 / 472.8 | 8.6 / 8.0 | 0.288 / 0.758 | 0.008 | 0.750 | 34 |

**Recommended starting profile: cleaned JATS preprocessing without a context budget (`--preprocessing clean`).** It preserves four passages per question and showed approximately 30.1% fewer mean prompt tokens than legacy. The budgeted profile saved a further 24.8% relative to cleaned and produced the same native RAG decisions, while delivering six fewer passages over the ten questions. Schema profiles retrieved from three of the four corpus articles. The collection has no annotated passage or document relevance and the PubMedQA source abstracts were excluded from generation. These counts capture passage breadth and cost. They cannot establish how much independently relevant evidence survived the budget or explain the official-label changes. Legacy remains a reference. Select budgets for deployment only after scoring evidence coverage on separately annotated questions.

## Verification and security

| Check | Observation |
| --- | --- |
| Baseline | 212 offline tests passed, zero skipped, 80% statement coverage |
| Candidate | 232 offline tests passed, zero skipped, 80% statement coverage (2,509/3,130) |
| Critical modules | Native parser and accounting 97%, harness 93%, Ollama/backend adapter 78%, artifacts 89%, reproduction CLI 66% |
| Static and smoke | Ruff lint and formatting, five-module mypy, Python compilation, research-integrity checks, offline preflight, and four synthetic-fixture FAISS smoke cases passed |
| Live artifact replay | A copied S run regenerated a report and reproduced all 20 native correctness values offline; Streamlit AppTest displayed the saved native denominators |
| Packaging | The 2.0.0 wheel built locally; package dependency metadata was consistent |
| Advisory scan | The live Python advisory check found zero known vulnerabilities in the 123 installed packages it audited. This is environment-specific. |
| CI | The workflow's YAML structure, permissions, matrix, test commands, integrity guards, citation step and advisory step were reviewed. Hosted GitHub Actions have yet to run on this candidate. |
| Docker | Client available. Local Docker validation did not finish, so no Docker build or runtime is certified. |
| Source audit | The tracked results directory contains only the preserved synthetic demo. Tracked-file inventory and common credential-pattern checks found no expected secret, model-weight or generated experiment artifact. This was a targeted scan. |

The local test environment was macOS arm64 and Python 3.11.7. Hosted Linux, Python 3.10 and 3.12, Docker, other generation backends, and a larger formal experiment are outside the verified execution results above. The coverage target of 85% remains open. CFF 1.2 schema validation passed. The paper DOI remains in the preferred paper citation with its verified publisher author order. The software author entry reflects the project maintainer identified in the Git history, and the paper entry preserves both verified ORCIDs. [Paper DOI](https://doi.org/10.1109/iSmartComp69669.2026.11801337)

The local branch is `codex/v2-release-candidate`. The verified candidate code commit is `387ca7eedbb230874204723b3741faf642739442`. The final reporting commit follows that commit; `git rev-parse codex/v2-release-candidate` gives the package source revision. Corrected runs were produced from clean experiment commit `a19f118b9e827efe75508c2f0260cf53c15e185d`. Full local artifacts include manifests, run and attempt ledgers, prompts, provider outputs, retrieval decisions, metrics, paired analyses and checksums. The separate candidate aggregate bundle contains only reviewed metadata, numerical outputs, upstream identifiers and hashes. It omits source documents, benchmark rows, model weights, prompts and raw provider responses.

## Readiness decisions

| Area | Status |
| --- | --- |
| Local software development | Ready for owner review |
| Offline verification | Passed on the recorded environment |
| Genuine experimental execution | Verified for the pinned cached Ollama, MiniLM and FAISS configuration |
| Exploratory research | Ready to report with the documented scope and confounds |
| Public software release | Candidate prepared; owner review and hosted CI pending |
| Confirmatory MedQA research | Proposed; authorized dataset export and corpus, separation audit, separate MedQA contract validation, and frozen analysis plan required |
| Clinical validation | Unevaluated |

The [formal study plan](FORMAL_STUDY_PLAN.md) proposes a five-percentage-point paired accuracy difference, exact two-sided McNemar testing, a paired interval and missingness sensitivity. Under the prospective 20% discordance assumption, 658 usable pairs are needed for 80% power at α = 0.05, or 732 attempted questions under 10% unusable pairs. The proposal depends on the final rights, sampling and clustering review. No MedQA confirmatory inference was run.

## Owner publication commands

Review the candidate contents before pushing. Keep default branch `main`, retain read-only default workflow permissions, and require the tested CI jobs and owner review in the main branch ruleset. Use the IEEE DOI as the optional project homepage. The branch, metadata, tag and release commands below are for the owner to run after approval.

~~~bash
git switch codex/v2-release-candidate
git status --porcelain
git rev-parse HEAD
git push -u origin codex/v2-release-candidate
gh pr create --base main --head codex/v2-release-candidate --title "Prepare v2.0.0" \
  --body-file docs/RELEASE_NOTES_V2.md
gh pr checks --watch
~~~

After owner review and merge, inspect the exact reviewed `main` revision and its hosted CI before tagging.

~~~bash
git switch main
git pull --ff-only origin main
git log -1 --oneline
git status --porcelain
git tag -a v2.0.0 -m "Healthcare RAG vs LLM Research v2.0.0"
git push origin refs/tags/v2.0.0
gh release create v2.0.0 --verify-tag --draft --title "v2.0.0" \
  --notes-file docs/RELEASE_NOTES_V2.md
~~~

Inspect the draft and approved assets in GitHub before publishing. For optional repository metadata, use the following command.

~~~bash
gh repo edit tanmaytyagii/RAG-vs-LLM-Healthcare-Research \
  --description "Reproducible research framework for comparing retrieval-augmented and closed-book LLMs in healthcare QA, accompanying an IEEE paper." \
  --homepage "https://doi.org/10.1109/iSmartComp69669.2026.11801337" \
  --add-topic retrieval-augmented-generation,rag,large-language-models,llm-evaluation,healthcare-ai,medical-question-answering,information-retrieval,research-software,reproducible-research,faiss,python,statistical-analysis
~~~

For future archival, follow the [Zenodo checklist](RELEASE.md#zenodo) before publishing. The repository has no archival DOI. No remote write or public release was performed.
