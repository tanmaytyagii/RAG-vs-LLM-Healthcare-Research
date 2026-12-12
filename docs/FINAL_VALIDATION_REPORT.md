# Final validation and release handoff

Verified on 12 December 2026. The paper is a survey synthesis. This repository runs a separate paired experimental protocol.

## Executive summary

The upgraded source is in an independent local Git checkout. A genuine two-question smoke test and a five-question controlled pilot completed with actual Ollama generation, cached MiniLM embeddings, FAISS, audited prompts, and persisted reports. The pilot observed lower lexical overlap and higher latency for RAG. It measured neither factual correctness nor clinical validity.

## 1. Git migration

Remote origin is `https://github.com/tanmaytyagii/RAG-vs-LLM-Healthcare-Research.git`. Its HEAD matched the recorded upstream base `c68e18a3bfbbe13101552d6f1a4ffff5d26a353a`. The independent branch is `codex/validated-research-harness`. The migrated experimental implementation was committed as `55c3d955c123ed777cb264dac63eb9041d44c226`. Both run manifests record that commit and a clean tree.

## 2. Backup verification

The original downloaded directory was preserved. The verified backup contains 78 allowlisted files and SHA-256 checksums. The transfer preserved all 78 byte for byte, including the eight historical synthetic files, before new review fixes. Relative to upstream, the backed-up upgrade changed 34 tracked paths and added 15. The backup excludes environment secrets, cache and model files, restricted data, logs, and parent Git metadata.

## 3. ORCID correction

The previous manual validation mistyped the first block. Official MOD 11-2 checksums are 5 for Tanmay Tyagi and 6 for Khushi Saroha. Both now appear in the software and paper author metadata. Public registry records returned HTTP 200 with matching public display names. This corroborates assignment and does not authenticate the account holders. The official algorithm, valid and invalid forms, and a terminal X have regression tests. [Documented amendment](UPGRADE_REPORT.md#orcid-amendment) · [ORCID algorithm](https://support.orcid.org/hc/en-us/articles/360006897674-Structure-of-the-ORCID-Identifier)

## 4. Publication metadata

IEEE-deposited Crossref metadata confirmed the title, author order, conference, publisher, year, and DOI. The DOI returned a redirect to IEEE Xplore document 11801337. Full-text inspection of the IEEE landing page remained unavailable. CFF schema 1.2.0 passed. The DOI is assigned to the paper citation only. [Crossref record](https://api.crossref.org/works/10.1109/iSmartComp69669.2026.11801337) · [IEEE Xplore](https://ieeexplore.ieee.org/document/11801337)

## 5. Independent code review

Reviewed both generation modes, model parity, benchmark loaders, independent references, judge input blinding, annotation import, artifact state, statistics, index persistence, CLI, dashboard and CI. Confirmed that native labels and evaluation-only fields remain outside generation prompts. Reports now reconcile completed attempt keys to the metric rows and reject mismatches. Licensed retention preserves exact rendered prompts in addition to their hashes. Raw outputs preserve the Ollama finish reason and usage. Index reload now checks embedding revision and rejects symlink paths. Corpus parsing accepts a single JATS article and validates canonical PMC identifiers and article-level license URLs rather than matching substrings. The dashboard shows terminal-failure counts. Tests cover these boundaries and the public input used for native PubMedQA scoring.

Remaining limitations include bounded leakage checks, no guarantee against pretraining overlap, no judge calibration from human labels, and best-effort interrupted-run inspection rather than resuming an identical generation.

## 6. Local model environment

Apple M4 arm64, macOS 26.2, 16 GiB physical memory, Python 3.11.7 and Ollama 0.23.0. Ollama reported approximately 11.8 GiB Metal memory available on service startup. Initial reported disk availability was 6.8 GiB, and the later volume snapshot reported 336 MiB. The default localhost service did not respond within the probe timeout. The isolated, loopback-only validation service used cached `deepseek-r1:1.5b`, digest `e0979632db5a88d1a53884cb2a941772d10ff5d055aabaa6801c4e36f3a6c2d7`. Cloud features were disabled. The initial default-thinking probe returned no answer. A follow-up established nonempty answers with explicit no-thinking requests. Both paired runs used that setting. No model weights were downloaded.

## 7. Embedding and retrieval verification

The real `sentence-transformers/all-MiniLM-L6-v2` model was loaded from cached revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` with hub and Transformers offline. The runtime used Torch 2.11.0, sentence-transformers 3.3.1, LangChain Hugging Face 1.3.0 and FAISS 1.16.1. One repeated CPU query produced identical 384-dimensional vectors with norm approximately one. A real FAISS index round trip preserved the result, score, and passage ID. The study runs each indexed 478 real chunks. This establishes stability for the exercised inputs.

## 8. Corpus provenance

The question selections, shared settings and corpus were frozen before either paired run. Local manifests preserve source identifiers, original XML and extracted-text SHA-256, URLs, licenses and retrieval timestamps. The corpus manifest SHA-256 was `948c2a1fbf0e94e69713b8fa79fc54e94adc8621bb4ba449eedce19a74c4f194`. The bundled starter CSV SHA-256 was `b11069b788fbd75f69dcd4d5bbd882205dae8be1587199dec60e4b855f0e78fb`. The four CC BY 4.0 sources were selected for topic coverage. Their years, populations and scopes vary, so they do not define a comprehensive current clinical standard.

| Source | Pilot relevance |
|---|---|
| [PMC9783125](https://pmc.ncbi.nlm.nih.gov/articles/PMC9783125/) | Sepsis recognition and diagnostics |
| [PMC5647555](https://pmc.ncbi.nlm.nih.gov/articles/PMC5647555/) | Type 2 diabetes and metformin context in older adults |
| [PMC12947527](https://pmc.ncbi.nlm.nih.gov/articles/PMC12947527/) | Severe community-acquired pneumonia |
| [PMC6670135](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670135/) | Hypertension diagnosis and ACE inhibitor discussion |

Only public literature and the authored starter questions were used. The index excluded the starter references and evaluation-only files. Corpus files and generated answers remain outside Git.

## 9. Genuine smoke test

Run `20261212T160434Z_66ac7c` completed both arms for `q0000` and `q0001`, with 4 outputs, 8 retrieved passages and no failed attempts. The recorded baseline prompts contained questions only. Each RAG prompt contained its four recorded, numbered passages. Both arms used the same system instructions. All four outputs had provider finish reason `stop`. This validated operations.

## 10. Genuine exploratory pilot

Run `20261212T160705Z_4a83aa` used the first five starter IDs, `q0000` through `q0004`. Four documents yielded 478 indexed chunks. All 10 attempts completed with 20 retrieved passages. Both arms used seed 42, temperature 0, a 512-token cap, and explicit no-thinking. All finish reasons were `stop`. The same five pairs contribute to each numerical arm comparison below. The two smoke questions overlap with the pilot and do not provide independent replication. A separate practical run was outside this frozen pilot.

| Observed mean | Closed-book | RAG |
|---|---:|---:|
| Lexical overlap proxy | 0.37394 | 0.33488 |
| End-to-end answer latency, seconds | 3.322 | 6.656 |
| Prompt tokens, Ollama provider | 58.6 | 757.6 |
| Completion tokens, Ollama provider | 109.8 | 178.6 |

Mean RAG retrieval latency was 0.00982 seconds across five attempts. The baseline has no retrieval latency. The observed lexical-overlap difference was −0.03906. The observed mean latency difference was +3.334 seconds. Available counts were five per arm for these summaries. Native accuracy, independent evidence grounding and citation resolution had zero valid pairs. No human or independent judge scores were used. Rank-one passages came from the corresponding topical source for each question, a qualitative check without independent relevance labels. These observations cannot establish clinical safety, correctness, superiority, or power.

## 11. Final tests and coverage

The complete Python socket-blocked suite passed **199 tests, zero failures and zero skips**. Coverage was **79% (2,153 of 2,729 statements)** with the pre-existing coverage exclusions. The highest remaining gaps include human annotation paths and CLI branches. The 85% target was unmet. Ruff lint and formatting, configured mypy, module and notebook compilation, static CLI validation, integrity, CFF, dependency consistency, and Git diff checks passed. CI YAML parsed. Workflow changes use read-only permissions, offline tests and no paid or private model APIs. Hosted execution remains unverified.

## 12. Security validation

No pickle-backed index load is reachable through the current loader. JSON limits, embedding identity checks, path containment, and exact license checks were reviewed. Source scans found no selected credential patterns or files over 1 MiB. No new datasets, weights, logs, or generated run files were staged. On 12 December 2026, `pip-audit --local` returned zero known advisories in the isolated offline test, retrieval and visualization environment. The live environment also reuses system-installed inference packages and was outside that advisory scope. The audit does not prove safety. Docker daemon access failed under the sandbox and a follow-up connection did not return during the validation window. Container validation remains pending.

## 13. Dashboard verification

Streamlit AppTest rendered all four pages, an empty dashboard, a fixture-marked interrupted run, and both genuine runs. The pilot view exposed answers, 20 passages with ranks and citation mapping, metadata, attempt totals and failures, measured values, null native metrics, and paired summaries. The incomplete view preserved attempts and explained the absence of scored outputs.

## 14. Reproducibility verification

Verified 16 manifest-listed artifact hashes per genuine run and reconciled the manifest IDs, terminal attempts, saved prompts, raw outputs, and paired denominators. Under a Python socket guard, both runs regenerated identical statistical comparison records and matched checked objective scores upon rescoring. Report generation timestamps can differ. Rerunning generation was outside the reproducibility check.

## 15. Local commits and status

The code and migration commit is `55c3d955c123ed777cb264dac63eb9041d44c226`. The subsequent local commit records this report, formal study design, dashboard checks, and release notes. Use `git log -2 --oneline` to inspect both commits. Corpus and run directories are ignored and preserved locally. No push, public release, remote setting change or software DOI minting occurred.

## 16. Remaining blockers and readiness

| Category | Assessment |
|---|---|
| Ready for local development | Yes in the verified Python environment |
| Ready for offline verification | Yes |
| Ready for genuine experimental execution | Yes for the verified local configuration and retained corpus |
| Ready for exploratory research | Yes for the bounded exploratory design, with stated coverage and proxy limitations |
| Ready for confirmatory research | Pending MedQA licensing and revision, corpus eligibility, a frozen sample plan, and any required qualified labels |
| Ready for public software release | Pending owner review, hosted CI, and Docker validation if required for the release |

## 17. Exact next steps

1. Review the proposed formal design, including the 5-point minimum effect, expected discordance and sample-size sensitivity. Clear and pin the MedQA English-source test revision and independent corpus. [Formal study plan](FORMAL_STUDY_PLAN.md)
2. Run `python scripts/reproduce.py --inspect 20261212T160705Z_4a83aa` from the independent checkout. Use `--report RUN_ID` to regenerate a report, or `--rescore RUN_ID` in a copy without the existing rescored CSV. [Reproducibility guide](REPRODUCIBILITY.md)
3. Review the local branch and the prepared release notes. Run hosted CI on an owner-approved push and validate Docker in a reachable environment before publication. Keep raw run artifacts local until reviewed for licensing and privacy. [Release checklist](RELEASE.md)
